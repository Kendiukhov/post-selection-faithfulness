#!/usr/bin/env python
"""Throughput of the edge-level patching engine (``psf.lm_edges``).

Prints, for a GPT-2-family model (default GPT-2 small, 32,491 edges),

* ``score_circuits``: (prompt, circuit) pairs per second, end to end -- the
  clean run and the corrupted run of every prompt are included in the time;
* ``attribution``: prompts per second for edge attribution patching ("eap")
  and for EAP with integrated gradients ("eap-ig", 5 steps);
* with ``--extras``: mask-learning steps per second (batch 32) and the
  reference ("expanded autograd") implementation of "eap";
* the throughput of the ordinary HuggingFace forward pass on the same prompts
  (last-position logits only), as a yardstick for the load of the machine;
* the peak accelerator memory seen while each of them ran (the MPS driver
  allocation is polled from a background thread, so the model itself and the
  allocator's free pool are included).

The workload is the one fixed in the project brief: 64 IOI prompts of about 16
tokens from one template (``psf.ioi``; the corrupted prompts are the "ABC"
prompts) and 16 random edge circuits of various sizes (the number of edges is
spread geometrically between ``--edges-low`` and half of all edges).  The
engine is dense -- every edge costs the same whether it is kept or not -- so
the sizes do not matter for the speed; they are reported for completeness.
Every measurement is repeated ``--repeats`` times after a warm-up call; best
and median are printed.

Usage (about a minute of GPU time on an idle machine):

    PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
        python scripts/bench_lm_edges.py [--extras] [--model openai-community/gpt2-medium]
"""

from __future__ import annotations

import argparse
import json
import os

# BLAS thread pools spin-wait; pin them before numpy is imported
for _v in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from psf import lm_edges as le  # noqa: E402
from psf.ioi import IOI_TEMPLATES, build_ioi_dataset  # noqa: E402


class PeakMemory:
    """Poll the accelerator's driver allocation while a block runs."""

    def __init__(self, device: torch.device, interval: float = 0.01):
        self.device = device
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _read(self) -> int:
        if self.device.type == "mps":
            return int(torch.mps.driver_allocated_memory())
        if self.device.type == "cuda":
            return int(torch.cuda.max_memory_reserved(self.device))
        return 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._read())
            time.sleep(self.interval)

    def __enter__(self) -> "PeakMemory":
        self.peak = self._read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._read())

    @property
    def gb(self) -> float:
        return self.peak / 1e9


def load_model(name: str, device: str):
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tokenizer = GPT2TokenizerFast.from_pretrained(name, local_files_only=True)
    model = GPT2LMHeadModel.from_pretrained(name, local_files_only=True)
    model = model.to(device=torch.device(device), dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def make_batch(tokenizer, n_prompts: int, target_tokens: int, seed: int):
    """``n_prompts`` IOI prompts from the template whose token length is
    closest to ``target_tokens``, as a batch of the data interface."""
    probe = build_ioi_dataset(tokenizer, n_per_template=1, seed=seed)
    lengths = [g["tokens"].shape[1] for g in probe.groups]
    tid = int(np.argmin([abs(t - target_tokens) for t in lengths]))
    g = build_ioi_dataset(
        tokenizer, n_per_template=n_prompts, templates=[IOI_TEMPLATES[tid]], seed=seed
    ).groups[0]
    return SimpleNamespace(
        tokens=g["tokens"],
        tokens_corrupt=g["tokens_abc"],
        correct=[[int(t)] for t in g["io_tok"]],
        incorrect=[[int(t)] for t in g["s_tok"]],
        template_index=tid,
    )


def random_circuits(E: int, K: int, low: int, rng) -> np.ndarray:
    """``K`` random edge circuits with sizes spread geometrically from ``low``
    edges to half of all edges."""
    sizes = np.unique(np.round(np.geomspace(max(1, low), E // 2, K)).astype(int))
    sizes = np.resize(sizes, K)
    masks = np.zeros((K, E), dtype=bool)
    for m, k in zip(masks, sizes):
        m[rng.choice(E, int(k), replace=False)] = True
    return masks


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def timed(fn, repeats: int, device: torch.device):
    """Run ``fn`` once to warm up, then ``repeats`` times; returns (times in
    seconds, peak memory in GB over the timed runs)."""
    fn()
    sync(device)
    times = []
    with PeakMemory(device) as mem:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            sync(device)
            times.append(time.perf_counter() - t0)
    return np.asarray(times), mem.gb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=16, help="target prompt length")
    ap.add_argument("--circuits", type=int, default=16)
    ap.add_argument("--edges-low", type=int, default=100, help="size of the smallest circuit")
    ap.add_argument("--ig-steps", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extras", action="store_true",
                    help="also time learn_mask and the reference attribution")
    args = ap.parse_args()

    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    model, tokenizer = load_model(args.model, args.device)
    batch = make_batch(tokenizer, args.prompts, args.tokens, args.seed)
    n, T = batch.tokens.shape
    K = args.circuits
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    report = {
        "model": args.model, "device": args.device, "prompts": n, "tokens": T, "circuits": K,
        "load_average": load, "results": {},
    }

    def record(name, value, unit, times, mem):
        report["results"][name] = {
            "best_per_s": value / times.min(),
            "median_per_s": value / np.median(times),
            "unit": unit,
            "seconds_per_call_median": float(np.median(times)),
            "peak_memory_gb": mem,
        }
        print(
            f"  {name:<36s} {value / times.min():9.1f} {unit}/s best, "
            f"{value / np.median(times):9.1f} median   ({np.median(times):6.2f}s per call, "
            f"peak memory {mem:.2f} GB)"
        )

    with le.EdgePatcher(model) as p:
        I = p.index
        masks = random_circuits(I.E, K, args.edges_low, rng)
        sizes = masks.sum(1)
        print(
            f"model {args.model} on {args.device}: {I.n_src} sources, {I.n_dst} destinations, "
            f"{I.E} edges; {n} prompts x {T} tokens (IOI template {batch.template_index}); "
            f"{K} circuits with {sizes.min()}..{sizes.max()} edges; {args.repeats} timed repeats; "
            f"load average {load:.1f}; model loaded in {time.perf_counter() - t0:.1f}s"
        )
        P_, G_ = p._plan(n, T, K, None)
        print(
            f"  budgets: {p.forward_positions} positions per patched pass ({P_} prompts x {G_} "
            f"circuits), {p.grad_positions} per attribution pass, {p.learn_positions} per "
            f"mask-learning pass"
        )
        report["plan"] = {"prompts_per_pass": P_, "circuits_per_pass": G_}

        times, mem = timed(lambda: p.run_clean(batch.tokens), args.repeats, device)
        record("ordinary model forward (yardstick)", n, "prompts", times, mem)

        times, mem = timed(lambda: p.score_circuits(batch, masks), args.repeats, device)
        record(f"score_circuits ({K} circuits)", n * K, "pairs", times, mem)

        times, mem = timed(lambda: p.attribution(batch, "eap"), args.repeats, device)
        record("attribution eap", n, "prompts", times, mem)
        times, mem = timed(
            lambda: p.attribution(batch, "eap-ig", steps=args.ig_steps), args.repeats, device
        )
        record(f"attribution eap-ig ({args.ig_steps} steps)", n, "prompts", times, mem)

        if args.extras:
            n_steps = 10
            times, mem = timed(
                lambda: p.learn_mask(batch, lam=1.0, steps=n_steps, batch_size=32), 1, device
            )
            record("learn_mask (batch 32)", n_steps, "steps", times, mem)
            times, mem = timed(lambda: p.attribution(batch, "eap", reference=True), 1, device)
            record("attribution eap (reference)", n, "prompts", times, mem)

        # a sanity line: the full circuit is the model, the empty one the corrupted run
        res = p.score_circuits(batch, np.stack([I.full(), I.empty()]))
        s = le.faithfulness_summary(res)
        print(
            f"  check: mean LD clean {res['ld_full'].mean():.3f}, corrupted "
            f"{res['ld_empty'].mean():.3f}; normalised LD of the full / empty circuit "
            f"{s['nld'][0]:.4f} / {s['nld'][1]:.4f}"
        )
    print("JSON " + json.dumps(report))


if __name__ == "__main__":
    main()

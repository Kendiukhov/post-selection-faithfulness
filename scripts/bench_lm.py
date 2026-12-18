#!/usr/bin/env python
"""Throughput of the activation-patching engine (``psf.lm``).

Prints, for both granularities ("layer": 156 units for GPT-2 small, "neuron":
37,008 units),

* ``score_circuits``: (prompt, circuit) pairs per second, end to end -- the
  clean run, the corrupted run and the empty circuit are included in the time;
* ``attribution``: prompts per second for attribution patching ("atp") and for
  integrated gradients ("ig", 5 steps);
* the peak accelerator memory seen while each of them ran (the MPS driver
  allocation is polled from a background thread, so the model itself and the
  allocator's free pool are included).

The workload is the one fixed in the project brief: 64 IOI prompts of about 16
tokens from one template (``psf.ioi``; the corrupted prompts are the "ABC"
prompts) and 32 random circuits.  Each of the 32 circuits keeps every unit
independently with its own probability, spread evenly over ``--keep-low`` ..
``--keep-high`` (default 5% .. 50%).  At granularity "layer" sparse circuits
are cheaper than dense ones, because an MLP or an attention layer none of whose
units is in the circuit is not computed; the script therefore also reports the
all-sparse and the all-dense case.  Every measurement is repeated
``--repeats`` times after a warm-up call; best and median are printed.

Usage (about a minute of GPU time on an idle machine):

    PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
        python scripts/bench_lm.py [--extras]

``--extras`` adds mask learning (steps per second) and one ACDC sweep.
"""

from __future__ import annotations

import argparse
import json
import os

# BLAS thread pools spin-wait; pin them before numpy is imported (see
# experiments/ioi_score_matrix.py).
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

from psf import lm  # noqa: E402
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


def random_circuits(N: int, K: int, low: float, high: float, rng) -> np.ndarray:
    keep = np.linspace(low, high, K)[:, None]
    return rng.random((K, N)) < keep


def timed(fn, repeats: int, device: torch.device):
    """Run ``fn`` once to warm up, then ``repeats`` times; returns (times in
    seconds, peak memory in GB over the timed runs)."""
    fn()
    times = []
    with PeakMemory(device) as mem:
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
    return np.asarray(times), mem.gb


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--prompts", type=int, default=64)
    ap.add_argument("--tokens", type=int, default=16, help="target prompt length")
    ap.add_argument("--circuits", type=int, default=32)
    ap.add_argument("--keep-low", type=float, default=0.05)
    ap.add_argument("--keep-high", type=float, default=0.5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extras", action="store_true", help="also time learn_mask and acdc_sweep")
    args = ap.parse_args()

    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    model, tokenizer = lm.load_model(args.model, args.device)
    batch = make_batch(tokenizer, args.prompts, args.tokens, args.seed)
    n, T = batch.tokens.shape
    K = args.circuits
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    print(
        f"model {args.model} on {args.device}; {n} prompts x {T} tokens (IOI template "
        f"{batch.template_index}); {K} circuits; {args.repeats} timed repeats; "
        f"load average {load:.1f}; model loaded in {time.perf_counter() - t0:.1f}s"
    )
    report = {
        "model": args.model, "device": args.device, "prompts": n, "tokens": T, "circuits": K,
        "load_average": load, "results": {},
    }

    def record(gran, name, value, unit, times, mem):
        report["results"].setdefault(gran, {})[name] = {
            "best_per_s": value / times.min(),
            "median_per_s": value / np.median(times),
            "unit": unit,
            "peak_memory_gb": mem,
        }
        print(
            f"  {name:<34s} {value / times.min():9.1f} {unit}/s best, "
            f"{value / np.median(times):9.1f} median   ({np.median(times):6.2f}s per call, "
            f"peak memory {mem:.2f} GB)"
        )

    for gran in ("layer", "neuron"):
        with lm.LMPatcher(model, gran) as p:
            N = p.units.N
            print(f"granularity {gran!r}: N = {N} units")
            workloads = [
                (f"keep {args.keep_low:.0%}..{args.keep_high:.0%}",
                 random_circuits(N, K, args.keep_low, args.keep_high, rng)),
                ("keep 10% (sparse)", random_circuits(N, K, 0.1, 0.1, rng)),
                ("keep 50% (dense)", random_circuits(N, K, 0.5, 0.5, rng)),
            ]
            for label, masks in workloads:
                times, mem = timed(lambda: p.score_circuits(batch, masks), args.repeats, device)
                record(gran, f"score_circuits, {label}", n * K, "pairs", times, mem)
            for method, steps in (("atp", 1), ("ig", 5)):
                times, mem = timed(
                    lambda: p.attribution(batch, method, steps=steps), args.repeats, device
                )
                name = "attribution atp" if method == "atp" else f"attribution ig ({steps} steps)"
                record(gran, name, n, "prompts", times, mem)
            if args.extras:
                n_steps = 20
                times, mem = timed(
                    lambda: p.learn_mask(batch, lam=1.0, steps=n_steps, batch_size=32),
                    1, device,
                )
                record(gran, "learn_mask (batch 32)", n_steps, "steps", times, mem)
                if gran == "layer":
                    times, mem = timed(lambda: p.acdc_sweep(batch, tau=0.05), 1, device)
                    record(gran, f"acdc_sweep (tau 0.05, {n} prompts)", N, "units", times, mem)
    print("JSON " + json.dumps(report))


if __name__ == "__main__":
    main()

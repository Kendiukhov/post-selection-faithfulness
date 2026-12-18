"""Re-score a sample of every stored language-model result with the current engine.

The patching engines were under independent review while the first experiments
ran, so results on disk were produced by several versions of ``psf/lm.py``
(``results/provenance/runs.jsonl`` records which).  This script takes every
result file, regenerates the prompts of a few of its templates from the same
seeds, scores a random sample of the stored circuits on them with the engine
as it is now, and compares the numbers with what is stored.

    python scripts/verify_engine_versions.py [--templates 6] [--masks 12]

A file passes when the logit differences agree to within ``--tol`` (absolute,
in logits) and at most ``--flip`` of the binary scores differ (binary scores
can flip when a logit difference is within rounding of zero).  The report is
written to ``results/provenance/verification.json``; the exit status is
non-zero if any file fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from lm_common import Engine, load, load_task, sample_iid, unpack  # noqa: E402


def plan(path: str, meta: dict):
    """(prefix, how to regenerate the prompts) for a result file, from where it lives."""
    rel = os.path.relpath(path, os.path.join(ROOT, "results")).split(os.sep)
    kind = rel[0]
    seed = int(meta.get("seed", 0))
    if kind == "pools":
        return "pool", ("stratified", [seed, 13])
    if kind == "rivals":
        return "pool", ("stratified", [seed, 43])
    if kind == "lattices":
        return "pool", ("stratified", [seed, 17])
    if kind == "trials":
        return "trial", ("iid", [seed, 29])
    if kind.startswith("gen"):
        return "fresh", ("stratified", [seed, int(meta["rep"]), 2])
    return None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=int, default=6)
    ap.add_argument("--masks", type=int, default=12)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--flip", type=float, default=0.005)
    ap.add_argument("--only", default="", help="substring filter on the file path")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    files = sorted(p for p in glob.glob(os.path.join(ROOT, "results", "*", "**", "*.npz"), recursive=True)
                   if not os.path.basename(p).startswith("._") and args.only in p)
    engines, models, report, failed = {}, {}, [], 0
    rng = np.random.default_rng(12345)
    for path in files:
        z = np.load(path, allow_pickle=False)
        if "meta" not in z.files or "masks" not in z.files:
            continue
        meta = json.loads(str(z["meta"]))
        prefix, how = plan(path, meta)
        if prefix is None or f"{prefix}_ld" not in z.files:
            continue
        model_name, kind = meta.get("model", "gpt2"), meta.get("engine", "layer")
        if model_name not in models:
            models[model_name] = load(model_name, args.device)
        model, tok = models[model_name]
        if (model_name, kind) not in engines:
            engines[(model_name, kind)] = Engine(model, kind)
        eng = engines[(model_name, kind)]
        task = load_task(meta["task"])
        tmpl = z[f"{prefix}_template"]
        order = list(dict.fromkeys(int(t) for t in tmpl))  # templates in order of first appearance
        mode, key = how
        if mode == "stratified":
            first = order[: args.templates]
            k = int((tmpl == first[0]).sum())
            if any(int((tmpl == t).sum()) != k for t in first):
                report.append({"file": path, "status": "skipped", "why": "unequal prompts per template"})
                continue
            batches = task.sample(tok, first, k, np.random.default_rng(key))
            rows = np.concatenate([np.flatnonzero(tmpl == t) for t in first])
        else:  # independent draws over the trial templates: replay the whole sampling sequence
            ids = meta["trial_templates"]
            allb = sample_iid(task, tok, ids, int(meta["n_trial"]), np.random.default_rng(key))
            batches = allb[: args.templates]
            n_rows = sum(b.tokens.shape[0] for b in batches)
            rows = np.arange(n_rows)
        masks = unpack(z["masks"], int(meta["N"]))
        sel = np.sort(rng.choice(masks.shape[0], size=min(args.masks, masks.shape[0]), replace=False))
        res = eng.evaluate(batches, masks[sel])
        ld_old = z[f"{prefix}_ld"][rows][:, sel].astype(np.float64)
        d_ld = float(np.abs(res["ld"].astype(np.float64) - ld_old).max())
        flips = {s: float((res[s].astype(bool) != z[f"{prefix}_{s}"][rows][:, sel].astype(bool)).mean())
                 for s in ("agree", "top1")}
        d_kl = float(np.abs(res["kl"].astype(np.float64) - z[f"{prefix}_kl"][rows][:, sel]).max())
        d_full = float(np.abs(res["ld_full"].astype(np.float64) - z[f"{prefix}_ld_full"][rows]).max())
        ok = d_ld <= args.tol and d_full <= args.tol and max(flips.values()) <= args.flip
        failed += not ok
        rec = {"file": os.path.relpath(path, ROOT), "status": "ok" if ok else "DIFFERENT",
               "prompts": int(rows.size), "circuits": int(sel.size), "max_abs_diff_logit_difference": d_ld,
               "max_abs_diff_full_model": d_full, "max_abs_diff_kl": d_kl, "share_flipped": flips}
        report.append(rec)
        print(f"{rec['status']:9s} {rec['file']}: {rec['prompts']} prompts x {rec['circuits']} circuits, "
              f"max |dLD| {d_ld:.2e}, full model {d_full:.2e}, KL {d_kl:.2e}, flips {flips}", flush=True)
    for eng in engines.values():
        eng.close()
    out = os.path.join(ROOT, "results", "provenance", "verification.json")
    with open(out, "w") as f:
        json.dump({"tolerance": args.tol, "flip_tolerance": args.flip, "files": report}, f, indent=1)
    done = [r for r in report if r["status"] != "skipped"]
    print(f"{len(done)} files checked, {failed} differ; report in {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

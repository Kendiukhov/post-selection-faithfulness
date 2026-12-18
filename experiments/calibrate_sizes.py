"""Calibrate the circuit sizes k80 and k90 for a model (PROTOCOL.md, Section 3).

The rule of Section 3: on the seed stream (999, .), attribution patching runs
on 512 discovery prompts from 32 templates; its path is scored on 320
calibration pool prompts (40 other templates, 8 prompts each); ``k80`` and
``k90`` are the smallest sizes of the grid at which decision agreement reaches
0.80 and 0.90.  None of these prompts is used anywhere else.

For GPT-2 small the sizes were recorded at 03:14 (48 and 64).  This script
applies the same rule to another model (the replication on GPT-2 medium,
amendment of 2026-12-18 06:00); for models with more than 156 units the grid
is extended beyond 128 units.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import Engine, discover, load, load_task, path_from_scores, size_grid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2-medium")
    ap.add_argument("--task", default="ioi")
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--extra", default="", help="further grid sizes, comma-separated")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([999, 7]).permutation(len(ids))
    disc_ids = [ids[i] for i in perm[:32]]
    pool_ids = [ids[i] for i in perm[32:72]]
    disc = task.sample(tok, disc_ids, 16, np.random.default_rng([999, 11]))
    pool = task.sample(tok, pool_ids, 8, np.random.default_rng([999, 13]))
    eng = Engine(model, "layer")
    N = eng.N
    ks = size_grid("layer", N)
    if N > 156:
        ks = sorted(set(ks) | {k for k in (160, 192, 224, 256, 320) if k < N})
    if args.extra:
        ks = sorted(set(ks) | {int(x) for x in args.extra.split(",") if 0 < int(x) < N})
    t0 = time.time()
    scores, _ = discover(eng, disc, "atp")
    path = path_from_scores(scores, ks)
    res = eng.evaluate(pool, path)
    agree = res["agree"].mean(0)
    eng.close()
    rows = [{"k": int(k), "agree": float(a)} for k, a in zip(ks, agree)]
    for r in rows:
        print(f"  k={r['k']:4d}  agreement {r['agree']:.3f}", flush=True)

    def first(t):
        for r in rows:
            if r["agree"] >= t:
                return r["k"]
        return int(N)

    out = {"model": args.model, "task": args.task, "N": int(N), "rule": "PROTOCOL.md Section 3",
           "n_disc": 512, "n_pool": 320, "path": rows, "k80": first(0.80), "k90": first(0.90),
           "seconds": time.time() - t0, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    out["grid"] = [int(k) for k in ks]
    path_out = os.path.join(args.out, args.model, f"sizes_{args.task}_layer{args.tag}.json")
    os.makedirs(os.path.dirname(path_out), exist_ok=True)
    with open(path_out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"k80 = {out['k80']}, k90 = {out['k90']} (N = {N}); wrote {path_out}", flush=True)


if __name__ == "__main__":
    main()

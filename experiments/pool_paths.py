"""Discovery paths scored on a population of templates.

For one task and one engine this script

1. splits the screened templates into a *discovery* set and a *pool* (disjoint
   templates);
2. runs each discovery method once on prompts from the discovery templates and
   turns its output into a nested path of circuits (smallest first, ending at
   the full model);
3. scores every circuit of the path on every prompt of the pool (many prompts
   from each of the ~100 pool templates) and on the discovery prompts.

The pool prompts depend only on the task and the seed, so paths found by
different methods and engines are scored on exactly the same prompts and can
be compared instance by instance.

The cached per-instance scores are what the statistical analyses consume:
template-level inference and its ceiling, risk-controlling choice of circuit
size, certified frontiers, and comparisons between discovery methods.  Because
the path is fixed before any pool prompt is seen, every pool prompt is a fresh
instance for every circuit on the path, and every pool template a fresh
template.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import (Engine, discover, flatten, load, load_task, n_prompts, nld, pack,
                       path_from_scores, size_grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--engine", default="layer", choices=["layer", "neuron", "edge"])
    ap.add_argument("--methods", default="atp")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_disc_templates", type=int, default=32)
    ap.add_argument("--n_disc_per", type=int, default=16)
    ap.add_argument("--pool_per", type=int, default=32)
    ap.add_argument("--max_pool_templates", type=int, default=0, help="0 = all remaining")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mask_steps", type=int, default=300)
    ap.add_argument("--ig_steps", type=int, default=5)
    ap.add_argument("--grid", default="coarse", choices=["coarse", "every"],
                    help="coarse: the size grid of lm_common.size_grid; every: every size from --k_min to --k_max")
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--k_max", type=int, default=128)
    ap.add_argument("--out", default="results/pools")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(args.out, args.model, args.task)
    os.makedirs(outdir, exist_ok=True)
    methods = [m for m in args.methods.split(",") if m]
    todo = [m for m in methods
            if args.force or not os.path.exists(os.path.join(outdir, f"{args.engine}_{m}.npz"))]
    if not todo:
        print("nothing to do")
        return

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([args.seed, 7]).permutation(len(ids))
    disc_ids = [ids[i] for i in perm[: args.n_disc_templates]]
    pool_ids = [ids[i] for i in perm[args.n_disc_templates:]]
    if args.max_pool_templates:
        pool_ids = pool_ids[: args.max_pool_templates]
    disc = task.sample(tok, disc_ids, args.n_disc_per, np.random.default_rng([args.seed, 11]))
    pool = task.sample(tok, pool_ids, args.pool_per, np.random.default_rng([args.seed, 13]))
    print(f"{args.task}/{args.model}/{args.engine}: {len(ids)} screened templates -> "
          f"{len(disc_ids)} discovery ({n_prompts(disc)} prompts), {len(pool_ids)} pool "
          f"({n_prompts(pool)} prompts)", flush=True)

    eng = Engine(model, args.engine)
    ks = size_grid(args.engine, eng.N)
    if args.grid == "every":  # the path as a practitioner sweeping the size would see it
        ks = list(range(args.k_min, min(args.k_max, eng.N - 1) + 1)) + [eng.N]
    for method in todo:
        t0 = time.time()
        scores, info = discover(eng, disc, method, seed=args.seed, lam=args.lam,
                                steps=args.mask_steps, ig_steps=args.ig_steps)
        masks = path_from_scores(scores, ks)
        sizes = list(ks)
        own_index = -1
        if "own" in info:  # the circuit the mask learner itself selected
            masks = np.vstack([masks, info["own"][None, :]])
            sizes = sizes + [int(info["own"].sum())]
            own_index = len(sizes) - 1
        t1 = time.time()
        res_disc = eng.evaluate(disc, masks)
        res_pool = eng.evaluate(pool, masks)
        t2 = time.time()
        meta = {
            "task": args.task, "model": args.model, "engine": args.engine, "method": method,
            "seed": args.seed, "N": eng.N, "sizes": sizes, "own_index": own_index, "grid": args.grid,
            "disc_templates": disc_ids, "pool_templates": pool_ids,
            "n_disc": n_prompts(disc), "n_pool": n_prompts(pool),
            "n_disc_per": args.n_disc_per, "pool_per": args.pool_per,
            "lam": args.lam if method == "mask" else None,
            "mask_steps": args.mask_steps if method == "mask" else None,
            "seconds_discovery": t1 - t0, "seconds_scoring": t2 - t1,
            "pairs_per_second": (n_prompts(disc) + n_prompts(pool)) * len(sizes) / max(t2 - t1, 1e-9),
        }
        arrays = {"sizes": np.asarray(sizes, dtype=np.int64), "masks": pack(masks),
                  "importance": scores.astype(np.float32)}
        arrays.update(flatten("disc", res_disc))
        arrays.update(flatten("pool", res_pool))
        np.savez_compressed(os.path.join(outdir, f"{args.engine}_{method}.npz"),
                            meta=json.dumps(meta), **arrays)
        f_d = nld(res_disc["ld"], res_disc["ld_full"], res_disc["ld_empty"])
        f_p = nld(res_pool["ld"], res_pool["ld_full"], res_pool["ld_empty"])
        print(f"  {method}: discovery {t1 - t0:.0f}s, scoring {t2 - t1:.0f}s "
              f"({meta['pairs_per_second']:.0f} pairs/s)", flush=True)
        for k, a, b, c, d in zip(sizes, f_d, f_p, res_disc["agree"].mean(0), res_pool["agree"].mean(0)):
            print(f"     k={k:6d}  NLD disc {a:6.3f} pool {b:6.3f} | agree disc {c:.3f} pool {d:.3f}",
                  flush=True)
    eng.close()


if __name__ == "__main__":
    main()

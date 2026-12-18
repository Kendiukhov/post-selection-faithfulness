"""How much does a circuit-discovery method overstate its own circuit?

For one task and one engine, repeatedly:

* draw a small discovery set (``n`` prompts from ``G`` templates);
* run a discovery method on it;
* score the circuits it produces three times: on the discovery prompts
  themselves (what a same-data report shows), on fresh prompts from the same
  templates (what a held-out set of prompts shows), and on prompts from
  templates the method never saw (what a claim about the behaviour needs).

The fresh and new-template prompts are shared by all methods and all discovery
sizes within a replicate, so differences are paired.  Every per-instance score
is stored; nothing is summarised here.  The script is resumable: a replicate
whose output file exists is skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import (Engine, discover, flatten, load, load_task, n_prompts, nld, pack,
                       path_from_scores, short_grid)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--engine", default="layer", choices=["layer", "neuron", "edge"])
    ap.add_argument("--methods", default="atp")
    ap.add_argument("--n_disc", default="32,128,512")
    ap.add_argument("--g_disc", type=int, default=16)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--rep_start", type=int, default=0)
    ap.add_argument("--n_fresh", type=int, default=512)
    ap.add_argument("--n_new", type=int, default=512)
    ap.add_argument("--g_new", type=int, default=32)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--mask_steps", type=int, default=300)
    ap.add_argument("--ig_steps", type=int, default=5)
    ap.add_argument("--taus", default="0.003,0.01,0.03,0.1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/gen")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    outdir = os.path.join(args.out, args.model, args.task)
    os.makedirs(outdir, exist_ok=True)
    methods = [m for m in args.methods.split(",") if m]
    ns = [int(x) for x in args.n_disc.split(",")]
    taus = [float(x) for x in args.taus.split(",")]

    def path(method, n, rep):
        return os.path.join(outdir, f"{args.engine}_{method}_n{n}_r{rep}.npz")

    reps = range(args.rep_start, args.rep_start + args.reps)
    if all(os.path.exists(path(m, n, r)) for m in methods for n in ns for r in reps):
        print("nothing to do")
        return

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    if len(ids) < args.g_disc + args.g_new:
        raise SystemExit(f"{args.task}: only {len(ids)} screened templates")
    eng = Engine(model, args.engine)
    ks = short_grid(args.engine, eng.N)

    for rep in reps:
        perm = np.random.default_rng([args.seed, rep, 7]).permutation(len(ids))
        disc_ids = [ids[i] for i in perm[: args.g_disc]]
        new_ids = [ids[i] for i in perm[args.g_disc: args.g_disc + args.g_new]]
        fresh = task.sample(tok, disc_ids, args.n_fresh // args.g_disc,
                            np.random.default_rng([args.seed, rep, 2]))
        new = task.sample(tok, new_ids, args.n_new // args.g_new,
                          np.random.default_rng([args.seed, rep, 3]))
        for n in ns:
            todo = [m for m in methods if not os.path.exists(path(m, n, rep))]
            if not todo:
                continue
            disc = task.sample(tok, disc_ids, max(1, n // args.g_disc),
                               np.random.default_rng([args.seed, rep, n, 1]))
            for method in todo:
                t0 = time.time()
                own_index = -1
                if method == "acdc":
                    masks = np.stack([eng.patcher.acdc_sweep(disc, tau) for tau in taus])
                    sizes = [int(x) for x in masks.sum(1)]
                    extra = {"taus": taus}
                else:
                    scores, info = discover(eng, disc, method, seed=1000 * rep + n, lam=args.lam,
                                            steps=args.mask_steps, ig_steps=args.ig_steps)
                    masks = path_from_scores(scores, ks)
                    sizes = list(ks)
                    extra = {}
                    if "own" in info:
                        masks = np.vstack([masks, info["own"][None, :]])
                        sizes = sizes + [int(info["own"].sum())]
                        own_index = len(sizes) - 1
                        extra = {"lam": args.lam, "mask_steps": args.mask_steps}
                t1 = time.time()
                r_d, r_f, r_n = eng.evaluate(disc, masks), eng.evaluate(fresh, masks), eng.evaluate(new, masks)
                t2 = time.time()
                meta = {"task": args.task, "model": args.model, "engine": args.engine,
                        "method": method, "rep": rep, "n_disc": n_prompts(disc), "g_disc": args.g_disc,
                        "N": eng.N, "sizes": sizes, "own_index": own_index,
                        "disc_templates": disc_ids, "new_templates": new_ids,
                        "seconds_discovery": t1 - t0, "seconds_scoring": t2 - t1, **extra}
                arrays = {"sizes": np.asarray(sizes, dtype=np.int64), "masks": pack(masks)}
                arrays.update(flatten("disc", r_d))
                arrays.update(flatten("fresh", r_f))
                arrays.update(flatten("new", r_n))
                np.savez_compressed(path(method, n, rep), meta=json.dumps(meta), **arrays)
                f = [nld(r["ld"], r["ld_full"], r["ld_empty"]) for r in (r_d, r_f, r_n)]
                j = own_index if own_index >= 0 else len(sizes) // 2
                print(f"[{args.task}/{args.engine}/{method}] rep {rep} n={n_prompts(disc):4d} "
                      f"k={sizes[j]:6d}: NLD same-data {f[0][j]:.3f} fresh {f[1][j]:.3f} "
                      f"new-template {f[2][j]:.3f} | agree {r_d['agree'][:, j].mean():.3f} "
                      f"{r_f['agree'][:, j].mean():.3f} {r_n['agree'][:, j].mean():.3f} "
                      f"({t1 - t0:.0f}s + {t2 - t1:.0f}s)", flush=True)
    eng.close()


if __name__ == "__main__":
    main()

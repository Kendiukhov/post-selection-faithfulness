"""Score complete classes of circuits, for inference about circuit structure.

A confidence set for the best circuit needs a class of alternatives that was
fixed before the scoring data were seen, and it needs every member of the class
scored on the same prompts.  This script builds three kinds of class at layer
granularity (attention heads and MLP layers) and caches their per-instance
scores:

``ioi_groups``
    The 128 unions of the seven functional head groups of the published IOI
    circuit (Wang et al., 2023).  MLP layers are always kept, every other head
    is patched out -- the lattice of the first version, now under
    counterfactual patching.

``knockout``
    Take the ``P`` units with the largest attribution on a separate discovery
    set, and consider every way of removing a subset of them from the *full*
    model (``2^P`` circuits; all other units are kept).  This asks which of the
    most important components are individually necessary and which can be
    removed because something else takes over.

``swap``
    Take a compact circuit found on the discovery set (the top ``k`` units by
    attribution) and every circuit obtained from it by deleting one unit and
    adding at most one unit from outside.  This is the class for the
    substitution test: is a unit necessary even if another may replace it?

In all three the class depends only on the discovery templates, which are
disjoint from the templates of the scoring prompts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np

from lm_common import Engine, discover, flatten, load, load_task, n_prompts, nld, pack


def ioi_group_class(units) -> tuple:
    from psf.ioi import IOI_CIRCUIT_GROUPS

    names = list(IOI_CIRCUIT_GROUPS)
    L, H = units.L, units.H
    mlps = [units.mlp(l) for l in range(L)]
    masks, memb = [], []
    for bits in itertools.product([False, True], repeat=len(names)):
        m = np.zeros(units.N, dtype=bool)
        m[mlps] = True
        for on, g in zip(bits, names):
            if on:
                for (l, h) in IOI_CIRCUIT_GROUPS[g]:
                    m[units.head(l, h)] = True
        masks.append(m)
        memb.append(bits)
    return np.array(masks), np.array(memb, dtype=bool), names, {"background": "mlp layers kept, other heads out"}


def knockout_class(N: int, top: np.ndarray) -> tuple:
    P = len(top)
    masks, memb = [], []
    for bits in itertools.product([False, True], repeat=P):  # True = unit kept
        m = np.ones(N, dtype=bool)
        m[top[~np.array(bits)]] = False
        masks.append(m)
        memb.append(bits)
    return np.array(masks), np.array(memb, dtype=bool)


def swap_class(N: int, circuit: np.ndarray, candidates: np.ndarray) -> tuple:
    """Rows: the reference circuit, then for every unit of it the circuit without
    that unit (r = 0) and with each candidate in its place (r = 1)."""
    base = np.zeros(N, dtype=bool)
    base[circuit] = True
    masks, dropped, added = [base.copy()], [-1], [-1]
    for j in circuit:
        m = base.copy()
        m[j] = False
        masks.append(m.copy())
        dropped.append(int(j))
        added.append(-1)
        for a in candidates:
            mm = m.copy()
            mm[a] = True
            masks.append(mm)
            dropped.append(int(j))
            added.append(int(a))
    return np.array(masks), np.array(dropped), np.array(added)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["ioi_groups", "knockout", "swap"])
    ap.add_argument("--task", default="ioi")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--P", type=int, default=8, help="knockout: number of top units")
    ap.add_argument("--k", type=int, default=16, help="swap: size of the reference circuit")
    ap.add_argument("--n_candidates", type=int, default=0, help="swap: 0 = every unit outside the circuit")
    ap.add_argument("--n_disc_templates", type=int, default=32)
    ap.add_argument("--n_disc_per", type=int, default=16)
    ap.add_argument("--pool_per", type=int, default=16)
    ap.add_argument("--max_pool_templates", type=int, default=0)
    ap.add_argument("--method", default="atp")
    ap.add_argument("--out", default="results/lattices")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = {"ioi_groups": "ioi_groups", "knockout": f"knockout{args.P}", "swap": f"swap{args.k}"}[args.kind]
    out = os.path.join(args.out, args.model, f"{args.task}_{tag}.npz")
    if os.path.exists(out) and not args.force:
        print("exists:", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([args.seed, 7]).permutation(len(ids))
    disc_ids = [ids[i] for i in perm[: args.n_disc_templates]]
    pool_ids = [ids[i] for i in perm[args.n_disc_templates:]]
    if args.max_pool_templates:
        pool_ids = pool_ids[: args.max_pool_templates]
    disc = task.sample(tok, disc_ids, args.n_disc_per, np.random.default_rng([args.seed, 11]))
    # a different stream from pool_paths.py, so these prompts are new
    pool = task.sample(tok, pool_ids, args.pool_per, np.random.default_rng([args.seed, 17]))

    eng = Engine(model, "layer")
    units = eng.patcher.units
    names = units.names()
    extra, arrays = {}, {}
    if args.kind == "ioi_groups":
        if args.task != "ioi" or args.model != "gpt2":
            raise SystemExit("ioi_groups is defined for the IOI task on GPT-2 small")
        masks, memb, comps, extra = ioi_group_class(units)
    else:
        scores, _ = discover(eng, disc, args.method)
        order = np.argsort(-scores, kind="stable")
        if args.kind == "knockout":
            top = order[: args.P]
            masks, memb = knockout_class(eng.N, top)
            comps = [names[i] for i in top]
            extra = {"top_units": [int(i) for i in top], "background": "all other units kept"}
        else:
            circuit = np.sort(order[: args.k])
            outside = order[args.k:]
            cand = outside if args.n_candidates == 0 else outside[: args.n_candidates]
            masks, dropped, added = swap_class(eng.N, circuit, np.sort(cand))
            memb = masks[:, circuit]
            comps = [names[i] for i in circuit]
            arrays.update({"dropped": dropped, "added": added, "circuit": circuit})
            extra = {"circuit_units": [int(i) for i in circuit], "n_candidates": int(len(cand))}
        arrays["importance"] = scores.astype(np.float32)

    print(f"{args.task}/{tag}: {masks.shape[0]} circuits x {n_prompts(pool)} prompts "
          f"from {len(pool_ids)} templates", flush=True)
    t0 = time.time()
    res = eng.evaluate(pool, masks)
    dt = time.time() - t0
    meta = {"task": args.task, "model": args.model, "kind": args.kind, "tag": tag, "seed": args.seed,
            "N": eng.N, "components": comps, "unit_names": names, "n": n_prompts(pool),
            "disc_templates": disc_ids, "pool_templates": pool_ids, "seconds": dt,
            "pairs_per_second": masks.shape[0] * n_prompts(pool) / max(dt, 1e-9), **extra}
    arrays.update(flatten("pool", res))
    np.savez_compressed(out, meta=json.dumps(meta), masks=pack(masks), membership=memb,
                        sizes=masks.sum(1).astype(np.int64), **arrays)
    f = nld(res["ld"], res["ld_full"], res["ld_empty"])
    a = res["agree"].mean(0)
    best = np.argsort(-a)[:5]
    print(f"  scored in {dt:.0f}s ({meta['pairs_per_second']:.0f} pairs/s); best by agreement:", flush=True)
    for j in best:
        print(f"    agree={a[j]:.4f} NLD={f[j]:.3f} size={int(masks[j].sum())} "
              f"members={[c for c, b in zip(comps, memb[j]) if b]}", flush=True)
    eng.close()


if __name__ == "__main__":
    main()

"""A class of rival circuits produced by real discovery runs.

"Is the circuit I found the only one?" can only be asked relative to a class of
alternatives.  A lattice built from one published circuit contains no rivals,
so this script builds the class from what discovery methods actually return
when they are run again: on other prompt samples, with other seeds, with other
methods, at the same size.

Step 1 (GPU, cached): per-prompt attribution scores for ``n_cache`` discovery
prompts (attribution patching and the integrated-gradients variant).  Every
attribution-based circuit below is then arithmetic on this cache.

Step 2: the class, at 156-unit granularity:

  atp/ig, 20 disjoint samples of 100 prompts, sizes k80 and k90   (what twenty
        laboratories with 100 prompts each would report)
  atp/ig on the whole cache, both sizes
  node-level ACDC on three samples of 100 prompts, three thresholds
  learned masks, three seeds, on 512 prompts each
  ten random circuits of size k90 (reference)
  for IOI: the published 26-head circuit with the MLP layers kept (38 units),
        discovered circuits of the same size, and layer-matched decoys

Step 3 (GPU): every distinct circuit is scored on the same pool prompts, drawn
from templates that no discovery run has seen.

The analysis (``analyze_rivals.py``) then asks which of these circuits the data
can tell apart, at the sample sizes that are used in practice.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import Engine, flatten, load, load_task, n_prompts, pack, path_from_scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--k80", type=int, required=True)
    ap.add_argument("--k90", type=int, required=True)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_disc_templates", type=int, default=32)
    ap.add_argument("--cache_per", type=int, default=64)
    ap.add_argument("--pool_per", type=int, default=16)
    ap.add_argument("--n_samples", type=int, default=20)
    ap.add_argument("--sample_size", type=int, default=100)
    ap.add_argument("--taus", default="0.003,0.01,0.03")
    ap.add_argument("--mask_seeds", type=int, default=3)
    ap.add_argument("--acdc_samples", type=int, default=3)
    ap.add_argument("--mask_steps", type=int, default=300)
    ap.add_argument("--n_random", type=int, default=10)
    ap.add_argument("--out", default="results/rivals")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(args.out, args.model)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, f"{args.task}_layer.npz")
    cache_path = os.path.join(outdir, f"{args.task}_layer_attr.npz")
    if os.path.exists(out) and not args.force:
        print("exists:", out)
        return

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([args.seed, 7]).permutation(len(ids))
    disc_ids = [ids[i] for i in perm[: args.n_disc_templates]]
    pool_ids = [ids[i] for i in perm[args.n_disc_templates:]]
    disc = task.sample(tok, disc_ids, args.cache_per, np.random.default_rng([args.seed, 41]))
    pool = task.sample(tok, pool_ids, args.pool_per, np.random.default_rng([args.seed, 43]))
    eng = Engine(model, "layer")
    units, N = eng.patcher.units, eng.N
    rng = np.random.default_rng([args.seed, 47])

    # ---- step 1: attribution cache -------------------------------------------
    t0 = time.time()
    if os.path.exists(cache_path) and not args.force:
        z = np.load(cache_path)
        A = {"atp": z["atp"], "ig": z["ig"]}
    else:
        A = {m: eng.attribution(disc, m).astype(np.float32) for m in ("atp", "ig")}
        np.savez_compressed(cache_path, atp=A["atp"], ig=A["ig"],
                            template=np.concatenate([np.full(b.tokens.shape[0], b.template_index) for b in disc]))
    n_cache = A["atp"].shape[0]
    print(f"{args.task}: attribution cache {A['atp'].shape} in {time.time() - t0:.0f}s", flush=True)

    # ---- step 2: the class ----------------------------------------------------
    order = rng.permutation(n_cache)
    samples = [order[i * args.sample_size: (i + 1) * args.sample_size] for i in range(args.n_samples)]
    masks, labels = [], []

    def add(mask, method, size_tag, sample):
        masks.append(np.asarray(mask, dtype=bool))
        labels.append({"method": method, "size": size_tag, "sample": int(sample), "k": int(np.sum(mask))})

    for meth in ("atp", "ig"):
        for tag, k in (("k80", args.k80), ("k90", args.k90)):
            for s, idx in enumerate(samples):
                add(path_from_scores(np.abs(A[meth][idx].mean(0)), [k])[0], meth, tag, s)
            add(path_from_scores(np.abs(A[meth].mean(0)), [k])[0], meth + "_full", tag, -1)

    # flat list of discovery prompts, to cut samples for the methods that need forward passes
    def subset(idx):
        """Batches containing the cache rows ``idx`` (rows are in batch order)."""
        outb, start = [], 0
        for b in disc:
            nb = b.tokens.shape[0]
            loc = idx[(idx >= start) & (idx < start + nb)] - start
            if loc.size:
                outb.append({"tokens": b.tokens[loc], "tokens_corrupt": b.tokens_corrupt[loc],
                             "correct": [b.correct[i] for i in loc], "incorrect": [b.incorrect[i] for i in loc],
                             "template_index": b.template_index})
            start += nb
        return outb

    t1 = time.time()
    for s in range(args.acdc_samples):
        sub = subset(np.sort(samples[s]))
        for tau in [float(x) for x in args.taus.split(",")]:
            add(eng.patcher.acdc_sweep(sub, tau), f"acdc_tau{tau}", "own", s)
    t2 = time.time()
    for s in range(args.mask_seeds):
        idx = np.sort(order[s * 512: (s + 1) * 512])
        logits = eng.learn_mask(subset(idx), lam=args.lam, steps=args.mask_steps, seed=1000 + s)
        add(eng.learned_circuit(logits), "mask", "own", s)
    t3 = time.time()
    for s in range(args.n_random):
        m = np.zeros(N, dtype=bool)
        m[rng.choice(N, args.k90, replace=False)] = True
        add(m, "random", "k90", s)
    if args.task == "ioi" and args.model == "gpt2":
        from psf.ioi import ioi_circuit_heads

        mlps = [units.mlp(l) for l in range(units.L)]
        m = np.zeros(N, dtype=bool)
        m[mlps] = True
        m[[units.head(l, h) for (l, h) in ioi_circuit_heads()]] = True
        add(m, "published", "k38", -1)
        k_pub = int(m.sum())
        # discovered circuits of the published circuit's size (38 units), and the best 26 heads
        # by attribution with the MLP layers kept, as size-matched rivals
        for meth in ("atp", "ig"):
            s = np.abs(A[meth].mean(0))
            add(path_from_scores(s, [k_pub])[0], meth + "_full", "k38", -1)
            heads_only = s.copy()
            heads_only[mlps] = -np.inf
            mm = path_from_scores(heads_only, [26])[0]
            mm[mlps] = True
            add(mm, meth + "_heads26", "k38", -1)
        # layer-matched decoys: every published head replaced by a random other head of its layer
        for s_ in range(5):
            mm = np.zeros(N, dtype=bool)
            mm[mlps] = True
            pub = {(l, h) for (l, h) in ioi_circuit_heads()}
            for l in range(units.L):
                k_l = sum(1 for (ll, _) in pub if ll == l)
                free = [h for h in range(units.H) if (l, h) not in pub]
                if k_l:
                    for h in rng.choice(free, size=min(k_l, len(free)), replace=False):
                        mm[units.head(l, int(h))] = True
            add(mm, "decoy", "k38", s_)
    add(np.ones(N, dtype=bool), "full_model", "own", -1)
    masks = np.array(masks)
    # merge identical circuits, remembering every label that produced them
    uniq, first, inv = np.unique(masks, axis=0, return_index=True, return_inverse=True)
    keep = np.sort(first)
    remap = {int(inv[i]): j for j, i in enumerate(keep)}
    col_of = np.array([remap[int(inv[i])] for i in range(len(labels))])
    print(f"  {len(labels)} circuits requested, {len(keep)} distinct; ACDC {t2 - t1:.0f}s, masks {t3 - t2:.0f}s",
          flush=True)

    # ---- step 3: score on the pool -------------------------------------------
    t4 = time.time()
    res = eng.evaluate(pool, masks[keep])
    dt = time.time() - t4
    meta = {"task": args.task, "model": args.model, "seed": args.seed, "N": N, "k80": args.k80, "k90": args.k90,
            "lam": args.lam, "labels": labels, "unit_names": units.names(), "n_pool": n_prompts(pool),
            "disc_templates": disc_ids, "pool_templates": pool_ids, "n_cache": int(n_cache),
            "sample_size": args.sample_size, "seconds_scoring": dt, "acdc_samples": args.acdc_samples,
            "mask_seeds": args.mask_seeds,
            "pairs_per_second": len(keep) * n_prompts(pool) / max(dt, 1e-9)}
    arrays = {"masks": pack(masks[keep]), "column_of_label": col_of}
    arrays.update(flatten("pool", res))
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    a = res["agree"].mean(0)
    print(f"  scored {len(keep)} circuits x {n_prompts(pool)} prompts in {dt:.0f}s "
          f"({meta['pairs_per_second']:.0f} pairs/s)", flush=True)
    for meth in sorted({l["method"] for l in labels}):
        cols = sorted({int(col_of[i]) for i, l in enumerate(labels) if l["method"] == meth})
        print(f"    {meth:16s} {len(cols):3d} distinct circuits, sizes {sorted({int(masks[keep][c].sum()) for c in cols})[:6]}, "
              f"agreement {a[cols].min():.3f}-{a[cols].max():.3f}", flush=True)
    eng.close()


if __name__ == "__main__":
    main()

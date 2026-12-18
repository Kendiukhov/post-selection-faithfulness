"""Circuit trials on real discovery pipelines.

For one task (156-unit granularity) this script produces everything the
component verdicts of ``psf.trials`` need, on three disjoint sets of templates:

discovery fold   the discovery method runs here and yields a nested path;
screen fold      (a) the incumbent circuit is the smallest circuit on the path
                 certified to reach the target agreement (fixed-sequence exact
                 test); (b) for every component of the incumbent the best
                 substitutes are nominated: every single swap "remove the
                 component, add one unit from outside" is scored on a few
                 prompts, the best few are re-scored on the whole fold, and the
                 top ones become rivals;
trial fold       the incumbent and all its rivals are scored on fresh prompts
                 from fresh templates, drawn independently (each prompt picks
                 one of the trial templates uniformly at random).  Nothing
                 about the incumbent or the rivals depends on these prompts.

With ``--incumbent ioi_published`` the incumbent is the published IOI circuit
(26 heads; MLP layers always kept) and the components are its heads.

The rivals of component ``j`` are: the incumbent without ``j`` (the usual
knock-out), and the incumbent with ``j`` replaced by each of its nominated
substitutes.  A component can then be declared *necessary* (every rival is
worse by more than the tolerance), *replaceable* (a named rival is within the
tolerance) or *unresolved*.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import (Engine, discover, flatten, load, load_task, n_prompts, pack, path_from_scores,
                       sample_iid, size_grid)
from psf.sizing import select_certified, select_naive


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--method", default="atp")
    ap.add_argument("--incumbent", default="path", choices=["path", "ioi_published"])
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_disc_templates", type=int, default=32)
    ap.add_argument("--n_disc_per", type=int, default=16)
    ap.add_argument("--n_screen_templates", type=int, default=24)
    ap.add_argument("--screen_per", type=int, default=8)
    ap.add_argument("--screen_first", type=int, default=2, help="prompts per template in the first screening pass")
    ap.add_argument("--keep_first", type=int, default=8, help="substitutes kept after the first pass")
    ap.add_argument("--n_subs", type=int, default=3, help="substitutes that become rivals")
    ap.add_argument("--trial_per", type=int, default=12)
    ap.add_argument("--max_components", type=int, default=0, help="0 = all components of the incumbent")
    ap.add_argument("--out", default="results/trials")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    tag = f"{args.task}_{args.incumbent}_{args.method}"
    out = os.path.join(args.out, args.model, tag + ".npz")
    if os.path.exists(out) and not args.force:
        print("exists:", out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([args.seed, 7]).permutation(len(ids))
    a, b = args.n_disc_templates, args.n_disc_templates + args.n_screen_templates
    disc_ids = [ids[i] for i in perm[:a]]
    screen_ids = [ids[i] for i in perm[a:b]]
    trial_ids = [ids[i] for i in perm[b:]]
    disc = task.sample(tok, disc_ids, args.n_disc_per, np.random.default_rng([args.seed, 11]))
    screen = task.sample(tok, screen_ids, args.screen_per, np.random.default_rng([args.seed, 19]))
    screen1 = task.sample(tok, screen_ids, args.screen_first, np.random.default_rng([args.seed, 23]))
    # the trial prompts are independent draws from the mixture over the trial templates, so that the
    # exact prompt-level tests apply as stated (a fixed number per template would be a stratified sample)
    trial = sample_iid(task, tok, trial_ids, len(trial_ids) * args.trial_per, np.random.default_rng([args.seed, 29]))

    eng = Engine(model, "layer")
    units = eng.patcher.units
    names, N = units.names(), eng.N
    t0 = time.time()
    scores, _ = discover(eng, disc, args.method, seed=args.seed)
    order = np.argsort(-scores, kind="stable")
    info = {}

    # ---- the incumbent -------------------------------------------------------
    if args.incumbent == "ioi_published":
        from psf.ioi import ioi_circuit_heads

        if args.task != "ioi" or args.model != "gpt2":
            raise SystemExit("the published circuit is defined for IOI on GPT-2 small")
        fixed = np.array([units.mlp(l) for l in range(units.L)])  # always kept, not components
        comps = np.array(sorted(units.head(l, h) for (l, h) in ioi_circuit_heads()))
        inc = np.zeros(N, dtype=bool)
        inc[fixed] = True
        inc[comps] = True
        outside = np.array([i for i in range(units.L * units.H) if not inc[i]])  # other heads
        info["incumbent_rule"] = "published 26 heads, MLP layers always kept"
    else:
        ks = size_grid("layer", N)
        path = path_from_scores(scores, ks)
        res_path = eng.evaluate(screen, path)
        S = res_path["agree"].astype(np.float64)[:, ::-1]  # largest circuit first
        sel = select_certified(S, args.tau, args.alpha)["selected"]
        rule = "certified"
        if sel is None:
            sel, rule = select_naive(S, args.tau), "naive (nothing certified on the screen fold)"
        if sel is None:
            sel, rule = 0, "full model (target not reached)"
        k_inc = ks[::-1][sel]
        inc = path[::-1][sel].copy()
        comps = np.flatnonzero(inc)
        comps = comps[np.argsort(-scores[comps], kind="stable")]  # most important first
        outside = np.flatnonzero(~inc)
        info.update({"incumbent_rule": rule, "incumbent_size": int(k_inc), "path_sizes": ks,
                     "screen_path_agree": res_path["agree"].mean(0).tolist()})
    if args.max_components and len(comps) > args.max_components:
        comps = comps[: args.max_components]
    K = len(comps)
    print(f"{tag}: incumbent of {int(inc.sum())} units ({info['incumbent_rule']}), {K} components, "
          f"{len(outside)} outside units; screen {n_prompts(screen)} prompts, trial {n_prompts(trial)} prompts",
          flush=True)

    # ---- nominate substitutes on the screen fold -----------------------------
    def swap(j, u):
        m = inc.copy()
        m[j] = False
        if u >= 0:
            m[u] = True
        return m

    pairs = [(j, u) for j in comps for u in outside]
    t1 = time.time()
    first = eng.evaluate(screen1, np.array([swap(j, u) for j, u in pairs]))["agree"].mean(0)
    first = first.reshape(K, len(outside))
    short = np.argsort(-first, axis=1, kind="stable")[:, : args.keep_first]
    pairs2 = [(comps[c], outside[u]) for c in range(K) for u in short[c]]
    second = eng.evaluate(screen, np.array([swap(j, u) for j, u in pairs2]))["agree"].mean(0)
    second = second.reshape(K, -1)
    top = np.argsort(-second, axis=1, kind="stable")[:, : args.n_subs]
    subs = np.array([[outside[short[c, t]] for t in top[c]] for c in range(K)])
    t2 = time.time()

    # ---- the trial -----------------------------------------------------------
    masks, comp_of, added = [inc.copy()], [-1], [-1]
    for c, j in enumerate(comps):
        masks.append(swap(j, -1))
        comp_of.append(int(j))
        added.append(-1)
        for u in subs[c]:
            masks.append(swap(j, int(u)))
            comp_of.append(int(j))
            added.append(int(u))
    masks = np.array(masks)
    res = eng.evaluate(trial, masks)
    res_screen = eng.evaluate(screen, masks)
    t3 = time.time()
    meta = {"task": args.task, "model": args.model, "method": args.method, "incumbent": args.incumbent,
            "tau": args.tau, "alpha": args.alpha, "seed": args.seed, "N": N, "unit_names": names,
            "components": [int(j) for j in comps], "n_outside": int(len(outside)),
            "disc_templates": disc_ids, "screen_templates": screen_ids, "trial_templates": trial_ids,
            "n_trial": n_prompts(trial), "n_screen": n_prompts(screen), "trial_sampling": "iid over templates",
            "seconds_discovery": t1 - t0, "seconds_screen": t2 - t1, "seconds_trial": t3 - t2,
            "screen_passes": int(len(pairs) * n_prompts(screen1) + len(pairs2) * n_prompts(screen)),
            "trial_passes": int(masks.shape[0] * n_prompts(trial)), **info}
    arrays = {"masks": pack(masks), "component": np.array(comp_of), "added": np.array(added),
              "importance": scores.astype(np.float32), "screen_first": first.astype(np.float32),
              "outside": outside.astype(np.int64), "substitutes": subs.astype(np.int64)}
    arrays.update(flatten("trial", res))
    arrays.update(flatten("screen", res_screen))
    np.savez_compressed(out, meta=json.dumps(meta), **arrays)
    a_inc = res["agree"][:, 0].mean()
    print(f"  incumbent agreement on the trial fold: {a_inc:.4f}; discovery {t1 - t0:.0f}s, "
          f"screen {t2 - t1:.0f}s, trial {t3 - t2:.0f}s", flush=True)
    drops = a_inc - res["agree"][:, 1:].mean(0)
    plain = np.array(added[1:]) == -1
    print(f"  knock-out drops: median {np.median(drops[plain]):+.4f}, max {drops[plain].max():+.4f}; "
          f"best-substitute drops: median {np.median(drops[~plain].reshape(K, -1).min(1)):+.4f}", flush=True)
    eng.close()


if __name__ == "__main__":
    main()

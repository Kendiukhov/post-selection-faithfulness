"""Control circuits for the component trials (PROTOCOL.md amendment of 2026-12-18 06:00).

A rival "the incumbent with component j swapped for unit u" can be within the
tolerance of the incumbent for two different reasons:

* u takes over what j does (j is redundant given u), or
* u adds something of its own that compensates for losing j, whatever j is.

The trial cannot tell these apart.  This script scores, on the *same* trial
prompts, the augmented circuit ``incumbent + u`` for every nominated
substitute u.  In the augmented circuit the swap rival is the knock-out of j,
so ``theta(incumbent + u) - theta(swap(j, u))`` is the cost of losing j once
u is present.  A component is called *replaceable by u in the strict sense*
when both differences, against the incumbent and against the augmented
circuit, are below the tolerance (``analyze_trials.py``).

The trial prompts are regenerated from the seeds stored with the trial and
checked against it: the incumbent is re-scored and must reproduce the stored
logit differences.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import Engine, flatten, load, load_task, n_prompts, sample_iid, unpack


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", required=True, help="the trial file written by trial_study.py")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = args.trial.replace(".npz", "_controls.npz")
    if os.path.exists(out) and not args.force:
        print("exists:", out)
        return
    z = np.load(args.trial, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    N = int(meta["N"])
    masks = unpack(z["masks"], N)
    inc = masks[0]
    trial_ids = meta["trial_templates"]
    n_trial = int(meta["n_trial"])
    per = n_trial // len(trial_ids)
    if per * len(trial_ids) != n_trial:
        raise SystemExit("cannot recover the number of trial prompts per template")

    model, tok = load(meta["model"], args.device)
    task = load_task(meta["task"])
    trial = sample_iid(task, tok, trial_ids, len(trial_ids) * per, np.random.default_rng([int(meta["seed"]), 29]))
    if n_prompts(trial) != n_trial:
        raise SystemExit(f"regenerated {n_prompts(trial)} trial prompts, expected {n_trial}")

    subs = np.unique(z["substitutes"])
    aug = []
    for u in subs:
        m = inc.copy()
        if m[u]:
            raise SystemExit(f"substitute {u} is already in the incumbent")
        m[u] = True
        aug.append(m)
    cm = np.array([inc] + aug)
    eng = Engine(model, "layer")
    t0 = time.time()
    res = eng.evaluate(trial, cm)
    secs = time.time() - t0
    eng.close()

    # the regenerated prompts must be the trial prompts: the incumbent's logit differences must match
    d_ld = float(np.max(np.abs(res["ld"][:, 0] - z["trial_ld"][:, 0])))
    d_full = float(np.max(np.abs(res["ld_full"] - z["trial_ld_full"])))
    same_agree = bool(np.array_equal(res["agree"][:, 0], z["trial_agree"][:, 0]))
    print(f"check against the stored trial: max |dLD| incumbent {d_ld:.2e}, full model {d_full:.2e}, "
          f"agreement identical: {same_agree}", flush=True)
    if d_full > 1e-2 or d_ld > 1e-2:
        raise SystemExit("the regenerated prompts do not reproduce the stored trial")

    meta_out = {"trial": args.trial, "substitutes": [int(u) for u in subs], "n_trial": n_trial,
                "check_max_abs_dld_incumbent": d_ld, "check_max_abs_dld_full": d_full,
                "check_agree_identical": same_agree, "seconds": secs,
                "note": "row 0 is the incumbent (re-scored); row 1+i is the incumbent plus substitutes[i]"}
    arrays = {"masks": np.packbits(cm, axis=1), "added": np.array([-1] + [int(u) for u in subs])}
    arrays.update(flatten("trial", res))
    np.savez_compressed(out, meta=json.dumps(meta_out), **arrays)
    a0 = res["agree"][:, 0].mean()
    gains = res["agree"][:, 1:].mean(0) - a0
    names = meta["unit_names"]
    print(f"incumbent {a0:.4f}; gain from adding one substitute:", flush=True)
    for u, g in sorted(zip(subs, gains), key=lambda t: -t[1]):
        print(f"   {names[u]:>10s}  {g:+.4f}", flush=True)
    print(f"wrote {out} ({secs:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

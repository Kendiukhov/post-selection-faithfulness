"""Exploratory calibration of the mask penalty (PROTOCOL.md, Section 3).

For each penalty in the grid a hard-concrete mask is learned on 512 IOI
discovery prompts drawn with the calibration seed stream (999, .), and the
circuit the learner selects is scored on 512 fresh calibration prompts.  The
protocol picks, per granularity, the largest penalty whose circuit still
reaches decision agreement 0.90 on the fresh prompts.  None of these prompts is
used anywhere else.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from lm_common import Engine, load, load_task, n_prompts, nld


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="layer", choices=["layer", "neuron", "edge"])
    ap.add_argument("--task", default="ioi")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--lams", default="0.1,0.3,1,3,10")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--n_disc", type=int, default=512)
    ap.add_argument("--out", default="results/calibration")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"masks_{args.task}_{args.engine}.json")

    model, tok = load(args.model, args.device)
    task = load_task(args.task)
    ids = task.screened()
    perm = np.random.default_rng([999, 7]).permutation(len(ids))
    disc_ids = [ids[i] for i in perm[:32]]
    disc = task.sample(tok, disc_ids, args.n_disc // 32, np.random.default_rng([999, 31]))
    fresh = task.sample(tok, disc_ids, 16, np.random.default_rng([999, 37]))
    eng = Engine(model, args.engine)
    rows = []
    for lam in [float(x) for x in args.lams.split(",")]:
        t0 = time.time()
        logits = eng.learn_mask(disc, lam=lam, steps=args.steps, seed=999)
        own = eng.learned_circuit(logits)
        t1 = time.time()
        r_d, r_f = eng.evaluate(disc, own[None, :]), eng.evaluate(fresh, own[None, :])
        row = {
            "engine": args.engine, "lam": lam, "steps": args.steps, "kept": int(own.sum()), "N": eng.N,
            "kept_fraction": float(own.mean()),
            "agree_disc": float(r_d["agree"].mean()), "agree_fresh": float(r_f["agree"].mean()),
            "nld_disc": float(nld(r_d["ld"], r_d["ld_full"], r_d["ld_empty"])[0]),
            "nld_fresh": float(nld(r_f["ld"], r_f["ld_full"], r_f["ld_empty"])[0]),
            "kl_fresh": float(r_f["kl"].mean()),
            "seconds_learn": t1 - t0, "seconds_eval": time.time() - t1,
            "n_disc": n_prompts(disc), "n_fresh": n_prompts(fresh),
        }
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        with open(path, "w") as f:
            json.dump(rows, f, indent=1)
    ok = [r for r in rows if r["agree_fresh"] >= 0.90]
    chosen = max(ok, key=lambda r: r["lam"])["lam"] if ok else min(r["lam"] for r in rows)
    print(f"chosen penalty for {args.engine}: {chosen}")
    with open(path, "w") as f:
        json.dump({"rows": rows, "chosen": chosen, "rule": "largest penalty with fresh agreement >= 0.90"}, f, indent=1)
    eng.close()


if __name__ == "__main__":
    main()

"""Same-data versus fresh-prompt versus fresh-template faithfulness (no GPU).

Reads the replicates written by ``gen_study.py`` and reports, for every task,
granularity, method and discovery size:

* the scores of the reported circuit on its own discovery prompts, on fresh
  prompts from the same templates and on prompts from new templates;
* the gap (same data minus fresh prompts) and the template penalty (fresh
  prompts minus new templates), each with a t interval over replicates -- the
  unit of replication here is the discovery set, not the evaluation prompt;
* test T1 of the protocol where it applies.

The "reported circuit" is the circuit a practitioner would report: for learned
masks the circuit the learner selects; for ranking methods the smallest circuit
on the path whose normalised logit difference *on the discovery prompts*
reaches 0.85 (the rule in common use), and, for comparison, fixed sizes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats

SCORES = ("nld", "agree", "ldfid", "top1", "klfid")


def split_scores(z, pre: str) -> dict:
    ld = z[f"{pre}_ld"].astype(np.float64)
    full = z[f"{pre}_ld_full"].astype(np.float64)
    empty = z[f"{pre}_ld_empty"].astype(np.float64)
    return {
        "nld": (ld.mean(0) - empty.mean()) / (full.mean() - empty.mean()),
        "agree": z[f"{pre}_agree"].mean(0),
        "ldfid": (np.abs(ld - full[:, None]) <= 0.5 * np.abs(full)[:, None]).mean(0),
        "top1": z[f"{pre}_top1"].mean(0),
        "klfid": (z[f"{pre}_kl"] <= 0.1).mean(0),
        "kl": z[f"{pre}_kl"].mean(0),
    }


def tci(x, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        return [float(x.mean()), None, None]
    h = stats.t.ppf(1 - alpha / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="results/gen")
    ap.add_argument("--out", default="results/gen_analysis")
    ap.add_argument("--target", type=float, default=0.85)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cells = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.gen, "*", "*", "*.npz"))):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        sc = {p: split_scores(z, p) for p in ("disc", "fresh", "new")}
        sizes = np.asarray(meta["sizes"])
        own = meta.get("own_index", -1)
        picks = {}
        if own >= 0:
            picks["own"] = own
        path_idx = [i for i in range(len(sizes)) if i != own]
        if meta["method"] != "acdc":
            ok = [i for i in path_idx if sc["disc"]["nld"][i] >= args.target]
            if ok:
                picks["rule85"] = min(ok, key=lambda i: sizes[i])
            for frac in (0.25, 0.5):
                tgt = frac * meta["N"]
                picks[f"size{int(frac * 100)}"] = min(path_idx, key=lambda i: abs(sizes[i] - tgt))
        else:
            for i in path_idx:
                picks[f"tau{meta['taus'][i]}"] = i
        rec = {"rep": meta["rep"], "n_disc": meta["n_disc"], "picks": {}}
        for name, i in picks.items():
            rec["picks"][name] = {"size": int(sizes[i]),
                                  **{f"{s}_{p}": float(sc[p][s][i]) for s in SCORES for p in sc}}
        cells[(meta["model"], meta["task"], meta["engine"], meta["method"], meta["n_disc"])].append(rec)

    out = []
    for (model, task, engine, method, n), recs in sorted(cells.items()):
        row = {"model": model, "task": task, "engine": engine, "method": method, "n_disc": n,
               "reps": len(recs), "picks": {}}
        names = sorted({k for r in recs for k in r["picks"]})
        for name in names:
            rr = [r["picks"][name] for r in recs if name in r["picks"]]
            cell = {"reps": len(rr), "size_median": float(np.median([r["size"] for r in rr]))}
            for s in SCORES:
                d, f, w = (np.array([r[f"{s}_{p}"] for r in rr]) for p in ("disc", "fresh", "new"))
                cell[s] = {"same_data": tci(d), "fresh_prompts": tci(f), "new_templates": tci(w),
                           "gap": tci(d - f), "template_penalty": tci(f - w)}
                cell[s]["gaps"] = (d - f).tolist()
                cell[s]["template_penalties"] = (f - w).tolist()
                cell[s]["values"] = {"same": d.tolist(), "fresh": f.tolist(), "new": w.tolist()}
                # the replicates of the registered design (the first five), kept apart from later additions
                cell[s]["first5"] = {"same_data": tci(d[:5]), "fresh_prompts": tci(f[:5]),
                                     "new_templates": tci(w[:5]), "gap": tci((d - f)[:5]),
                                     "template_penalty": tci((f - w)[:5]), "reps": int(min(5, d.size))}
                if s == "nld" and len(rr) >= 3:
                    x = d - f
                    t = (x.mean() - 0.05) / (x.std(ddof=1) / np.sqrt(x.size) + 1e-300)
                    # the registered test (PROTOCOL.md, T1): one-sided t test of E[gap] <= 0.05
                    cell[s]["p_gap_gt_0.05"] = float(stats.t.sf(t, x.size - 1))
                    # the same test on the replicates of the registered design only (the first five)
                    x5 = x[:5]
                    if x5.size >= 3:
                        t5 = (x5.mean() - 0.05) / (x5.std(ddof=1) / np.sqrt(x5.size) + 1e-300)
                        cell[s]["p_gap_gt_0.05_first5"] = float(stats.t.sf(t5, x5.size - 1))
                        cell[s]["gap_first5"] = tci(x5)
                    # exact and assumption-free: sign test of "median gap <= 0.05" over all replicates
                    k = int((x > 0.05).sum())
                    cell[s]["n_gap_gt_0.05"] = k
                    cell[s]["p_sign_gap_gt_0.05"] = float(stats.binom.sf(k - 1, x.size, 0.5))
                    cell[s]["p_sign_gap_gt_0"] = float(stats.binom.sf(int((x > 0).sum()) - 1, x.size, 0.5))
            row["picks"][name] = cell
        out.append(row)
        key = "own" if "own" in row["picks"] else ("rule85" if "rule85" in row["picks"] else names[0])
        c = row["picks"][key]
        print(f"[{task}/{engine}/{method}] n={n:4d} reps={c['reps']} pick={key} size~{c['size_median']:.0f}: "
              f"NLD same {c['nld']['same_data'][0]:.3f} fresh {c['nld']['fresh_prompts'][0]:.3f} "
              f"new {c['nld']['new_templates'][0]:.3f} | gap {c['nld']['gap'][0]:+.3f} "
              f"[{c['nld']['gap'][1]}, {c['nld']['gap'][2]}] | agree gap {c['agree']['gap'][0]:+.3f}", flush=True)
    # ---- which discovery method returns the more faithful circuit? ------------------------
    # The unit is the discovery set: within a replicate all methods saw the same discovery
    # prompts and are scored on the same fresh prompts, so the comparison is a paired sign
    # test over replicates (at matched circuit size where sizes are on a common grid).
    methods = []
    by = defaultdict(dict)
    for (model, task, engine, method, n), recs in cells.items():
        by[(model, task, engine, n)][method] = {r["rep"]: r for r in recs}
    for (model, task, engine, n), ms in sorted(by.items()):
        names = sorted(ms)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                A, B = ms[names[i]], ms[names[j]]
                common = sorted(set(A) & set(B))
                for pick in ("size25", "size50", "rule85"):
                    diffs = [A[r]["picks"][pick]["nld_fresh"] - B[r]["picks"][pick]["nld_fresh"]
                             for r in common if pick in A[r]["picks"] and pick in B[r]["picks"]]
                    if len(diffs) < 3:
                        continue
                    x = np.asarray(diffs)
                    k = int((x > 0).sum())
                    two_sided = float(min(1.0, 2 * min(stats.binom.sf(k - 1, x.size, 0.5),
                                                       stats.binom.cdf(k, x.size, 0.5))))
                    methods.append({"model": model, "task": task, "engine": engine, "n_disc": n,
                                    "a": names[i], "b": names[j], "pick": pick, "replicates": int(x.size),
                                    "mean_difference_fresh_nld": float(x.mean()), "a_better_in": k,
                                    "sign_test_two_sided": two_sided,
                                    "smallest_attainable_p": float(2 * 0.5 ** x.size)})
    with open(os.path.join(args.out, "methods.json"), "w") as f:
        json.dump(methods, f, indent=1)
    with open(os.path.join(args.out, "gen.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.join(args.out, "gen.json"))


if __name__ == "__main__":
    main()

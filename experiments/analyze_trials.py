"""Component verdicts from the circuit trials (no GPU).

Reads the trial files written by ``trial_study.py`` and, for the published IOI
circuit, the per-prompt attribution cache written by ``rival_class.py``.

For every component of an incumbent circuit the trial supplies the scores of
the incumbent and of its rivals -- the incumbent without the component, and
the incumbent with the component replaced by each of a few substitutes that
were nominated on other templates -- on the same fresh prompts.  The analysis
declares each component

    necessary      every rival is worse than the incumbent by more than eps,
    dispensable    a named rival is within eps of the incumbent,
    unresolved     neither can be shown,

with the family-wise error split as fixed in PROTOCOL.md (section 7, 04:01):
"necessary" by an intersection-union test with a Holm correction at alpha/2,
"dispensable" by an exact upper bound at alpha/(2K) per component, divided
further by the number of rivals of the component.

The same verdicts are computed with the template as the unit of replication
(per-template mean differences, mixture-of-bets bounds), which is what a claim
about new templates needs.

T3 of the protocol: for the 26 published IOI heads the verdicts are crossed
with *stability*, the frequency with which a head enters the top-k
attribution-patching circuit over 1,000 subsamples of 100 discovery prompts.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import glob
import json
import math
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from psf.exact import betting_lcb  # noqa: E402
from psf.trials import (  # noqa: E402
    paired_difference_bounds,
    prompts_to_resolve,
    pvalue_within,
    pvalue_worse_by_more_than,
    template_difference_bounds,
)

SCORES = ("agree", "ldfid", "top1", "klfid")


def load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta"}
    d["meta"] = json.loads(str(z["meta"]))
    return d


def binary_scores(d: dict, pre: str = "trial") -> dict:
    ld, full = d[f"{pre}_ld"].astype(np.float64), d[f"{pre}_ld_full"].astype(np.float64)
    return {
        "agree": d[f"{pre}_agree"].astype(np.float64),
        "ldfid": (np.abs(ld - full[:, None]) <= 0.5 * np.abs(full)[:, None]).astype(np.float64),
        "top1": d[f"{pre}_top1"].astype(np.float64),
        "klfid": (d[f"{pre}_kl"] <= 0.1).astype(np.float64),
    }


def holm(p: np.ndarray, alpha: float) -> np.ndarray:
    """Holm's step-down procedure: boolean mask of rejected hypotheses."""
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    rej = np.zeros(p.size, dtype=bool)
    for rank, i in enumerate(order):
        if p[i] <= alpha / (p.size - rank):
            rej[i] = True
        else:
            break
    return rej


def template_pvalue(a: np.ndarray, b: np.ndarray, tmpl: np.ndarray, delta: float, direction: str) -> float:
    """Smallest level at which the template-level bound excludes ``delta``:
    ``direction="worse"`` tests H0: difference <= delta, ``"within"`` tests H0: difference >= delta."""
    lo_log, hi_log = -60.0, 0.0  # bisection on log alpha
    labs, inv = np.unique(tmpl, return_inverse=True)
    diff = np.bincount(inv, weights=a - b) / np.bincount(inv)
    y = ((diff + 1.0) / 2.0 if direction == "worse" else (1.0 - diff) / 2.0)[:, None]
    target = (delta + 1.0) / 2.0 if direction == "worse" else (1.0 - delta) / 2.0

    def excluded(log_alpha: float) -> bool:
        return bool(betting_lcb(y, log_alpha)[0] > target)

    if not excluded(hi_log - 1e-9):
        return 1.0
    if excluded(lo_log):
        return math.exp(lo_log)
    for _ in range(40):
        mid = 0.5 * (lo_log + hi_log)
        if excluded(mid):
            hi_log = mid
        else:
            lo_log = mid
    return math.exp(hi_log)


def verdicts(d: dict, score: str, eps: float, alpha: float, ctrl: dict | None = None) -> dict:
    """Prompt-level and template-level verdicts for every component.

    With ``ctrl`` (the control file of ``trial_controls.py``: the incumbent plus
    each substitute, scored on the same trial prompts) every swap rival is also
    compared with the augmented circuit ``incumbent + u``; a component is
    *replaceable in the strict sense* when, for one of its rivals, both the
    registered difference (incumbent minus rival) and the control difference
    (augmented circuit minus rival) are shown to be below ``eps`` at the
    registered level.  A false strict claim needs one of the two statements to
    be false, and each is tested at that level, so no further correction is
    needed.  For the knock-out rival the augmented circuit is the incumbent
    itself.
    """
    S = binary_scores(d)[score]
    tmpl = d["trial_template"]
    comp, added = d["component"], d["added"]
    names = d["meta"]["unit_names"]
    comps = d["meta"]["components"]
    K = len(comps)
    inc = S[:, 0]
    aug = {}
    if ctrl is not None:
        Sc = binary_scores(ctrl)[score]
        if not np.array_equal(Sc[:, 0], inc):
            raise SystemExit("the control file does not reproduce the incumbent of the trial")
        for col, u in enumerate(ctrl["added"]):
            if u >= 0:
                aug[int(u)] = Sc[:, col]
    n_all_rivals = int(np.sum(comp >= 0))
    rows = []
    for j in comps:
        cols = np.flatnonzero(comp == j)
        recs = []
        for c in cols:
            r = S[:, c]
            lo, hi = paired_difference_bounds(inc, r, alpha / (2 * K))
            tl, th, _ = template_difference_bounds(inc, r, tmpl, alpha / (2 * K))
            rec = {
                "rival": "knock-out" if added[c] < 0 else f"swap in {names[added[c]]}",
                "substitute": None if added[c] < 0 else names[added[c]],
                "theta": float(r.mean()), "drop": float(inc.mean() - r.mean()),
                "discordance": float(np.abs(inc - r).mean()),
                "p_worse": pvalue_worse_by_more_than(inc, r, eps), "p_within": pvalue_within(inc, r, eps),
                "p_worse_any": pvalue_worse_by_more_than(inc, r, 0.0),
                "p_better_any": pvalue_worse_by_more_than(r, inc, 0.0),
                "lo": lo, "hi": hi,
                "tp_worse": template_pvalue(inc, r, tmpl, eps, "worse"),
                "tp_within": template_pvalue(inc, r, tmpl, eps, "within"),
                "t_lo": tl, "t_hi": th,
                "prompts_to_resolve": prompts_to_resolve(inc, r, eps, alpha / (2 * K)),
            }
            if ctrl is not None:
                a = aug.get(int(added[c]), inc) if added[c] >= 0 else inc
                rec["theta_augmented"] = float(a.mean())
                rec["gain_substitute_alone"] = float(a.mean() - inc.mean())
                rec["drop_from_augmented"] = float(a.mean() - r.mean())
                rec["p_within_control"] = pvalue_within(a, r, eps)
                rec["tp_within_control"] = template_pvalue(a, r, tmpl, eps, "within")
                rec["p_within_strict"] = max(rec["p_within"], rec["p_within_control"])
                rec["tp_within_strict"] = max(rec["tp_within"], rec["tp_within_control"])
            recs.append(rec)
        best = int(np.argmin([r["drop"] for r in recs]))
        nr = len(recs)
        # bounds on the smallest drop over the rivals that hold although the minimiser is unknown:
        # the smallest per-rival lower bound (no correction needed) and the smallest per-rival
        # upper bound at the level divided by the number of rivals
        lo_min = min(r["lo"] for r in recs)
        hi_min = min(paired_difference_bounds(inc, S[:, c], alpha / (2 * K * nr))[1] for c in cols)
        t_hi_min = min(template_difference_bounds(inc, S[:, c], tmpl, alpha / (2 * K * nr))[1] for c in cols)
        rows.append({
            "component": names[j], "unit": int(j), "rivals": recs, "n_rivals": len(recs),
            "drop_knockout": recs[0]["drop"], "drop_best_rival": recs[best]["drop"],
            "best_rival": recs[best]["rival"],
            "smallest_drop_lower": lo_min, "smallest_drop_upper": hi_min,
            "smallest_drop_lower_templates": min(r["t_lo"] for r in recs),
            "smallest_drop_upper_templates": t_hi_min,
            "p_necessary": max(r["p_worse"] for r in recs),
            "p_dispensable": min(1.0, len(recs) * min(r["p_within"] for r in recs)),
            "tp_necessary": max(r["tp_worse"] for r in recs),
            "tp_dispensable": min(1.0, len(recs) * min(r["tp_within"] for r in recs)),
            "p_necessary_knockout_only": recs[0]["p_worse"],
            "p_any_effect_knockout": recs[0]["p_worse_any"],
            # removable outright: the knock-out rival alone is within eps, at the registered level
            "removable_by_knockout": bool(nr * recs[0]["p_within"] <= alpha / (2 * K)),
            "removable_by_knockout_templates": bool(nr * recs[0]["tp_within"] <= alpha / (2 * K)),
            # a rival significantly more faithful than the incumbent (Bonferroni over every rival of every component)
            "rival_better_significant": bool(min(r["p_better_any"] for r in recs) <= alpha / max(n_all_rivals, 1)),
            "best_rival_p_better": float(min(r["p_better_any"] for r in recs)),
        })
        if ctrl is not None:
            rows[-1]["p_dispensable_strict"] = min(1.0, nr * min(r["p_within_strict"] for r in recs))
            rows[-1]["tp_dispensable_strict"] = min(1.0, nr * min(r["tp_within_strict"] for r in recs))
            swaps = [r for r in recs if r["substitute"] is not None]
            if swaps:
                bs = max(swaps, key=lambda r: r["gain_substitute_alone"])
                rows[-1]["largest_gain_substitute_alone"] = bs["gain_substitute_alone"]
                rows[-1]["largest_gain_substitute"] = bs["substitute"]
    keys = [("verdict", "p_necessary", "p_dispensable"), ("verdict_templates", "tp_necessary", "tp_dispensable")]
    if ctrl is not None:
        keys += [("verdict_strict", "p_necessary", "p_dispensable_strict"),
                 ("verdict_strict_templates", "tp_necessary", "tp_dispensable_strict")]
    for key, pn, pd in keys:
        nec = holm(np.array([r[pn] for r in rows]), alpha / 2)
        for r, is_nec in zip(rows, nec):
            if is_nec:
                r[key] = "necessary"
            elif r[pd] <= alpha / (2 * K):
                r[key] = "dispensable"
            else:
                r[key] = "unresolved"
            if r[key] == "dispensable":
                which = {"verdict": "p_within", "verdict_templates": "tp_within",
                         "verdict_strict": "p_within_strict", "verdict_strict_templates": "tp_within_strict"}[key]
                r[key + "_substitute"] = min(r["rivals"], key=lambda x: x[which])["rival"]
    # what the usual knock-out analysis would say: the component "matters" if removing it
    # alone lowers the score significantly (Holm over components), with no rival considered
    ko = holm(np.array([r["p_any_effect_knockout"] for r in rows]), alpha)
    ko_eps = holm(np.array([r["p_necessary_knockout_only"] for r in rows]), alpha)
    for r, a, b in zip(rows, ko, ko_eps):
        r["knockout_significant"] = bool(a)
        r["knockout_necessary_eps"] = bool(b)
    count = lambda key: {v: sum(r[key] == v for r in rows) for v in ("necessary", "dispensable", "unresolved")}
    out = {"score": score, "K": K, "n_trial": int(S.shape[0]), "G_trial": int(np.unique(tmpl).size),
           "theta_incumbent": float(inc.mean()), "eps": eps, "alpha": alpha,
           "counts_prompt_level": count("verdict"), "counts_template_level": count("verdict_templates"),
           "knockout_significant": int(ko.sum()), "knockout_necessary_eps": int(ko_eps.sum()),
           "necessary_by_knockout_but_not_with_substitution": [
               r["component"] for r in rows if r["knockout_necessary_eps"] and r["verdict"] != "necessary"],
           "n_rivals_all": n_all_rivals,
           "rival_better_significant": [r["component"] for r in rows if r["rival_better_significant"]],
           "rival_better_point": [r["component"] for r in rows if r["drop_best_rival"] < 0],
           "removable_by_knockout": [r["component"] for r in rows if r["removable_by_knockout"]],
           "components": rows}
    if ctrl is not None:
        out["counts_strict_prompt_level"] = count("verdict_strict")
        out["counts_strict_template_level"] = count("verdict_strict_templates")
        out["substitute_gain_alone"] = {names[u]: float(v.mean() - inc.mean()) for u, v in aug.items()}
    return out


def stability(attr_path: str, heads: list, n_units: int, ks: tuple, R: int, size: int, seed: int) -> dict:
    """Inclusion frequency of each unit in the top-k attribution circuit over subsamples."""
    z = np.load(attr_path)
    out = {}
    rng = np.random.default_rng(seed)
    for meth in ("atp", "ig"):
        A = z[meth].astype(np.float64)
        n = A.shape[0]
        freq = {k: np.zeros(n_units) for k in ks}
        for _ in range(R):
            idx = rng.choice(n, size=size, replace=False)
            s = np.abs(A[idx].mean(0))
            order = np.argsort(-s, kind="stable")
            for k in ks:
                freq[k][order[:k]] += 1
        out[meth] = {str(k): (freq[k] / R).tolist() for k in ks}
        out[meth]["n_cache"] = int(n)
    return out


IOI_GROUPS = {
    "name_mover": [(9, 9), (10, 0), (9, 6)],
    "backup_name_mover": [(10, 10), (10, 6), (10, 2), (10, 1), (11, 2), (9, 7), (9, 0), (11, 9)],
    "negative_name_mover": [(10, 7), (11, 10)],
    "s_inhibition": [(7, 3), (7, 9), (8, 6), (8, 10)],
    "induction": [(5, 5), (5, 8), (5, 9), (6, 9)],
    "duplicate_token": [(0, 1), (0, 10), (3, 0)],
    "previous_token": [(2, 2), (4, 11)],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="results/trials")
    ap.add_argument("--rivals", default="results/rivals")
    ap.add_argument("--out", default="results/trials_analysis")
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--k90", type=int, default=64)
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    res = {}
    for path in sorted(glob.glob(os.path.join(args.trials, "*", "*.npz"))):
        if path.endswith("_controls.npz"):
            continue
        d = load(path)
        m = d["meta"]
        cpath = path.replace(".npz", "_controls.npz")
        ctrl = load(cpath) if os.path.exists(cpath) else None
        key = f"{m['model']}/{m['task']}/{m['incumbent']}"
        entry = {"meta": {k: m[k] for k in ("task", "model", "incumbent", "n_trial", "n_screen", "incumbent_rule",
                                            "screen_passes", "trial_passes") if k in m},
                 "incumbent_size": int(np.unpackbits(d["masks"], axis=1)[0, : m["N"]].sum()), "scores": {},
                 "controls": ctrl is not None}
        for score in SCORES:
            entry["scores"][score] = verdicts(d, score, args.eps, args.alpha, ctrl)
            v = entry["scores"][score]
            print(f"[{key}/{score}] incumbent {v['theta_incumbent']:.3f} on {v['n_trial']} prompts "
                  f"({v['G_trial']} templates), {v['K']} components: prompt level {v['counts_prompt_level']}, "
                  f"template level {v['counts_template_level']}; knock-out alone significant for "
                  f"{v['knockout_significant']}, 'necessary' by knock-out but not once substitutes are allowed: "
                  f"{len(v['necessary_by_knockout_but_not_with_substitution'])}", flush=True)
            if ctrl is not None:
                print(f"      strict (with control circuits): prompt level {v['counts_strict_prompt_level']}, "
                      f"template level {v['counts_strict_template_level']}; rival significantly better for "
                      f"{len(v['rival_better_significant'])} (point estimate {len(v['rival_better_point'])}); "
                      f"removable outright {v['removable_by_knockout']}", flush=True)
        if m["incumbent"] == "ioi_published":
            attr = os.path.join(args.rivals, m["model"], "ioi_layer_attr.npz")
            if os.path.exists(attr):
                names = m["unit_names"]
                st = stability(attr, m["components"], m["N"], (38, args.k90), args.R, 100, args.seed)
                entry["stability"] = st
                # signed mean attribution (attribution patching): (corrupt - clean) * dLD/da estimates the change
                # in the logit difference when the unit is patched, so a positive value marks a unit whose clean
                # activation lowers the logit difference (opposes the answer); discovery ranks by the absolute value
                A_atp = np.load(attr)["atp"].astype(np.float64)
                signed = A_atp.mean(0)
                group_of = {f"{l}.{h}": g for g, hs in IOI_GROUPS.items() for (l, h) in hs}
                table = []
                for comp in entry["scores"]["agree"]["components"]:
                    u = comp["unit"]
                    head = comp["component"].replace("a", "").replace(".h", ".")
                    table.append({
                        "head": comp["component"], "unit": u, "group": group_of.get(head),
                        "stability_k38": st["atp"]["38"][u], "stability_k90": st["atp"][str(args.k90)][u],
                        "stability_ig_k38": st["ig"]["38"][u],
                        "attribution_mean": float(signed[u]), "opposes_answer": bool(signed[u] > 0),
                        **{f"verdict_{s}": next(c for c in entry["scores"][s]["components"] if c["unit"] == u)["verdict"]
                           for s in SCORES},
                        **({f"verdict_strict_{s}": next(c for c in entry["scores"][s]["components"]
                                                        if c["unit"] == u)["verdict_strict"] for s in SCORES}
                           if ctrl is not None else {}),
                        "verdict_templates_agree": comp["verdict_templates"],
                        "drop_knockout": comp["drop_knockout"], "drop_best_rival": comp["drop_best_rival"],
                        "best_rival": comp["best_rival"],
                        "substitute": comp.get("verdict_substitute"),
                        "substitute_strict": comp.get("verdict_strict_substitute"),
                        "largest_gain_substitute_alone": comp.get("largest_gain_substitute_alone"),
                        "largest_gain_substitute": comp.get("largest_gain_substitute"),
                        "removable_by_knockout": comp["removable_by_knockout"],
                    })
                entry["T3"] = {"rows": table}
                for s in SCORES:
                    stable = [r for r in table if r["stability_k38"] >= 0.95]
                    unstable = [r for r in table if r["stability_k38"] < 0.95]
                    cell = lambda rows, v, pre="verdict_": sum(r[f"{pre}{s}"] == v for r in rows)
                    entry["T3"][s] = {
                        "stable": {v: cell(stable, v) for v in ("necessary", "dispensable", "unresolved")},
                        "not_stable": {v: cell(unstable, v) for v in ("necessary", "dispensable", "unresolved")},
                        "stable_and_dispensable": [r["head"] for r in stable if r[f"verdict_{s}"] == "dispensable"],
                        "changed_conclusion": any(r[f"verdict_{s}"] == "dispensable" for r in stable),
                        "stable_k90": sum(r["stability_k90"] >= 0.95 for r in table),
                    }
                    if ctrl is not None:
                        entry["T3"][s]["stable_strict"] = {v: cell(stable, v, "verdict_strict_")
                                                           for v in ("necessary", "dispensable", "unresolved")}
                        entry["T3"][s]["stable_and_dispensable_strict"] = [
                            r["head"] for r in stable if r[f"verdict_strict_{s}"] == "dispensable"]
                        entry["T3"][s]["stable_dispensable_opposing"] = [
                            r["head"] for r in stable if r[f"verdict_{s}"] == "dispensable" and r["opposes_answer"]]
                    print(f"[T3/{s}] stable heads: {entry['T3'][s]['stable']}; not stable: "
                          f"{entry['T3'][s]['not_stable']}; stable and dispensable: "
                          f"{entry['T3'][s]['stable_and_dispensable']}"
                          + (f"; strict: {entry['T3'][s]['stable_strict']} "
                             f"{entry['T3'][s]['stable_and_dispensable_strict']}" if ctrl is not None else ""),
                          flush=True)
            else:
                print(f"[{key}] no attribution cache at {attr}: stability not computed", flush=True)
        res[key] = entry
        with open(os.path.join(args.out, "trials.json"), "w") as f:
            json.dump(res, f)
    print("wrote", os.path.join(args.out, "trials.json"))


if __name__ == "__main__":
    main()

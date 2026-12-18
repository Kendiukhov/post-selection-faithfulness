#!/usr/bin/env python
"""Screen every template of the five LM tasks with GPT-2 small.

For each task and each template this script draws ``--n`` prompts (default 48)
with a fixed seed, runs the model on the clean and on the corrupted prompts and
records, per template,

    family            the template's family tag
    n                 number of prompts
    n_tokens          token length T of the template's prompts
    ld_mean, ld_sd    mean and standard deviation (ddof=1) of the logit
                      difference  logsumexp(correct) - logsumexp(incorrect)
                      at the last position of the clean prompts
    accuracy          fraction of clean prompts with logit difference > 0
    ld_corrupt_mean   mean logit difference of the *corrupted* prompts scored
                      with the *clean* answer sets (near zero or negative if the
                      corruption removes the information)
    accuracy_corrupt  fraction of corrupted prompts with that difference > 0
    n_rejected        candidate prompts redrawn by the sampler because of the
                      equal-length / alignment constraint
    length_ok         sampling succeeded and n_rejected <= max_rejected * n
    ok                accuracy >= min_accuracy and length_ok

It writes ``results/tasks/<task>_screen.json``

    {"task", "model", "n_per_template", "seed", ..., "templates": {id: {...}},
     "summary": {...}}

and regenerates ``results/tasks/README.md`` from those files.
``LMTask.screened()`` reads the json.  The prompts of template k are exactly

    load_task(task).sample(tokenizer, None, n, numpy.random.default_rng(seed))[k]

Usage (a few minutes in total; about 106,000 short prompts):

    PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \\
        python scripts/screen_tasks.py --device mps

Use ``--out`` (and ``--data-dir``) to screen into another directory, for
example to try ``--prepend-bos`` without touching the shipped results.
"""

from __future__ import annotations

import argparse
import json
import os

# BLAS thread pools spin-wait; pin them before numpy is imported (see
# experiments/ioi_score_matrix.py).
for _v in (
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_v, "1")
# the tokenizer's own thread pool only slows short batches down on a busy machine
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from psf.lmtasks import TASK_NAMES, load_task, logit_diff_torch  # noqa: E402


def _round(x: float, k: int = 4) -> float:
    return float(np.round(float(x), k))


def last_logits(model, tokens, batch_size: int):
    """Last-position logits ``(n, vocab)`` for an ``(n, T)`` tensor of ids.

    Only the final position is passed through the unembedding, so memory stays
    at ``batch * vocab`` instead of ``batch * T * vocab``.
    """
    import torch

    out = []
    with torch.no_grad():
        for s0 in range(0, tokens.shape[0], batch_size):
            h = model.transformer(tokens[s0 : s0 + batch_size]).last_hidden_state[:, -1]
            out.append(model.lm_head(h).float())
    return torch.cat(out, dim=0)


def screen_task(name, tok, model, device, args) -> dict:
    """Screen one task; returns the dict that is written to ``<name>_screen.json``."""
    import torch

    task = load_task(name, args.data_dir)
    t0 = time.time()
    rows: dict = {}
    batches = {}
    for t in task.templates:
        try:
            # A fresh generator per template gives the same prompts as one call
            # for all templates (see LMTask.sample) and isolates failures.
            (b,) = task.sample(
                tok, [t.id], args.n, np.random.default_rng(args.seed),
                prepend_bos=args.prepend_bos,
            )
        except RuntimeError as err:
            rows[t.id] = {
                "family": t.family, "n": 0, "n_tokens": None, "ld_mean": None,
                "ld_sd": None, "accuracy": 0.0, "ld_corrupt_mean": None,
                "accuracy_corrupt": None, "n_rejected": None, "length_ok": False,
                "ok": False, "error": str(err),
            }
            continue
        batches[t.id] = b
    t_sample = time.time() - t0

    # one group of forward passes per token length: clean rows, then corrupted rows
    by_len: dict = {}
    for tid, b in batches.items():
        by_len.setdefault(b.T, []).append(tid)
    for T in sorted(by_len):
        ids = by_len[T]
        group = [batches[i] for i in ids]
        clean = np.concatenate([b.tokens for b in group])
        corrupt = np.concatenate([b.tokens_corrupt for b in group])
        toks = torch.as_tensor(np.concatenate([clean, corrupt]), device=device)
        logits = last_logits(model, toks, args.batch)
        n_rows = clean.shape[0]
        ld = logit_diff_torch(logits[:n_rows], group).cpu().double().numpy()
        ld_c = logit_diff_torch(logits[n_rows:], group).cpu().double().numpy()
        del logits
        s0 = 0
        for tid, b in zip(ids, group):
            x, xc = ld[s0 : s0 + b.n], ld_c[s0 : s0 + b.n]
            s0 += b.n
            acc = float(np.mean(x > 0))
            length_ok = bool(b.n_rejected <= args.max_rejected * b.n)
            rows[tid] = {
                "family": b.family,
                "n": b.n,
                "n_tokens": b.T,
                "ld_mean": _round(x.mean()),
                "ld_sd": _round(x.std(ddof=1)) if b.n > 1 else None,
                "accuracy": _round(acc),
                "ld_corrupt_mean": _round(xc.mean()),
                "accuracy_corrupt": _round(np.mean(xc > 0)),
                "n_rejected": int(b.n_rejected),
                "length_ok": length_ok,
                "ok": bool(acc >= args.min_accuracy and length_ok),
            }
    templates = {t.id: rows[t.id] for t in task.templates}  # file order
    return {
        "task": name,
        "model": args.model,
        "n_per_template": args.n,
        "seed": args.seed,
        "prepend_bos": bool(args.prepend_bos),
        "min_accuracy": args.min_accuracy,
        "max_rejected": args.max_rejected,
        "device": str(device),
        "torch": torch.__version__,
        "task_file": os.path.relpath(task.path, ROOT),
        "task_sha256": task.content_sha256,  # slots, roles and templates
        "seconds_sampling": round(t_sample, 1),
        "seconds": round(time.time() - t0, 1),
        "templates": templates,
        "summary": summarise(templates),
    }


def summarise(templates: dict) -> dict:
    """Task-level summary of the per-template rows."""
    rows = list(templates.values())
    done = [r for r in rows if r["n_tokens"] is not None]
    ok = [r for r in rows if r["ok"]]

    def stats(sel):
        if not sel:
            return {"n": 0}
        acc = np.array([r["accuracy"] for r in sel])
        ld = np.array([r["ld_mean"] for r in sel])
        ldc = np.array([r["ld_corrupt_mean"] for r in sel])
        nt = np.array([r["n_tokens"] for r in sel])
        return {
            "n": len(sel),
            "median_n_tokens": float(np.median(nt)),
            "min_n_tokens": int(nt.min()),
            "max_n_tokens": int(nt.max()),
            "mean_accuracy": _round(acc.mean()),
            "sd_accuracy_between_templates": _round(acc.std(ddof=1)) if len(sel) > 1 else None,
            "min_accuracy": _round(acc.min()),
            "mean_ld": _round(ld.mean()),
            "sd_ld_between_templates": _round(ld.std(ddof=1)) if len(sel) > 1 else None,
            "min_ld": _round(ld.min()),
            "max_ld": _round(ld.max()),
            "mean_ld_corrupt": _round(ldc.mean()),
        }

    families: dict = {}
    for r in rows:
        families.setdefault(r["family"], []).append(r)
    by_family = {}
    for fam, sel in families.items():
        good = [r for r in sel if r["ok"]]
        fin = [r for r in sel if r["n_tokens"] is not None]
        by_family[fam] = {
            "n": len(sel),
            "n_ok": len(good),
            "mean_accuracy_all": _round(np.mean([r["accuracy"] for r in sel])),
            "mean_accuracy_ok": _round(np.mean([r["accuracy"] for r in good])) if good else None,
            "mean_ld_all": _round(np.mean([r["ld_mean"] for r in fin])) if fin else None,
            "mean_ld_ok": _round(np.mean([r["ld_mean"] for r in good])) if good else None,
        }
    return {
        "n_templates": len(rows),
        "n_ok": len(ok),
        "n_failed_accuracy": sum(1 for r in rows if r["length_ok"] and not r["ok"]),
        "n_failed_length": sum(1 for r in rows if not r["length_ok"]),
        "n_rejected_total": int(sum(r["n_rejected"] or 0 for r in rows)),
        "n_families": len(families),
        "n_families_with_ok": sum(1 for v in by_family.values() if v["n_ok"] > 0),
        "all": stats(done),
        "ok": stats(ok),
        "by_family": by_family,
    }


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------


def _fmt(x, k=2):
    return "n/a" if x is None else f"{x:.{k}f}"


def write_readme(out_dir: str, data_dir) -> None:
    """Regenerate ``README.md`` from the ``*_screen.json`` files in ``out_dir``."""
    res = {}
    for name in TASK_NAMES:
        path = os.path.join(out_dir, f"{name}_screen.json")
        if os.path.exists(path):
            with open(path) as f:
                res[name] = json.load(f)
    if not res:
        return
    r0 = next(iter(res.values()))
    n = r0["n_per_template"]
    L = []
    L.append("# Template screening with GPT-2 small")
    L.append("")
    L.append(
        "Generated by `scripts/screen_tasks.py` from the `*_screen.json` files in this "
        "directory; do not edit by hand."
    )
    L.append("")
    L.append(
        f"Every template of `data/tasks/<task>.json` was scored on {n} prompts drawn with "
        f"`LMTask.sample` (seed {r0['seed']}, model `{r0['model']}`, device `{r0['device']}`, "
        f"{'with a' if r0['prepend_bos'] else 'no'} BOS token). The score of a prompt (\"LD\") is "
        "`logsumexp(logits[correct]) - logsumexp(logits[incorrect])` at the last position, which "
        "is the ordinary logit difference when both answer sets are single tokens; a prompt is "
        "answered correctly when LD > 0. A template **passes** when its accuracy is at least "
        f"{r0['min_accuracy']} and the sampler had to redraw at most {r0['max_rejected']:.0%} of "
        "the prompts to satisfy the equal-length constraint. `LMTask.screened()` returns the "
        "passing templates; templates that fail stay in the task files."
    )
    L.append("")
    L.append("## Summary")
    L.append("")
    L.append(
        "| task | templates written | passing | failed (accuracy) | failed (length) | families "
        "| median tokens | token range | mean accuracy | SD of accuracy between templates "
        "| mean LD | SD of mean LD between templates | mean LD of corrupted prompts |"
    )
    L.append("|" + "---|" * 13)
    for name, r in res.items():
        s = r["summary"]
        k = s["ok"]
        L.append(
            f"| `{name}` | {s['n_templates']} | {s['n_ok']} | {s['n_failed_accuracy']} "
            f"| {s['n_failed_length']} | {s['n_families']} | {_fmt(k.get('median_n_tokens'), 0)} "
            f"| {k.get('min_n_tokens')}-{k.get('max_n_tokens')} "
            f"| {_fmt(k.get('mean_accuracy'), 3)} "
            f"| {_fmt(k.get('sd_accuracy_between_templates'), 3)} | {_fmt(k.get('mean_ld'))} "
            f"| {_fmt(k.get('sd_ld_between_templates'))} | {_fmt(k.get('mean_ld_corrupt'))} |"
        )
    L.append("")
    L.append(
        "Columns from \"median tokens\" on are computed over the **passing** templates. The same "
        "statistics over all written templates:"
    )
    L.append("")
    L.append(
        "| task | templates | median tokens | token range | mean accuracy "
        "| SD of accuracy between templates | lowest accuracy | mean LD "
        "| SD of mean LD between templates | mean LD of corrupted prompts |"
    )
    L.append("|" + "---|" * 10)
    for name, r in res.items():
        a = r["summary"]["all"]
        L.append(
            f"| `{name}` | {a['n']} | {_fmt(a.get('median_n_tokens'), 0)} "
            f"| {a.get('min_n_tokens')}-{a.get('max_n_tokens')} "
            f"| {_fmt(a.get('mean_accuracy'), 3)} "
            f"| {_fmt(a.get('sd_accuracy_between_templates'), 3)} "
            f"| {_fmt(a.get('min_accuracy'), 3)} "
            f"| {_fmt(a.get('mean_ld'))} | {_fmt(a.get('sd_ld_between_templates'))} "
            f"| {_fmt(a.get('mean_ld_corrupt'))} |"
        )
    L.append("")
    L.append(
        "Reading the tables: \"mean accuracy\" and \"mean LD\" are averages over templates of the "
        "per-template accuracy and mean LD. The standard deviations are over templates (ddof = 1) "
        f"and therefore contain a sampling component from the {n} prompts per template in addition "
        "to genuine between-template variation. \"Mean LD of corrupted prompts\" scores each "
        "corrupted prompt with the answer sets of its clean twin; it should be near zero or "
        "negative."
    )
    L.append("")
    L.append("## Conventions and caveats common to all tasks")
    L.append("")
    if r0["prepend_bos"]:
        L.append(
            "- This run used `--prepend-bos`: every prompt starts with the BOS token. The default "
            "of `LMTask.sample`, as in `psf.ioi`, is no BOS token."
        )
    else:
        L.append(
            "- Prompts are tokenised without a BOS token, as in `psf.ioi`. Results with a BOS "
            "token can differ; re-run the screen with `--prepend-bos --out <dir>` before relying "
            "on `screened()` in that setting."
        )
    L.append(
        "- No template starts with a slot and every slot is preceded by a space. Fillers are "
        "single GPT-2 tokens only in their leading-space form, and without a BOS token GPT-2 small "
        "makes poor use of the content of position 0."
    )
    L.append(
        "- Clean and corrupted prompts of a pair have the same number of tokens and differ only at "
        "the critical filler position(s); all prompts of a template have the same length (at most "
        "28 tokens). The column \"failed (length)\" counts templates for which this could not be "
        "achieved without redrawing many prompts."
    )
    L.append(
        "- The pass criterion is deliberately mild (accuracy on a logit difference), and it is a "
        "selection on the model's behaviour: analyses of the passing templates are conditional on "
        "it. Counts of written and passing templates are given above so that the selection can be "
        "reported."
    )
    se = float(np.sqrt(r0["min_accuracy"] * (1 - r0["min_accuracy"]) / n))
    L.append(
        f"- With {n} prompts per template the standard error of an accuracy near the threshold "
        f"is about {se:.2f}, so a template whose accuracy is close to {r0['min_accuracy']} can "
        "pass or fail depending on the seed. The json files keep the accuracy of every template, "
        "and `LMTask.screened(min_accuracy)` accepts other thresholds."
    )
    L.append("")
    L.append("## Reproducing")
    L.append("")
    L.append("```")
    L.append(
        "PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        f"python scripts/screen_tasks.py --device {r0['device']}"
        + (" --prepend-bos" if r0["prepend_bos"] else "")
    )
    L.append(
        "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
        "python -m pytest tests/test_lmtasks.py -q -p no:cacheprovider"
    )
    L.append("```")
    L.append("")
    L.append(
        "`python scripts/screen_tasks.py --readme-only` rebuilds this file from the json files "
        "without running the model."
    )
    for name, r in res.items():
        s = r["summary"]
        L.append("")
        L.append(f"## `{name}`")
        L.append("")
        L.append(
            f"{s['n_templates']} templates written in {s['n_families']} families, {s['n_ok']} "
            f"passing ({s['n_failed_accuracy']} below the accuracy threshold, "
            f"{s['n_failed_length']} with a length problem; {s['n_rejected_total']} prompts "
            f"redrawn in total). Content hash of the task file (slots, roles, templates): "
            f"`{r['task_sha256'][:16]}`."
        )
        L.append("")
        L.append(
            "| family | written | passing | mean accuracy (all) | mean LD (all) "
            "| mean LD (passing) |"
        )
        L.append("|---|---|---|---|---|---|")
        for fam, v in s["by_family"].items():
            L.append(
                f"| `{fam}` | {v['n']} | {v['n_ok']} | {_fmt(v['mean_accuracy_all'], 3)} "
                f"| {_fmt(v['mean_ld_all'])} | {_fmt(v['mean_ld_ok'])} |"
            )
        failed = [(tid, row) for tid, row in r["templates"].items() if not row["ok"]]
        if failed:
            L.append("")
            L.append(
                "Templates that did not pass (accuracy): "
                + ", ".join(f"`{tid}` ({_fmt(row['accuracy'])})" for tid, row in failed)
                + "."
            )
        try:
            task = load_task(name, data_dir)
            notes, texts = task.notes, {t.id: t.text for t in task.templates}
        except (OSError, ValueError):
            notes, texts = [], {}
        if failed and texts:
            L.append("")
            for tid, row in failed:
                L.append(f"- `{tid}` ({row['family']}): `{texts.get(tid, '?')}`")
        if notes:
            L.append("")
            L.append("Notes from the task file:")
            L.append("")
            for note in notes:
                L.append(f"- {note}")
    L.append("")
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", nargs="*", default=list(TASK_NAMES), choices=TASK_NAMES)
    ap.add_argument("--n", type=int, default=48, help="prompts per template")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=256, help="rows per forward pass")
    ap.add_argument("--min-accuracy", type=float, default=0.75)
    ap.add_argument("--max-rejected", type=float, default=0.25,
                    help="largest tolerated fraction of redrawn prompts")
    ap.add_argument("--prepend-bos", action="store_true")
    ap.add_argument("--data-dir", default=None, help="default: data/tasks")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tasks"))
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--readme-only", action="store_true",
                    help="rebuild README.md from the json files in --out; no model is run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.readme_only:
        write_readme(args.out, args.data_dir)
        return

    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    device = torch.device(args.device)
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    model = GPT2LMHeadModel.from_pretrained(args.model).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    for name in args.tasks:
        res = screen_task(name, tok, model, device, args)
        path = os.path.join(args.out, f"{name}_screen.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
            f.write("\n")
        s = res["summary"]
        print(
            f"{name:16s} written {s['n_templates']:4d}  passing {s['n_ok']:4d}  "
            f"families {s['n_families']:3d}  acc(ok) {s['ok'].get('mean_accuracy')}  "
            f"LD(ok) {s['ok'].get('mean_ld')}  "
            f"[{res['seconds']} s, of which sampling {res['seconds_sampling']} s]",
            flush=True,
        )
    if not args.no_readme:
        write_readme(args.out, args.data_dir)


if __name__ == "__main__":
    main()

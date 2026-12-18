"""Numbers and the table for the appendix "Corrections to the first version".

The script only reads stored results; it runs no experiment.  It writes

  paper/generated/corrections.tex      one ``\\newcommand`` per number used in
                                       ``paper/sections/app_corrections.tex``
                                       (names: letters only, prefix ``\\Cor``)
  paper/generated/tab_corrections.tex  the re-analysis table, ``\\label{tab:corrections}``

Sources (all read-only)

  results/selection/selection_cached.json  the corrected re-analysis of the cached score
                                           matrices (experiments/selection_cached.py)
  results/ioi/ioi_analysis.json            stored results of the first version: IOI
  results/tiny/tiny_analysis.json          the same: small transformers
  results/synthetic/synthetic.json         the same: simulations
  results/adaptive/adaptive.json           the same: Thresholdout study
  results/ioi/greedy_analysis.json         the same: greedy pruner on GPT-2
  results/models/summary.json              the checkpoints trained for the first version
  the LaTeX source of the first version    four quotations (a replication count, two counts
                                           of models, a number of templates), looked for in
                                           ``submission/upload/source`` and then in ``paper``,
                                           or in ``--first-version-text``

Every value is fetched through ``Source.get``, which stops with a message that names the
file and the missing field.  Statements of the appendix that depend on the pattern of the
numbers (for example "in every replicate") are checked by ``require``: if a stored result
changes so that such a statement stops being true, the script stops and says which
statement has to be rewritten.  Nothing is written unless every check has passed.

Run from anywhere:

    python experiments/make_corrections.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SECTION = "paper/sections/app_corrections.tex"


class CorrectionsError(Exception):
    """A needed file or field is missing, or a checked statement no longer holds."""


def fail(msg: str) -> None:
    raise CorrectionsError(msg)


def shown(path: str) -> str:
    """A path as it is printed: relative to the repository if it lies inside it."""
    rel = os.path.relpath(path, ROOT)
    return path if rel.startswith("..") else rel


def require(cond: bool, statement: str) -> None:
    """Stop if a statement made in the appendix text is not true of the stored results."""
    if not cond:
        fail(f"the stored results no longer support a statement of {SECTION}: {statement}")


# --------------------------------------------------------------------------
# reading stored results
# --------------------------------------------------------------------------


class Source:
    """A JSON result file with strict field access."""

    def __init__(self, path: str, what: str):
        self.path = path
        self.rel = shown(path)
        if not os.path.isfile(path):
            fail(f"{what} not found: {path}")
        try:
            with open(path, encoding="utf-8") as f:
                self.data = json.load(f)
        except (OSError, ValueError) as e:
            fail(f"{what} could not be read as JSON ({path}): {e}")

    def get(self, *keys, base=None, where: str = ""):
        """Walk ``keys`` (dictionary keys or list indices) from ``base`` and return the value."""
        cur = self.data if base is None else base
        trail = where
        for k in keys:
            trail = f"{trail}/{k}" if trail else str(k)
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            elif isinstance(cur, list) and isinstance(k, int) and -len(cur) <= k < len(cur):
                cur = cur[k]
            else:
                fail(f"missing field '{trail}' in {self.rel}")
        return cur

    def num(self, *keys, base=None, where: str = "") -> float:
        """Like ``get``, for a finite number."""
        v = self.get(*keys, base=base, where=where)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            trail = "/".join(([where] if where else []) + [str(k) for k in keys])
            fail(f"field '{trail}' in {self.rel} is not a finite number (found {v!r})")
        return v

    def rows(self, *keys, base=None, where: str = "", **match) -> list:
        """A non-empty list of rows, optionally only those whose fields equal ``match``."""
        trail = "/".join(([where] if where else []) + [str(k) for k in keys])
        v = self.get(*keys, base=base, where=where)
        if not isinstance(v, list) or not v:
            fail(f"field '{trail}' in {self.rel} is not a non-empty list")
        hits = [
            r for r in v if isinstance(r, dict) and all(r.get(a) == b for a, b in match.items())
        ]
        if not hits:
            desc = ", ".join(f"{a}={b!r}" for a, b in match.items())
            fail(f"no row with {desc} in '{trail}' of {self.rel}")
        return hits

    def row(self, *keys, **match) -> dict:
        """The single row of the list at ``keys`` whose fields equal ``match``."""
        hits = self.rows(*keys, **match)
        if len(hits) != 1:
            desc = ", ".join(f"{a}={b!r}" for a, b in match.items())
            fail(f"{len(hits)} rows with {desc} in '{'/'.join(keys)}' of {self.rel}; expected one")
        return hits[0]


def quotation(dirs: list[str], filename: str, pattern: str, what: str) -> str:
    """Group 1 of ``pattern`` in the first copy of the first version's ``filename`` that has it."""
    tried = []
    for d in dirs:
        path = os.path.join(d, filename)
        tried.append(path)
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                m = re.search(pattern, f.read())
            if m:
                return m.group(1)
    fail(
        f"the passage of the first version that states {what} was not found (pattern "
        f"{pattern!r}; looked in: {'; '.join(tried)}). Pass --first-version-text DIR with the "
        f"directory that holds the first version's {filename}."
    )
    return ""  # not reached


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def prop(x: float) -> str:
    """A proportion (coverage, score) with three decimals."""
    return f"{x:.3f}"


def percent(x: float, decimals: int = 0) -> str:
    return f"{100.0 * x:.{decimals}f}\\%"


def points(x: float) -> str:
    """A difference of proportions in percentage points, one decimal."""
    return f"{round(100.0 * x, 6):.1f}"


def signed(x: float, decimals: int = 4) -> str:
    """A signed difference in math mode; a value that rounds to zero carries no sign."""
    s = f"{x:+.{decimals}f}"
    if float(s) == 0.0:
        s = f"{0.0:.{decimals}f}"
    return f"${s}$"


def scientific(x: float, digits: int = 0, sign: bool = False) -> str:
    """``$+3\\times 10^{-5}$``, with ``digits`` decimals in the mantissa."""
    if x == 0:
        return "$0$"
    e = math.floor(math.log10(abs(x)))
    mant = round(abs(x) / 10.0**e, digits)
    if mant >= 10.0:  # 9.96 rounds to 10.0
        mant, e = mant / 10.0, e + 1
    lead = "-" if x < 0 else ("+" if sign else "")
    return f"${lead}{mant:.{digits}f}\\times 10^{{{e}}}$"


def integer(k: float) -> str:
    if int(k) != k:
        fail(f"expected an integer, found {k!r}")
    return f"{int(k):,}" if abs(k) >= 10000 else str(int(k))


def count(k: float) -> str:
    """A count in running text: a word below ten, digits otherwise."""
    return WORDS[int(k)] if int(k) == k and 0 <= k < 10 else integer(k)


def ceil_to(x: float, decimals: int) -> float:
    """Round up (for statements of the form 'at most'), ignoring floating-point dust."""
    f = 10.0**decimals
    return math.ceil(x * f - 1e-9) / f


def tex_escape(s: str) -> str:
    return re.sub(r"([&%$#_{}])", r"\\\1", s.replace("\\", "/"))


class Macros:
    def __init__(self) -> None:
        self.items: dict[str, tuple[str, str]] = {}

    def add(self, name: str, value: str, source: str) -> None:
        if not re.fullmatch(r"Cor[A-Za-z]+", name):
            fail(f"macro name '{name}' must consist of letters only and start with 'Cor'")
        if name in self.items:
            fail(f"macro \\{name} is defined twice")
        self.items[name] = (value, source)

    def render(self, header: str) -> str:
        lines = [
            "% auto-generated by experiments/make_corrections.py from stored results;",
            f"% do not edit. {header}; each line ends with the source of its value",
        ]
        lines += [f"\\newcommand{{\\{n}}}{{{v}}}% {src}" for n, (v, src) in self.items.items()]
        return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# the re-analysis (results/selection/selection_cached.json)
# --------------------------------------------------------------------------

SIZE_TAGS = ("Nsmall", "Nmid", "Nlarge")
METHODS = ("wald", "exact_marginal", "union_exact", "split_exact", "split_wald")

# short row labels for the classes cached by the first version; any other class found in
# the JSON is labelled with the JSON's own description
ROW_LABELS = {
    "ioi_all": r"IOI, all circuits",
    "ioi_size8": r"IOI, $\le 8$ heads",
    "tt_a": r"Equality, all alignments",
    "tt_a_local": r"Equality, $\le 16$ dimensions",
    "tt_a_iit": r"Equality, planted alignment",
    "tt_c": r"Arithmetic",
    "tt_b_size2": r"Induction, $\le 2$ heads",
}


def class_descriptions(names: list[str]) -> list[str]:
    """What the cached classes are, for the caption: one entry per family that is present."""
    out = []
    iia = "scored by interchange-intervention accuracy"
    if any(n.startswith("ioi") for n in names):
        out.append(
            "head subsets of GPT-2 small on IOI under mean ablation, scored by task accuracy"
        )
    equality = [n for n in names if n.startswith("tt_a")]
    if equality:
        models = "a small transformer trained on an equality task"
        if "tt_a_iit" in equality and len(equality) > 1:
            models = "small transformers trained on an equality task, one with a planted alignment"
        out.append(f"alignment hypotheses for {models}, {iia}")
    if any(n.startswith("tt_c") for n in names):
        models = "a small transformer trained on an arithmetic task"
        score = "with the same score" if equality else iia
        out.append(f"alignment hypotheses for {models}, {score}")
    if any(n.startswith("tt_b") for n in names):
        out.append(
            "head subsets of a small induction transformer, scored by the fraction of positions "
            "at which the ablated model predicts what the full model predicts"
        )
    return out


class Reanalysis:
    """Strict view of selection_cached.json: class -> sample size -> quantities."""

    def __init__(self, src: Source):
        self.src = src
        self.alpha = src.num("alpha")
        self.R = int(src.num("R"))
        if not 0.0 < self.alpha < 1.0 or self.R < 1:
            fail(f"alpha = {self.alpha!r} or R = {self.R!r} in {src.rel} is out of range")
        self.nominal = 1.0 - self.alpha
        # standard error of a coverage estimate at the nominal level
        self.se = math.sqrt(self.alpha * self.nominal / self.R)
        settings = src.get("settings")
        if not isinstance(settings, dict) or not settings:
            fail(f"field 'settings' in {src.rel} is not a non-empty dictionary")
        self.names = list(settings)
        self.meta: dict[str, dict] = {}
        self.cells: dict[str, dict[int, dict]] = {}
        for name, base in settings.items():
            w = f"settings/{name}"
            self.meta[name] = {
                "label": str(src.get("label", base=base, where=w)),
                "m": int(src.num("m", base=base, where=w)),
                "pool": int(src.num("pool", base=base, where=w)),
                "binary": bool(src.get("binary", base=base, where=w)),
                "theta_best": src.num("theta_best", base=base, where=w),
                "raw": base,
            }
            per_n: dict[int, dict] = {}
            for i, rec in enumerate(src.rows("by_n", base=base, where=w)):
                wi = f"{w}/by_n/{i}"
                n = int(src.num("n", base=rec, where=wi))
                if n in per_n:
                    fail(f"sample size {n} appears twice in '{w}/by_n' of {src.rel}")
                cell = {
                    "n": n,
                    "optimism": src.num("optimism", base=rec, where=wi),
                    "p_select_best": src.num("p_select_best", base=rec, where=wi),
                    "fixed_wald": src.num("fixed_best", "wald", base=rec, where=wi),
                    "fixed_exact": src.num("fixed_best", "exact", base=rec, where=wi),
                    "raw": rec,
                }
                for k in METHODS:
                    cell[f"{k}_cov"] = src.num("methods", k, "coverage", base=rec, where=wi)
                    cell[f"{k}_val"] = src.num("methods", k, "certified", base=rec, where=wi)
                per_n[n] = cell
            self.cells[name] = dict(sorted(per_n.items()))

    def three_sizes(self, name: str) -> dict[str, dict]:
        """The cells of a class keyed Nsmall / Nmid / Nlarge, as the text refers to them."""
        if name not in self.cells:
            found = ", ".join(self.names)
            fail(f"missing field 'settings/{name}' in {self.src.rel} (found: {found})")
        cells = list(self.cells[name].values())
        if len(cells) != len(SIZE_TAGS):
            fail(
                f"the appendix text refers to the smallest, middle and largest sample size of "
                f"class '{name}', but {self.src.rel} holds {len(cells)} sample sizes for it"
            )
        return dict(zip(SIZE_TAGS, cells))

    def extra(self, name: str, n: int, *keys) -> float:
        """A quantity that only the text needs (not the table)."""
        raw = self.cells[name][n]["raw"]
        return self.src.num(*keys, base=raw, where=f"settings/{name}/by_n[n={n}]")

    def all_cells(self) -> list[dict]:
        return [cell for name in self.names for cell in self.cells[name].values()]


# --------------------------------------------------------------------------
# the table
# --------------------------------------------------------------------------


def build_table(ra: Reanalysis) -> str:
    low = ra.nominal - 2.0 * ra.se  # a coverage below this is set in bold

    def cov(x: float) -> str:
        return rf"\textbf{{{prop(x)}}}" if x < low - 1e-12 else prop(x)

    body: list[str] = []
    any_nonbinary = False
    for k, name in enumerate(ra.names):
        meta = ra.meta[name]
        label = ROW_LABELS.get(name, tex_escape(meta["label"]))
        if not meta["binary"]:
            label += r"$^{\dagger}$"
            any_nonbinary = True
        heads = [
            label,
            rf"\quad $m={integer(meta['m'])}$, $\theta^{{\star}}={prop(meta['theta_best'])}$",
        ]
        cells = list(ra.cells[name].values())
        if k:
            body.append(r"\addlinespace")
        for i in range(max(len(cells), len(heads))):
            nums = [""] * 10
            if i < len(cells):
                c = cells[i]
                nums = [
                    integer(c["n"]),
                    signed(c["optimism"]),
                    cov(c["fixed_wald"]),
                    cov(c["fixed_exact"]),
                    cov(c["wald_cov"]),
                    cov(c["exact_marginal_cov"]),
                    cov(c["union_exact_cov"]),
                    prop(c["union_exact_val"]),
                    cov(c["split_exact_cov"]),
                    cov(c["split_wald_cov"]),
                ]
            body.append(" & ".join([heads[i] if i < len(heads) else ""] + nums) + r" \\")

    present = class_descriptions(ra.names)
    last = "; and " if len(present) > 1 else ""
    classes = "; ".join(present[:-1]) + last + "".join(present[-1:])
    caption = " ".join(
        [
            r"\textbf{Re-analysis of the score matrices cached by the first version.}",
            rf"Each cell rests on {integer(ra.R)} samples of $n$ instances drawn with replacement",
            r"from the cached pool, which is treated as the population, so that the true score",
            r"$\theta(c)$ of every hypothesis $c$ is known. All bounds are one-sided lower",
            rf"confidence bounds at level $\alpha={ra.alpha:g}$; coverage is the proportion of",
            r"samples in which the bound is at most the true score of the hypothesis it is",
            r"reported for. \emph{Optimism} is the mean of the sample score minus the true score",
            r"at the sample arg-max. \emph{Normal} is the normal-theory bound (sample mean minus a",
            r"Student-$t$ quantile times the estimated standard error) and \emph{exact} the",
            r"Clopper--Pearson bound, both without a multiplicity correction. Under \emph{fixed",
            r"hypothesis} they are applied, with no search, to the hypothesis with the largest",
            r"true score; under \emph{arg-max, marginal} to the sample arg-max. \emph{Arg-max,",
            r"simultaneous} is the Clopper--Pearson bound at level $\alpha/m$, with its coverage",
            r"and its mean value at the arg-max. \emph{Held-out half}: the arg-max of the first",
            r"half of the sample is bounded on the second half, by the exact bound and by the $t$",
            r"interval. $m$ is the size of the class and $\theta^{\star}$ its largest true score.",
            r"Coverages more than two Monte Carlo standard errors below",
            rf"${ra.nominal:g}$ are in bold; one standard error is {prop(ra.se)} at that level.",
        ]
    )
    if present:
        caption += f" The classes are those cached by the first version: {classes}."
    if any_nonbinary:
        caption += (
            r" $^{\dagger}$Scores in $[0,1]$ that are not binary: the Chernoff--Hoeffding bound"
            r" in relative-entropy form, which is valid in finite samples but not exact, takes"
            r" the place of the Clopper--Pearson bound."
        )
    groups = ("fixed hypothesis", "arg-max, marginal", "arg-max, simultaneous", "held-out half")
    lines = [
        f"% auto-generated by experiments/make_corrections.py from {ra.src.rel} -- do not edit",
        r"\begin{table}[tbp]",  # with its caption the table is too tall for the top of a text page
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\label{tab:corrections}",
        r"\vspace{4pt}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{@{}lrr cc cc cc cc@{}}",
        r"\toprule",
        " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{g}}}" for g in groups) + r" \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(l){10-11}",
        r"class & $n$ & optimism & normal & exact & normal & exact & coverage & value"
        r" & exact & $t$ \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# the macros
# --------------------------------------------------------------------------


def build_macros(ra: Reanalysis, results: str, text_dirs: list[str]) -> Macros:
    mac = Macros()
    add = mac.add
    sel = ra.src.rel
    nominal, R = ra.nominal, ra.R
    two_se = 2.0 * ra.se
    cells = ra.all_cells()

    def first_version(*parts: str, what: str) -> Source:
        return Source(os.path.join(results, *parts), f"{what} of the first version")

    # ---- design of the re-analysis ---------------------------------------
    add("CorNominalPct", percent(nominal), f"{sel}: 1 - alpha")
    add("CorR", integer(R), f"{sel}: R")
    add(
        "CorMcSeMax",
        prop(ceil_to(math.sqrt(0.25 / R), 3)),
        f"{sel}: sqrt(0.25 / R), the largest standard error of a proportion, rounded up",
    )

    # ---- item 1: boundary failure versus selection ------------------------
    ioi = ra.three_sizes("ioi_all")
    ioi_meta = ra.meta["ioi_all"]
    mid = ioi["Nmid"]
    n_mid = mid["n"]
    at = f"{sel}: ioi_all, n={n_mid},"
    theta = ioi_meta["theta_best"]
    pool = ioi_meta["pool"]
    failures = (1.0 - theta) * pool  # prompts of the pool on which the best circuit fails
    require(
        theta < 1.0 and abs(failures - round(failures)) < 1e-6,
        "the best IOI circuit has faithfulness below one, a whole number of failures in the pool",
    )
    cap = 1.0 - theta**n_mid  # no bound that equals one on an all-ones sample can cover more
    add("CorIoiM", integer(ioi_meta["m"]), f"{sel}: settings/ioi_all/m")
    add("CorIoiNmid", integer(n_mid), f"{sel}: settings/ioi_all/by_n, middle sample size")
    add("CorIoiPool", integer(pool), f"{sel}: settings/ioi_all/pool")
    add("CorIoiBestFailures", integer(round(failures)), f"{sel}: ioi_all, (1 - theta_best) pool")
    add("CorIoiWaldCapNmid", prop(ceil_to(cap, 3)), f"{at} 1 - theta_best^n, rounded up")
    add("CorIoiWaldFixedNmid", prop(mid["fixed_wald"]), f"{at} fixed_best/wald")
    add("CorIoiExactArgmaxNmid", prop(mid["exact_marginal_cov"]), f"{at} exact_marginal coverage")
    add("CorIoiWaldArgmaxNmid", prop(mid["wald_cov"]), f"{at} wald coverage")
    gap_both = nominal - mid["wald_cov"]
    gap_interval = mid["exact_marginal_cov"] - mid["wald_cov"]
    gap_selection = nominal - mid["exact_marginal_cov"]
    require(
        gap_selection > 0 and gap_interval > 0.5 * gap_both,
        "on IOI the exact bound at the arg-max still falls short of nominal, and more than half "
        "of the shortfall of the normal-theory bound disappears when the bound is made exact",
    )
    require(
        mid["fixed_wald"] < nominal - two_se and mid["fixed_wald"] <= cap + 3.0 * ra.se,
        "with no search the normal-theory bound under-covers for the best IOI circuit, and the "
        "estimate is consistent with the cap 1 - theta^n",
    )
    require(
        mid["wald_cov"] < mid["fixed_wald"],
        "the search lowers the coverage of the normal-theory bound further ('amplifies')",
    )
    add("CorIoiGapBothNmid", points(gap_both), f"{at} 100 (1 - alpha - wald coverage)")
    add(
        "CorIoiGapIntervalNmid",
        points(gap_interval),
        f"{at} 100 (exact_marginal coverage - wald coverage)",
    )
    add(
        "CorIoiGapSelectionNmid",
        points(gap_selection),
        f"{at} 100 (1 - alpha - exact_marginal coverage)",
    )

    # equality class: no selection at all, yet the normal-theory bound under-covers
    tta = ra.three_sizes("tt_a")
    tta_cov = [c["wald_cov"] for c in tta.values()]
    require(
        all(c["p_select_best"] == 1.0 for c in tta.values()),
        "in the equality class the arg-max is the population-best alignment in every replicate",
    )
    require(
        tta_cov == sorted(tta_cov) and max(tta_cov) < nominal - two_se,
        "in the equality class the coverage of the normal-theory bound rises with the sample "
        "size and stays below nominal",
    )
    for tag in ("Nsmall", "Nlarge"):
        c = tta[tag]
        src = f"{sel}: tt_a, n={c['n']}, wald coverage"
        add(f"CorTtaWaldArgmax{tag}", prop(c["wald_cov"]), src)

    # arithmetic class: selection alone lowers the coverage of the exact bound
    ttc = ra.three_sizes("tt_c")
    ttc_cov = [c["exact_marginal_cov"] for c in ttc.values()]
    require(
        ttc_cov == sorted(ttc_cov) and max(ttc_cov) < nominal - two_se,
        "in the arithmetic class the coverage of the exact bound at the arg-max rises with the "
        "sample size and stays below nominal",
    )
    require(
        all(c["fixed_exact"] >= nominal - two_se for c in ttc.values()),
        "in the arithmetic class the exact bound holds its level for a fixed alignment, so that "
        "its shortfall at the arg-max is due to selection alone",
    )
    near = ra.src.num("n_within_0.02", base=ra.meta["tt_c"]["raw"], where="settings/tt_c")
    require(near > 1, "the leading alignments of the arithmetic class are nearly tied")
    for tag in ("Nsmall", "Nlarge"):
        c = ttc[tag]
        src = f"{sel}: tt_c, n={c['n']}, exact_marginal coverage"
        add(f"CorTtcExactArgmax{tag}", prop(c["exact_marginal_cov"]), src)

    # ---- the first version's stored IOI results ---------------------------
    v1 = first_version("ioi", "ioi_analysis.json", what="stored IOI analysis")

    def v1_cov(method: str) -> float:
        row = v1.row("iid", "rows", method=method, n=n_mid, selection="argmax")
        return v1.num("coverage", base=row, where=f"iid/rows[{method}, n={n_mid}]")

    v1_at = f"{v1.rel}: iid/rows, arg-max, n={n_mid},"
    v1_R = int(v1.num("R"))
    naive = v1_cov("naive")
    wald = mid["wald_cov"]
    se_diff = math.sqrt(naive * (1.0 - naive) / v1_R + wald * (1.0 - wald) / R)
    require(
        abs(naive - wald) < 3.0 * se_diff,
        "the first version's stored coverage of the usual bound at the IOI arg-max and the "
        "re-analysis estimate of the same quantity agree to within Monte Carlo error",
    )
    add("CorFirstIoiNaivePct", percent(naive), f"{v1_at} naive coverage")
    add("CorFirstIoiR", integer(v1_R), f"{v1.rel}: R")

    # ---- item 2: selective intervals --------------------------------------
    syn = first_version("synthetic", "synthetic.json", what="stored simulations")
    cond = syn.rows("C", "rows", method="conditional")
    widths = [syn.num("mean_width", base=r, where="C/rows[conditional]") for r in cond]
    shapes = [syn.get("shape", base=r, where="C/rows[conditional]") for r in cond]
    require(
        max(widths) - min(widths) < 1e-6 and abs(widths[0] - round(widths[0])) < 1e-6,
        "the conditional bound has the same whole-number mean width in every stored simulation",
    )
    require("winner" in shapes, "the stored simulations include configurations with a clear winner")
    hybrid, conditional = v1_cov("hybrid"), v1_cov("conditional")
    require(
        prop(hybrid) == prop(conditional) and hybrid < nominal - two_se,
        "on IOI the conditional and the hybrid bound have the same stored coverage, below nominal",
    )
    c_at = f"{syn.rel}: C/rows, conditional,"
    add("CorCondOffset", integer(round(widths[0])), f"{c_at} mean_width (the same in all rows)")
    add("CorCondConfigs", count(len(cond)), f"{c_at} number of rows")
    add("CorCondWinnerConfigs", count(shapes.count("winner")), f"{c_at} rows with shape=winner")
    add("CorFirstIoiHybridCov", prop(hybrid), f"{v1_at} hybrid coverage (conditional: the same)")

    # ---- item 3: sample splitting -----------------------------------------
    tiny = first_version("tiny", "tiny_analysis.json", what="stored small-transformer analysis")
    split = [
        v1.num("coverage", base=r, where="iid/rows[split]")
        for r in v1.rows("iid", "rows", method="split", selection="argmax")
    ] + [
        tiny.num("coverage", base=r, where="tt_a/rows[split]")
        for r in tiny.rows("tt_a", "rows", method="split")
    ]
    require(
        max(split) < nominal - two_se and max(c["split_wald_cov"] for c in ioi.values()) < nominal,
        "every stored coverage of the t-based split bound on the IOI and equality classes is "
        "below nominal, and so is its coverage on IOI in the re-analysis",
    )
    s_at = f"{v1.rel} (iid/rows, split, arg-max) and {tiny.rel} (tt_a/rows, split):"
    add("CorFirstSplitCovMin", prop(min(split)), f"{s_at} smallest coverage")
    add("CorFirstSplitCovMax", prop(max(split)), f"{s_at} largest coverage")
    exact_min = min(c["split_exact_cov"] for c in cells)
    require(
        nominal - two_se <= exact_min < nominal,
        "the smallest coverage of the exact held-out bound is below nominal by less than two "
        "Monte Carlo standard errors",
    )
    add("CorSplitExactMin", prop(exact_min), f"{sel}: smallest split_exact coverage, all cells")
    add(
        "CorSplitExactMinSe",
        f"{ceil_to((nominal - exact_min) / ra.se, 1):.1f}",
        f"{sel}: (1 - alpha - that coverage) / sqrt(alpha (1 - alpha) / R), rounded up",
    )

    # ---- item 4: wild cluster bootstrap -----------------------------------
    e_R = int(syn.num("E", "R"))
    e_nominal = 1.0 - syn.num("E", "alpha")
    e_cov = {}
    for r in syn.rows("E", "rows"):
        g = int(syn.num("G", base=r, where="E/rows"))
        e_cov[g] = syn.num("coverage_cluster", base=r, where="E/rows")
    g_text = int(
        quotation(
            text_dirs,
            "limitations.tex",
            r"none for \$G\\ge\s*(\d+)\$",
            "from how many templates the cluster band shows no shortfall",
        )
    )
    if g_text not in e_cov:
        fail(f"no row with G={g_text} in 'E/rows' of {syn.rel}")
    upto = [c for g, c in e_cov.items() if g <= g_text]  # up to the number named in the text
    e_se = math.sqrt(e_nominal * (1.0 - e_nominal) / (e_R * len(upto)))  # of their mean
    require(
        len(upto) > 1 and max(upto) < e_nominal and sum(upto) / len(upto) < e_nominal - 2.0 * e_se,
        "every stored coverage of the wild cluster band, up to the number of templates from "
        "which the first version reported no shortfall, is below nominal, and their mean is more "
        "than two standard errors below it",
    )
    e_at = f"{syn.rel}: E/rows, coverage_cluster"
    add("CorFirstClusterR", integer(e_R), f"{syn.rel}: E/R")
    add("CorFirstClusterGMin", integer(min(e_cov)), f"{syn.rel}: E/rows, smallest G")
    add("CorFirstClusterGNoShortfall", integer(g_text), "first version, limitations.tex (quoted)")
    add("CorFirstClusterCovMin", prop(min(upto)), f"{e_at}, smallest for G <= {g_text}")
    add("CorFirstClusterCovMax", prop(max(upto)), f"{e_at}, largest for G <= {g_text}")
    add("CorFirstClusterCovAtG", prop(e_cov[g_text]), f"{e_at} at G={g_text}")
    ra.three_sizes("ioi_size8")  # stops with a clear message if the class is missing
    add("CorIoiSmallM", integer(ra.meta["ioi_size8"]["m"]), f"{sel}: settings/ioi_size8/m")

    # ---- item 5: the IOI score --------------------------------------------
    full_acc = v1.num("descriptives", "full_model_accuracy")
    best_acc = v1.num("descriptives", "best_accuracy")
    best_label = str(v1.get("descriptives", "best_accuracy_label"))
    subset = re.fullmatch(r"rnd(\d+):s(\d+)", best_label)
    if not subset:
        fail(
            f"field 'descriptives/best_accuracy_label' in {v1.rel} is {best_label!r}; the "
            "appendix describes the best circuit as a random subset (label 'rnd<heads>:s<size>')"
        )
    require(
        abs(best_acc - theta) < 1e-9 and best_acc > full_acc,
        "the best circuit of the re-analysed IOI class is the one the first version stored as "
        "best, and it scores above the full model",
    )
    d_at = f"{v1.rel}: descriptives/"
    add("CorIoiFullAccPct", percent(full_acc, 1), f"{d_at}full_model_accuracy")
    add("CorIoiFullErrPct", percent(1.0 - full_acc, 1), f"{d_at}full_model_accuracy, complement")
    add("CorIoiBestAccPct", percent(best_acc, 1), f"{d_at}best_accuracy")
    add("CorIoiBestSize", integer(int(subset.group(2))), f"{d_at}best_accuracy_label, subset size")
    add("CorIoiHeads", integer(int(subset.group(1))), f"{d_at}best_accuracy_label, all heads")

    # ---- item 6: adaptive search ------------------------------------------
    ad = first_version("adaptive", "adaptive.json", what="stored Thresholdout study")
    ad_R = int(ad.num("R"))
    ad_rows = ad.rows("rows")
    spent = {ad.num("th_spent", base=r, where="rows") for r in ad_rows}
    asked = {ad.num("th_queries", base=r, where="rows") for r in ad_rows}
    budget = min(spent)
    mean_spent = ad.num("thresholdout_budget_spent")
    require(
        len(ad_rows) == ad_R and spent == {budget} and mean_spent == budget,
        "Thresholdout spent the same budget in every stored replicate (it was exhausted in each)",
    )
    require(min(asked) > budget, "every stored replicate issued more queries than the budget")
    bias = ad.num("bias", "M1_same_data")
    require(abs(bias) < 1e-3, "the same-data report of the adaptive study is essentially unbiased")
    add("CorAdaptBudget", integer(budget), f"{ad.rel}: rows/th_spent (the same in all replicates)")
    add("CorAdaptR", integer(ad_R), f"{ad.rel}: R")
    add("CorAdaptBiasSame", scientific(bias, sign=True), f"{ad.rel}: bias/M1_same_data")
    gr = first_version("ioi", "greedy_analysis.json", what="stored greedy-pruner analysis")
    add("CorGreedyQ", f"{gr.num('q_reachable'):.2f}", f"{gr.rel}: q_reachable")
    add("CorGreedyNSearch", integer(gr.num("n_search")), f"{gr.rel}: n_search")

    # ---- item 7: replication counts and number of models ------------------
    stated_R = int(
        quotation(
            text_dirs, "body.tex", r"with \$R=(\d+)\$ replications", "the number of replications"
        )
    )
    implied = set()  # summarize() stores coverage_se = sqrt(p (1 - p) / R)
    for block in tiny.data.values():
        for key in ("rows", "size_rows"):
            for r in block.get(key, []) if isinstance(block, dict) else []:
                p, se = r.get("coverage"), r.get("coverage_se")
                if isinstance(p, float) and isinstance(se, float) and 0.0 < p < 1.0 and se > 0.0:
                    implied.add(round(p * (1.0 - p) / se**2, 3))
    if len(implied) != 1 or min(implied) != int(min(implied)):
        fail(
            f"the replication count of {tiny.rel} cannot be inferred from coverage and "
            f"coverage_se (values implied: {sorted(implied)[:5]})"
        )
    tiny_R = int(min(implied))
    require(
        stated_R not in (v1_R, tiny_R, ad_R),
        "the replication count stated in the first version differs from the stored counts of "
        "its IOI, small-transformer and adaptive runs",
    )
    models = first_version("models", "summary.json", what="summary of the checkpoints")
    if not isinstance(models.data, dict) or not models.data:
        fail(f"{models.rel} does not list any checkpoint")
    n_abstract = quotation(
        text_dirs,
        "abstract.tex",
        r"on (\w+) small\s+transformers",
        "the number of small transformers (abstract)",
    ).lower()
    n_intro = quotation(
        text_dirs,
        "body.tex",
        r"(\w+) tiny transformers trained",
        "the number of small transformers (introduction)",
    ).lower()
    if n_abstract not in WORDS or n_intro not in WORDS:
        fail(f"expected number words in the first version's text: {n_abstract!r}, {n_intro!r}")
    require(
        len({WORDS.index(n_abstract), WORDS.index(n_intro), len(models.data)}) == 3,
        "the abstract and the introduction of the first version give different numbers of small "
        "transformers, and neither equals the number of checkpoints",
    )
    add("CorFirstStatedR", integer(stated_R), "first version, body.tex (quoted)")
    add("CorFirstTinyR", integer(tiny_R), f"{tiny.rel}: implied by coverage and coverage_se")
    add("CorFirstModelsAbstract", n_abstract, "first version, abstract.tex (quoted)")
    add("CorFirstModelsIntro", n_intro, "first version, body.tex (quoted)")
    add("CorFirstModelsTrained", count(len(models.data)), f"{models.rel}: number of checkpoints")

    # ---- what survives ----------------------------------------------------
    require(0.0 < mid["optimism"] < 0.005, "the measured selection optimism on IOI is small")
    add("CorIoiOptimismNmid", signed(mid["optimism"]), f"{at} optimism")
    # For binary scores the discordance d of a circuit with the best one equals
    # Var(score difference) + gap^2, so for the circuits within local_t of the best
    # d <= local_v + local_t^2.
    require(ioi_meta["binary"], "the IOI scores are binary (the bound on the discordance needs it)")
    local_t = ra.extra("ioi_all", n_mid, "bounds", "local_t")
    local_v = ra.extra("ioi_all", n_mid, "bounds", "local_v")
    local_size = ra.extra("ioi_all", n_mid, "bounds", "local_size")
    add("CorIoiLocalSize", count(local_size), f"{at} bounds/local_size")
    add("CorIoiLocalTol", prop(local_t), f"{at} bounds/local_t")
    add(
        "CorIoiDiscordMaxPct",
        percent(ceil_to(local_v + local_t**2, 3), 1),
        f"{at} bounds/local_v + bounds/local_t^2, rounded up",
    )
    union_min = min(c["union_exact_cov"] for c in cells)
    eb = ra.extra("ioi_all", n_mid, "methods", "union_eb", "certified")
    require(
        union_min >= nominal and mid["union_exact_val"] > eb,
        "the exact simultaneous bound covers at least nominal in every cell, and on IOI it "
        "certifies more than the empirical-Bernstein union bound",
    )
    add("CorUnionExactMin", prop(union_min), f"{sel}: smallest union_exact coverage, all cells")
    add("CorIoiUnionCertNmid", prop(mid["union_exact_val"]), f"{at} union_exact certified")
    add("CorIoiEbCertNmid", prop(eb), f"{at} union_eb certified")

    # ---- what replaces the retired methods --------------------------------
    boot_min = min(
        ra.extra(name, n, "methods", "boot_band", "coverage")
        for name in ra.names
        for n in ra.cells[name]
    )
    require(boot_min >= nominal - two_se, "the bootstrap band keeps its level in every cell")
    add("CorBootCovMin", prop(boot_min), f"{sel}: smallest boot_band coverage, all cells")
    m_eff = v1.num("m_eff", base=v1.row("iid", "diag", n=n_mid), where=f"iid/diag[n={n_mid}]")
    require(
        m_eff > 100.0 * ioi_meta["m"],
        "the stored effective number of hypotheses on IOI exceeds the size of the class many "
        "times over",
    )
    add("CorFirstIoiMeff", scientific(m_eff, digits=1), f"{v1.rel}: iid/diag, n={n_mid}, m_eff")
    return mac


# --------------------------------------------------------------------------
# consistency of the appendix text with the macros
# --------------------------------------------------------------------------


def check_section(path: str, mac: Macros) -> list[str]:
    """Macros used but not defined stop the run; everything else is reported."""
    if not os.path.isfile(path):
        return [f"note: {shown(path)} does not exist yet; the text was not checked"]
    with open(path, encoding="utf-8") as f:
        text = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in f.read().splitlines())
    used = set(re.findall(r"\\(Cor[A-Za-z]+)", text))
    undefined = sorted(used - set(mac.items))
    if undefined:
        names = ", ".join("\\" + u for u in undefined)
        fail(f"{shown(path)} uses macros that this script does not define: {names}")
    notes = []
    unused = sorted(set(mac.items) - used)
    if unused:
        names = ", ".join("\\" + u for u in unused)
        notes.append(f"note: defined but not used in the text: {names}")
    rest = re.sub(r"\\(?:label|ref|input)\{[^}]*\}|\\Cor[A-Za-z]+", "", text)
    rest = rest.replace("GPT-2", "")
    bare = [
        f"line {i}: {s.strip()[:70]}"
        for i, s in enumerate(rest.splitlines(), 1)
        if re.search(r"\d", s)
    ]
    if bare:
        notes.append("note: digits typed directly into the text:\n  " + "\n  ".join(bare))
    else:
        notes.append(
            f"text check: {len(used)} macros used, all defined; no digit typed into the text"
        )
    return notes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", default=os.path.join(ROOT, "results"), help="stored results")
    ap.add_argument(
        "--out", default=os.path.join(ROOT, "paper", "generated"), help="output directory"
    )
    ap.add_argument(
        "--section",
        default=os.path.join(ROOT, *SECTION.split("/")),
        help="the appendix text; it is checked against the macros if it exists",
    )
    ap.add_argument(
        "--first-version-text",
        default=None,
        metavar="DIR",
        help="LaTeX source of the first version (default: submission/upload/source, then paper)",
    )
    args = ap.parse_args()
    if args.first_version_text:
        text_dirs = [args.first_version_text]
    else:
        copies = ("submission/upload/source", "paper")
        text_dirs = [os.path.join(ROOT, *d.split("/")) for d in copies]
    try:
        path = os.path.join(args.results, "selection", "selection_cached.json")
        ra = Reanalysis(Source(path, "the re-analysis of the cached score matrices"))
        mac = build_macros(ra, args.results, text_dirs)
        header = f"re-analysis: {ra.src.rel} (alpha = {ra.alpha:g}, R = {ra.R})"
        outputs = {"corrections.tex": mac.render(header), "tab_corrections.tex": build_table(ra)}
        notes = check_section(args.section, mac)
        if not os.path.isdir(args.out):
            fail(f"output directory does not exist: {args.out}")
    except CorrectionsError as e:
        print(f"make_corrections.py: error: {e}", file=sys.stderr)
        return 1
    for name, content in outputs.items():
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(content)
        print("wrote", shown(os.path.join(args.out, name)))
    width = max(len(n) for n in mac.items)
    for name, (value, _) in mac.items.items():
        print(f"  \\{name:<{width}}  {value}")
    print(f"table: {len(ra.names)} classes, {len(ra.all_cells())} rows")
    print("\n".join(notes))
    print(f"{len(mac.items)} macros")
    return 0


if __name__ == "__main__":
    sys.exit(main())

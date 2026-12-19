#!/usr/bin/env python3
"""Build the submission to Springer's *Machine Learning* from the paper sources.

The paper in ``paper/`` (``main_v2.tex``) is the single source of truth.  This
script turns it into

* ``submission_mlj/manuscript.tex``: one flat file in the Springer Nature
  template (``sn-jnl``): main text, declarations and references.  Springer's
  submission compiler does not accept ``\\input``, so everything is inlined.
* ``submission_mlj/ESM_1.pdf`` (Online Resource 1): Appendices A--G.
* ``submission_mlj/ESM_2.pdf`` (Online Resource 2): the technical supplement.
* ``submission_mlj/source_package.zip``: the flat source to upload.

The appendices are typeset once, together with the main text, in a "combined"
document with the preprint layout.  That document fixes every number (sections,
results, equations, figures, tables), so the manuscript can cite appendix
results by number without containing them, and the two online resources agree
with the manuscript by construction.  Results, equations, figures and tables in
the appendices are numbered within their appendix (Proposition A.3, Table C.1),
so a reader of the manuscript can see where a cited result lives.

Run from anywhere:

    python scripts/build_mlj_submission.py

Requires a TeX Live with pdflatex, bibtex and latexmk, and the ``pypdf`` module.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import ArrayObject, NameObject

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "submission_mlj"
BUILD = OUT / "build"
TEMPLATE = OUT / "template"  # sn-jnl.cls and the .bst files

# Reference style of the Springer Nature template used for this journal.
CLASS_OPTIONS = "pdflatex,sn-apa"
BST = "sn-apacite.bst"

TITLE = "Which Circuits Can the Data Tell Apart?"
SUBTITLE = ("Confidence Sets, Component Verdicts and the Limits of "
            "Certification in Circuit Discovery")
FULL_TITLE = f"{TITLE} {SUBTITLE}"
AUTHOR_GIVEN, AUTHOR_FAMILY = "Ihor", "Kendiukhov"
EMAIL = "ihor.kendiukhov@student.uni-tuebingen.de"
ORGDIV = "Institute of Medical Genetics and Applied Genomics"
ORGNAME = "University of T\\\"ubingen"
CITY, COUNTRY = "T\\\"ubingen", "Germany"
KEYWORDS = ["Mechanistic interpretability", "Circuit discovery",
            "Generalization bounds", "Confidence sets",
            "Best-arm identification", "Transformer language models"]
REPO_URL = "https://github.com/Kendiukhov/post-selection-faithfulness"
ZENODO_V1 = "10.5281/zenodo.21891261"

MAIN_SECTIONS = ["intro", "setup", "theory", "components", "templates",
                 "sizing", "experiments", "related", "discussion"]
# Theorem-like counters defined in paper/macros.tex.
THM_COUNTERS = ["proposition", "theorem", "corollary", "lemma",
                "definition", "remark"]
# Tables too wide for the template's text width (they would shrink to 57--70%):
# set in landscape in the manuscript.
ROTATE = ["tab:groundtruth", "tab:selection", "tab:rivals", "tab:templates"]
FIGURES = {  # preprint file name -> upload name, in order of appearance
    "fig_same_data": "Fig1",
    "fig_rivals": "Fig2",
    "fig_trials": "Fig3",
    "fig_size": "Fig4",
}


# --------------------------------------------------------------------------
# Flattening
# --------------------------------------------------------------------------
def comment_start(line: str) -> int | None:
    """Index of the first unescaped % in ``line``, or None."""
    i = 0
    while True:
        j = line.find("%", i)
        if j < 0:
            return None
        k, backslashes = j - 1, 0
        while k >= 0 and line[k] == "\\":
            backslashes += 1
            k -= 1
        if backslashes % 2 == 0:
            return j
        i = j + 1


def _resolve(name: str) -> Path:
    name = name.replace("\\gendir ", "generated/").replace("\\gendir", "generated/")
    name = name.strip()
    if not name.endswith(".tex"):
        name += ".tex"
    return PAPER / name


def _group(text: str, i: int) -> int:
    """Index just after the brace group that opens at text[i] == '{'."""
    assert text[i] == "{"
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{" and text[j - 1] != "\\":
            depth += 1
        elif text[j] == "}" and text[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError("unbalanced braces")


def resolve_iffileexists(text: str) -> str:
    """Replace \\IfFileExists{f}{yes}{no} by the branch that applies."""
    key = "\\IfFileExists{"
    while (i := text.find(key)) >= 0:
        a = i + len(key) - 1
        b = _group(text, a)
        c = _group(text, b)
        d = _group(text, c)
        exists = _resolve(text[a + 1:b - 1]).exists()
        branch = text[b + 1:c - 1] if exists else text[c + 1:d - 1]
        text = text[:i] + branch + text[d:]
    return text


def flatten(name: str) -> str:
    """Inline every \\input (and \\IfFileExists{f}{\\input{f}}{...}) recursively."""
    out: list[str] = []
    for line in resolve_iffileexists(_resolve(name).read_text()).split("\n"):
        c = comment_start(line)
        code = line if c is None else line[:c]
        if "\\input{" in code:
            parts = re.split(r"\\input\{([^}]*)\}", code)
            for i, part in enumerate(parts):
                out.append(flatten(part) if i % 2 else part)
            if c is not None:
                out.append(line[c:])
            continue
        out.append(line)
    return "\n".join(out)


def drop_comments(text: str) -> str:
    """Remove comments (keeps a trailing % so line joins are unchanged)."""
    lines = []
    for line in text.split("\n"):
        c = comment_start(line)
        if c is None:
            lines.append(line)
        elif c == 0 or not line[:c].strip():
            continue  # whole-line comment
        else:
            lines.append(line[: c + 1])
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def replace_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"expected exactly one occurrence of {what!r}, found {n}")
    return text.replace(old, new)


# --------------------------------------------------------------------------
# Text shared by the manuscript and the combined document
# --------------------------------------------------------------------------
def shared_body() -> str:
    body = "\n\n".join(flatten("sections/" + s) for s in MAIN_SECTIONS)
    body = drop_comments(body)
    body = replace_once(
        body,
        "result was largely an interaction of the search with a normal-theory interval\n"
        "that fails near one, rather than a cost of the search alone.",
        "result was largely an interaction of the search with a normal-theory interval\n"
        "that fails near one, rather than a cost of the search alone.\n"
        "Appendices~A--G are provided as Online Resource~1, and the full statements\n"
        "and proofs, with extensions, as Online Resource~2 (the technical supplement).",
        "end of the introduction")
    # The journal asks for substantive use of language models to be documented
    # in the methods, in addition to the declaration.
    body = replace_once(
        body,
        "\\subsection{Where the truth is known}",
        "\\paragraph{Use of language models.}\n"
        "This work was carried out with substantial help from large language models\n"
        "(Anthropic's Claude, used through the Claude Code agent environment), as\n"
        "detailed in the AI declaration. The models wrote and ran the software and\n"
        "the analyses, proposed and critiqued design options, derived and checked\n"
        "proofs, searched the literature and drafted text; they also acted as the\n"
        "separate reviewers that this article mentions (the design panel, the review\n"
        "of the draft and the checks of Appendices~D, E and~G). Every figure, every\n"
        "table of results and nearly every experimental number is regenerated from the\n"
        "stored results by the scripts named in the statement on code availability; the\n"
        "engines that produced those results were checked as described in Appendix~E.\n\n"
        "\\subsection{Where the truth is known}",
        "start of Section 7.2")
    # Pointers into the technical supplement cite its items by number; the
    # macros are defined from the supplement's .aux (see supplement_macros).
    body = replace_once(body, "(see the technical supplement)",
                        "(Online Resource~2, Section~\\SuppIdentValues)", "supplement pointer 1")
    body = replace_once(body, "(technical supplement)",
                        "(Online Resource~2, Remark~\\SuppAsymMonotone)", "supplement pointer 2")
    return add_figure_disclosure(body)


FIGURE_NOTE = (" Drawn from the stored results by code written by a language model"
               " (see the AI declaration of the article).")


def add_figure_disclosure(text: str) -> str:
    """Append the AI-assistance note that the publisher asks for to every figure caption."""
    out, pos = [], 0
    while (i := text.find("\\begin{figure}", pos)) >= 0:
        j = text.index("\\end{figure}", i)
        k = text.index("\\caption{", i)
        if k > j:
            raise SystemExit("figure without caption")
        a = k + len("\\caption")
        b = _group(text, a)
        caption = text[a + 1:b - 1].rstrip()
        out.append(text[pos:a] + "{" + caption + FIGURE_NOTE + "}")
        pos = b
    out.append(text[pos:])
    return "".join(out)


# Supplement items that the main text cites by number.
SUPP_CITED = {"SuppIdentValues": "sec:ident-values", "SuppAsymMonotone": "rem:asymmetry-monotone"}


def supplement_macros(supp: dict | None) -> str:
    """\\newcommand definitions for the supplement numbers cited in the main text."""
    lines = []
    for macro, label in SUPP_CITED.items():
        value = supp[label][0] if supp else "S?"
        lines.append(f"\\newcommand{{\\{macro}}}{{{value}}}")
    return "\n".join(lines)


def preamble_macros() -> str:
    parts = [flatten("macros"), flatten("generated/numbers_v2"),
             flatten("generated/corrections")]
    return drop_comments("\n".join(parts))


# --------------------------------------------------------------------------
# Combined document (preprint layout): fixes all numbers, yields Online Resource 1
# --------------------------------------------------------------------------
COMBINED_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{array}
\usepackage{longtable}
\usepackage{calc}
\usepackage{enumitem}
\usepackage[authoryear,round]{natbib}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{microtype}
\usepackage[section]{placeins}
\emergencystretch=3em
\captionsetup{font=small,labelfont=bf}
\graphicspath{{figures/}}
"""


def esm1_front() -> str:
    counters = "".join(f"\\numberwithin{{{c}}}{{section}}\n" for c in THM_COUNTERS)
    return rf"""
\clearpage
\pagenumbering{{arabic}}
\renewcommand{{\thepage}}{{OR1-\arabic{{page}}}}
\begin{{center}}
{{\Large\bfseries Online Resource 1}}\par\medskip
{{\large Appendices~A--G to the article}}\par\medskip
{{\large\itshape {TITLE}\\ {SUBTITLE}}}\par\medskip
{AUTHOR_GIVEN} {AUTHOR_FAMILY}\par
{{\small {ORGDIV}, {ORGNAME}, {CITY}, {COUNTRY}; \texttt{{{EMAIL}}}}}\par\medskip
{{\small Submitted to \emph{{Machine Learning}}}}
\end{{center}}
\medskip
\noindent This document contains Appendices~A--G of the article. Results,
equations, figures and tables numbered with an appendix letter (for example
Proposition~A.3 or Table~C.1) are in this document; Sections~1--9 and
unlettered numbers refer to the main article. The technical supplement, with
the full statements, proofs, extensions and numerical illustrations of which
Appendix~A is a condensed version, is Online Resource~2; it opens with a table
that gives, for each result of Appendix~A, its number there. Labels such as
(A1)--(A3), (S1)--(S3) and (U) name assumptions and displays, not numbered
items. The references for this document follow Appendix~G.
\bigskip
\appendix
{counters}\numberwithin{{equation}}{{section}}
\numberwithin{{figure}}{{section}}
\numberwithin{{table}}{{section}}
"""


def build_combined(body: str, macros: str) -> str:
    app = drop_comments(flatten("sections/appendix"))
    app = replace_once(
        app,
        "A\ntechnical supplement in the repository contains extensions, sharper constants\n"
        "and further numerical illustrations that are not needed for the main text.",
        "The\ntechnical supplement (Online Resource~2) contains extensions, sharper constants\n"
        "and further numerical illustrations; the main text uses it only for two\n"
        "numerical constants, and this appendix defers to it a few proof details\n"
        "(chiefly in Remarks~A.3, A.4, A.8 and~A.12).",
        "supplement sentence in the preliminaries")
    app = add_figure_disclosure(app)
    abstract = drop_comments(flatten("sections/abstract"))
    return "\n".join([
        COMBINED_PREAMBLE,
        macros,
        supplement_macros(None),
        rf"\title{{\bf {TITLE}\\[3pt]\Large {SUBTITLE}}}",
        rf"\author{{{AUTHOR_GIVEN} {AUTHOR_FAMILY}}}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
        r"\begin{abstract}", abstract, r"\end{abstract}",
        body,
        esm1_front(),
        app,
        r"\bibliographystyle{plainnat}",
        r"\bibliography{references_esm}",
        r"\end{document}",
    ])


# --------------------------------------------------------------------------
# Manuscript (sn-jnl, flat)
# --------------------------------------------------------------------------
def aux_labels(aux: Path) -> dict[str, tuple[str, str]]:
    """label -> (number, page) from a hyperref .aux file."""
    labels = {}
    pat = re.compile(r"\\newlabel\{([^}]*)\}\{\{(.*?)\}\{([^{}]*)\}\{")
    for line in aux.read_text(errors="replace").split("\n"):
        m = pat.match(line)
        if m and not m.group(1).endswith("@cref"):
            labels[m.group(1)] = (m.group(2), m.group(3))
    return labels


def static_labels(app_labels: set[str], combined: dict) -> str:
    """Define appendix labels so that \\ref prints their number, without a link."""
    lines = [r"\makeatletter"]
    for lab in sorted(app_labels):
        num = combined[lab][0]
        lines.append(rf"\@namedef{{r@{lab}}}{{{{{num}}}{{}}{{}}{{}}{{}}}}")
    lines.append(r"\makeatother")
    return "\n".join(lines)


def rotate_table(body: str, label: str) -> str:
    """Typeset the table with ``label`` in landscape, shrunk only if needed."""
    at = body.index(f"\\label{{{label}}}")
    start = body.rindex("\\begin{table}", 0, at)
    end = body.index("\\end{table}", at) + len("\\end{table}")
    table = body[start:end]
    head = re.match(r"\\begin\{table\}(\[[^\]]*\])?", table)
    table = "\\begin{sidewaystable}" + table[head.end():-len("\\end{table}")] + "\\end{sidewaystable}"
    key = "\\resizebox{\\linewidth}{!}{"
    if key in table:
        i = table.index(key)
        a = i + len(key) - 1
        b = _group(table, a)
        table = (table[:i] + "\\begin{adjustbox}{max width=\\linewidth}"
                 + table[a + 1:b - 1] + "\\end{adjustbox}" + table[b:])
    return body[:start] + table + body[end:]


def to_template(body: str) -> str:
    """Adapt preprint constructs to the sn-jnl class."""
    # sn-jnl's \paragraph is a displayed fourth-level heading; the journal
    # allows three levels, so run-in headings use the template's \bmhead.
    # The starred form keeps the paper's own punctuation (the unstarred one
    # appends a period).
    body = re.sub(r"\\paragraph\{", r"\\bmhead*{", body)
    # Tables that were shrunk to the text width are set in landscape.
    for label in ROTATE:
        body = rotate_table(body, label)
    # sn-jnl's list environments take a label sample, not enumitem keys.
    body = re.sub(r"\\begin\{(enumerate|itemize)\}\[[^\]]*=[^\]]*\]", r"\\begin{\1}", body)
    for old, new in FIGURES.items():
        body = body.replace("{" + old + "}", "{" + new + "}")
    return body


def build_manuscript(body: str, macros: str, statics: str, abstract: str, supp: str) -> str:
    kw = ", ".join(KEYWORDS)
    preamble = rf"""%% Submission to Machine Learning (Springer Nature).
%% Generated by scripts/build_mlj_submission.py from paper/main_v2.tex; edit the
%% paper sources, not this file.  One flat file: Springer's submission compiler
%% does not accept \input.  Appendices A--G are Online Resource 1 and the
%% technical supplement is Online Resource 2; references to their contents are
%% resolved to fixed numbers below.
\documentclass[{CLASS_OPTIONS}]{{sn-jnl}}

\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{multirow}}
\usepackage{{array}}
\usepackage{{calc}}
\usepackage{{xcolor}}
\usepackage{{microtype}}
\usepackage{{xurl}}
\usepackage{{adjustbox}}
\usepackage[section]{{placeins}}
\usepackage{{etoolbox}}
\emergencystretch=3em
\raggedbottom
\makeatletter
\AtBeginEnvironment{{thebibliography}}{{\@rightskip=0pt plus 1fil\relax}}
\AtEndEnvironment{{APACrefDOI}}{{\unskip}}
\makeatother
\hypersetup{{
  pdftitle={{{TITLE} {SUBTITLE}}},
  pdfauthor={{{AUTHOR_GIVEN} {AUTHOR_FAMILY}}},
  pdfkeywords={{{kw}}}
}}

% sn-apacite.bst writes URLs as bare groups inside APACrefURL, which breaks on
% underscores; typeset them with \url instead.
\makeatletter
\renewenvironment{{APACrefURL}}[1][]{{%
  \ifx\@empty#1\@empty\BRetrievedFrom\else\BRetrieved{{#1}}\fi\url}}{{\unskip}}
\makeatother

\theoremstyle{{thmstyleone}}
"""
    front = rf"""
\begin{{document}}

\title[{TITLE}]{{{TITLE}\\ {SUBTITLE}}}

\author*[1]{{\fnm{{{AUTHOR_GIVEN}}} \sur{{{AUTHOR_FAMILY}}}}}\email{{{EMAIL}}}

\affil*[1]{{\orgdiv{{{ORGDIV}}}, \orgname{{{ORGNAME}}}, \orgaddress{{\city{{{CITY}}}, \country{{{COUNTRY}}}}}}}

\abstract{{\unboldmath {abstract}}}

\keywords{{{kw}}}

\maketitle
% "et al." for three or more authors from the first citation on (the journal's
% style), instead of natbib's longnamesfirst.
\makeatletter\NAT@longnamesfalse\makeatother
"""
    back = rf"""
\backmatter

\bmhead{{Supplementary information}}
Online Resource~1 contains Appendices~A--G: condensed statements and proofs of
all results (Appendix~A), corrections to the first version of this work
(Appendix~B), tables of related tools and guarantees (Appendix~C), the
analysis protocol with its amendments and deviations (Appendix~D),
experimental details (Appendix~E), additional results (Appendix~F) and
numerical checks of the theory (Appendix~G). Online Resource~2 is the technical
supplement, with the full statements and proofs, extensions, sharper
constants and numerical illustrations.

\section*{{Declarations}}

\bmhead{{Funding}}
No funding was received to assist with the preparation of this manuscript.

\bmhead{{Competing interests}}
The author has no relevant financial or non-financial interests to disclose.

\bmhead{{Ethics approval and consent to participate}}
Not applicable. The study involves no human participants, human data or
animals.

\bmhead{{Consent for publication}}
Not applicable.

\bmhead{{Data availability}}
No new data were collected from people or other external sources. All
evaluation prompts are generated by the released code, and the small
transformers are trained by it. The only external artefacts are the publicly
available GPT-2 small and GPT-2 medium checkpoints, obtained from the Hugging
Face Hub. The task files, the per-prompt score matrices, the analysis outputs
and the analysis protocol with its amendments are available at
\url{{{REPO_URL}}}, with one exception: the 57~MB score matrix of the first
version's small induction transformer (the induction row of
Table~\ref{{tab:corrections}}), left out because of its size. The two scripts
named under Code availability do not read it; they read the stored outputs of
the analyses that do, so it is needed only to rerun those analyses. The
model's checkpoint is not in the repository either, so a new matrix is made by
retraining the model with
\texttt{{experiments/train\_tiny\_models.py -{{}}-only b}} and scoring it with
\texttt{{experiments/tiny\_score\_matrices.py -{{}}-which B}}, as the
repository's README describes; a retrained model may not reproduce the original
matrix exactly. The first version of this work (paper, code and its cached
score matrices, likewise without this one) is archived at Zenodo
(\url{{https://doi.org/{ZENODO_V1}}}).

\bmhead{{Materials availability}}
Not applicable.

\bmhead{{Code availability}}
All code and the source of the article are available at \url{{{REPO_URL}}}.
Two scripts work from the stored results and need no GPU:
\texttt{{experiments/make\_paper\_assets.py}} regenerates every figure, the
eight tables of experimental results
(Tables~\ref{{tab:tasks}}--\ref{{tab:templates}}
and~\ref{{tab:trials}}--\ref{{tab:nearbest}}) and nearly every experimental
number, and \texttt{{experiments/make\_corrections.py}} regenerates
Table~\ref{{tab:corrections}} and the other numbers of
Appendix~\ref{{app:corrections}}. Table~\ref{{tab:roadmap}} and
Tables~\ref{{tab:related}} and~\ref{{tab:tools}} are written by hand.

\bmhead{{Author contribution}}
{AUTHOR_GIVEN} {AUTHOR_FAMILY}: conceptualization, methodology, software,
validation, formal analysis, investigation, data curation, visualization,
writing (original draft) and writing (review and editing); the software,
investigation and drafting were carried out with the language-model assistance
described in the AI declaration.

\bmhead{{AI declaration}}
System: large language models of Anthropic's Claude family (including Claude
Opus 5.5), used in 2026 through the Claude Code agent environment, which let
the models write and run code. Purpose and extent: the models implemented the
software, including the code that draws every figure and every table of
results from the stored results; ran the experiments and analyses; proposed and critiqued design
options; derived, revised and checked mathematical statements and proofs;
searched for and checked the literature; drafted and edited text in all
sections; and performed the separate checking and review passes that the
article mentions (the design panel, the review of the draft and the checks of
Appendices~D, E and~G). No figure is an AI-generated image: every figure is a
plot of stored results drawn by that code, and each caption says so. The author
directed the work and takes full responsibility for the content of the article,
including its argument, interpretation and conclusions.

\label{{ms:refstart}}
\bibliography{{references}}

\end{{document}}
"""
    return "\n".join([preamble, macros, supp, statics, front, body, back])


# --------------------------------------------------------------------------
# Online Resource 2: the technical supplement
# --------------------------------------------------------------------------
KIND = {"thm": "Theorem", "prop": "Proposition", "lem": "Lemma", "cor": "Corollary",
        "rem": "Remark", "def": "Definition"}


def mapping_table(combined: dict, supp: dict) -> str:
    """Table of the results stated both in Appendix A and in the supplement."""
    # In the order in which the results appear in Appendix A (the .aux order).
    rows = []
    for lab, (anum, _) in combined.items():
        kind = KIND.get(lab.split(":")[0])
        if not kind or lab not in supp or not re.fullmatch(r"[A-G]\.\d+", anum):
            continue
        snum = supp[lab][0]
        if snum.startswith("S"):
            rows.append((None, f"{kind}~{anum} & {kind}~{snum} \\\\"))
    body = "\n".join(r for _, r in rows)
    return (r"""\begin{center}
\small
\begin{longtable}{ll}
\toprule
Online Resource 1 (Appendix A) & This supplement \\
\midrule
\endhead
""" + body + r"""
\bottomrule
\end{longtable}
\end{center}
""")


def build_supplement(macros: str, table: str = "") -> str:
    src = (PAPER / "supplement.tex").read_text()
    rest = src.split("\\begin{document}", 1)[1]
    sections = rest.split("\\maketitle", 1)[1]
    sections = sections.split("\\bibliographystyle", 1)[0]
    # Drop the preprint's introductory note (rewritten below).
    sections = sections[sections.index("\\section{Preliminaries}"):]
    flat = []
    for line in sections.split("\n"):
        c = comment_start(line)
        code = line if c is None else line[:c]
        parts = re.split(r"\\input\{([^}]*)\}", code)
        flat.append("".join(flatten(p) if i % 2 else p for i, p in enumerate(parts)))
    body = drop_comments("\n".join(flat))
    body = replace_once(
        body,
        " A\ntechnical supplement in the repository contains extensions, sharper constants\n"
        "and further numerical illustrations that are not needed for the main text.",
        "",
        "supplement sentence in the preliminaries")
    # In this document the sections are sections of the supplement, not
    # appendices of the article.
    own = set(re.findall(r"\\(?:sub)*section\*?\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}\s*\\label\{([^}]+)\}", body))
    body = re.sub(r"Appendix~\\ref\{([^}]+)\}",
                  lambda m: ("Section~" if m.group(1) in own else "Appendix~") + f"\\ref{{{m.group(1)}}}",
                  body)
    body = body.replace("Throughout the appendix", "Throughout this supplement")
    body = re.sub(r"This part of the\s+appendix", "This part of the supplement", body)
    body = re.sub(r"this\s+appendix", "this supplement", body)
    body = re.sub(r"\s+in the\s+appendix(?=\s+replaces)", "", body)
    counters = "".join(f"\\numberwithin{{{c}}}{{section}}\n" for c in THM_COUNTERS)
    return "\n".join([
        r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx,booktabs,multirow,array,enumitem,longtable}
\usepackage[authoryear,round]{natbib}
\usepackage{xcolor}
\usepackage{xr-hyper}
\externaldocument{combined}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
\usepackage{microtype}
\emergencystretch=3em""",
        macros,
        r"\renewcommand{\thesection}{S\arabic{section}}",
        counters + r"\numberwithin{equation}{section}",
        r"\renewcommand{\thepage}{OR2-\arabic{page}}",
        r"\begin{document}",
        rf"""\begin{{center}}
{{\Large\bfseries Online Resource 2}}\par\medskip
{{\large Technical supplement to the article}}\par\medskip
{{\large\itshape {TITLE}\\ {SUBTITLE}}}\par\medskip
{AUTHOR_GIVEN} {AUTHOR_FAMILY}\par
{{\small {ORGDIV}, {ORGNAME}, {CITY}, {COUNTRY}; \texttt{{{EMAIL}}}}}\par\medskip
{{\small Submitted to \emph{{Machine Learning}}}}
\end{{center}}
\medskip
\noindent This supplement contains the complete statements and proofs of the
theoretical results of the article, with the extensions, sharper constants,
remarks and numerical illustrations that the condensed Appendix~A
(Online Resource~1) omits. Its sections, results and equations are numbered
with the prefix S (Section~S3, Proposition~S3.1). Numbers with an appendix
letter (Proposition~A.3, Appendix~G) refer to Online Resource~1, and
Sections~1--9 and unlettered numbers to the main article. Labels such as
(A1)--(A3), (S1)--(S3) and (U) name assumptions and displays, not numbered
items. A result stated both here and in Appendix~A has a number in each; the
table below lists the pairs.
\bigskip
""" + table,
        body,
        r"\bibliographystyle{plainnat}",
        r"\bibliography{references_esm}",
        r"\end{document}",
    ])


# --------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------
def manuscript_bib(text: str) -> str:
    """Bibliography for the sn-apacite manuscript: DOIs of non-article entries
    as https://doi.org links (the style prints DOIs of articles only), and
    venue names in booktitles kept in title case."""
    out, pos = [], 0
    for m in re.finditer(r"@(\w+)\{([^,\s]+),", text):
        out.append(text[pos:m.start()])
        end = _group(text, m.end() - len(m.group(2)) - 2)
        entry = text[m.start():end]
        if m.group(1).lower() != "article":
            d = re.search(r"\bdoi\s*=\s*\{([^}]*)\}", entry)
            if d:
                link = "https://doi.org/" + d.group(1).strip()
                if re.search(r"\n\s*url\s*=", entry):
                    entry = re.sub(r"(\n\s*url\s*=\s*)\{[^}]*\}",
                                   lambda u: u.group(1) + "{" + link + "}", entry, count=1)
                else:
                    entry = entry[:-1].rstrip().rstrip(",") + ",\n  url = {" + link + "}\n}"
        b = re.search(r"(\n\s*booktitle\s*=\s*)\{", entry)
        if b:
            i = b.end() - 1
            j = _group(entry, i)
            entry = entry[:i] + "{" + entry[i:j] + "}" + entry[j:]
        out.append(entry)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def plain_abstract() -> str:
    """The abstract as plain text, for the submission form."""
    values = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$",
                         (PAPER / "generated" / "numbers_v2.tex").read_text(), re.M):
        values[m.group(1)] = m.group(2)
    text = drop_comments(flatten("sections/abstract_mlj"))
    text = re.sub(r"\\(\w+)\{\}|\\(\w+)",
                  lambda m: values.get(m.group(1) or m.group(2), m.group(0)), text)
    for old, new in [("\\Delta", "Δ"), ("\\alpha", "α"), ("^2", "²"), ("\\log", "log"),
                     ("\\%", "%"), ("{,}", ","), ("--", "–"), ("$", ""), ("~", " ")]:
        text = text.replace(old, new)
    text = re.sub(r"\s+", " ", text).strip()
    if "\\" in text or "{" in text:
        raise SystemExit(f"unconverted TeX in the plain abstract: {text}")
    return text


def latexmk(tex: str, cwd: Path) -> None:
    cmd = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
           "-file-line-error", tex]
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stdout[-6000:])
        raise SystemExit(f"latexmk failed on {tex}")


def log_problems(log: Path) -> list[str]:
    text = log.read_text(errors="replace")
    probs = []
    for pat in [r"LaTeX Warning: Reference `[^']*' on page \d+ undefined",
                r"LaTeX Warning: Citation `[^']*' on page \d+ undefined",
                r"LaTeX Warning: There were undefined references",
                r"Overfull \\hbox \((\d+\.\d+)pt too wide\)"]:
        for m in re.finditer(pat, text):
            if m.groups() and float(m.group(1)) < 1.0:
                continue
            probs.append(m.group(0))
    return probs


def extract(pdf: Path, first: int, dest: Path) -> int:
    reader = PdfReader(str(pdf))
    writer = PdfWriter()
    for i in range(first - 1, len(reader.pages)):
        writer.add_page(reader.pages[i])
    writer.add_metadata({"/Title": f"Online Resource 1: {FULL_TITLE}",
                         "/Author": f"{AUTHOR_GIVEN} {AUTHOR_FAMILY}"})
    with dest.open("wb") as fh:
        writer.write(fh)
    return len(reader.pages) - first + 1


def strip_dead_links(path: Path) -> None:
    """Remove link annotations whose target is not in the file: links to other
    files (GoToR, from xr-hyper) and named destinations on pages cut away."""
    reader = PdfReader(str(path))
    names = set(reader.named_destinations.keys())
    writer = PdfWriter(clone_from=reader)
    removed = 0
    for page in writer.pages:
        annots = page.get("/Annots")
        if not annots:
            continue
        keep = []
        for ref in annots:
            a = ref.get_object()
            if a.get("/Subtype") == "/Link":
                act = a.get("/A")
                act = act.get_object() if act is not None else None
                dest = a.get("/Dest")
                if act is not None and act.get("/S") == "/GoToR":
                    removed += 1
                    continue
                target = act.get("/D") if act is not None and act.get("/S") == "/GoTo" else dest
                if isinstance(target, str) and str(target) not in names:
                    removed += 1
                    continue
            keep.append(ref)
        page[NameObject("/Annots")] = ArrayObject(keep)
    with path.open("wb") as fh:
        writer.write(fh)
    print(f"{path.name}: removed {removed} dead links")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    # On exFAT, macOS keeps "._" companion files that vanish with their main
    # file, so a plain rmtree can race with them.
    shutil.rmtree(BUILD, ignore_errors=True)
    shutil.rmtree(BUILD, ignore_errors=True)
    BUILD.mkdir(exist_ok=True)
    for f in ["sn-jnl.cls", BST]:
        shutil.copy(TEMPLATE / f, BUILD / f)
    # The Online Resources use the paper's bibliography as it is (plainnat).
    # The manuscript's style (sn-apacite) prints a DOI only for journal
    # articles and lowercases venue names, so it gets a copy with DOI links as
    # URLs and venue names protected.
    shutil.copy(PAPER / "references.bib", BUILD / "references_esm.bib")
    (BUILD / "references.bib").write_text(manuscript_bib((PAPER / "references.bib").read_text()))
    (BUILD / "figures").mkdir()
    for fig in (PAPER / "figures").glob("*.pdf"):
        if not fig.name.startswith("._"):
            shutil.copy(fig, BUILD / "figures" / fig.name)
    for old, new in FIGURES.items():
        shutil.copy(PAPER / "figures" / f"{old}.pdf", BUILD / f"{new}.pdf")

    body = shared_body()
    macros = preamble_macros()

    # 1. Combined document: numbers and Online Resource 1.
    (BUILD / "combined.tex").write_text(build_combined(body, macros))
    latexmk("combined.tex", BUILD)
    combined = aux_labels(BUILD / "combined.aux")
    # Online Resource 1 starts at the page labelled OR1-1 (hyperref writes
    # PDF page labels from \thepage).
    page_labels = PdfReader(str(BUILD / "combined.pdf")).page_labels
    first = page_labels.index("OR1-1") + 1
    n_or1 = extract(BUILD / "combined.pdf", first, OUT / "ESM_1.pdf")

    # 2. Online Resource 2 (two passes: the second adds the table that maps
    #    the results of Appendix A to their numbers in the supplement).
    (BUILD / "supplement_mlj.tex").write_text(build_supplement(macros))
    latexmk("supplement_mlj.tex", BUILD)
    supp = aux_labels(BUILD / "supplement_mlj.aux")
    (BUILD / "supplement_mlj.tex").write_text(
        build_supplement(macros, mapping_table(combined, supp)))
    latexmk("supplement_mlj.tex", BUILD)
    supp = aux_labels(BUILD / "supplement_mlj.aux")
    shutil.copy(BUILD / "supplement_mlj.pdf", OUT / "ESM_2.pdf")
    strip_dead_links(OUT / "ESM_1.pdf")
    strip_dead_links(OUT / "ESM_2.pdf")

    # 3. Manuscript.
    app_labels = set(re.findall(r"\\label\{([^}]*)\}", flatten("sections/appendix")))
    body_labels = set(re.findall(r"\\label\{([^}]*)\}", body))
    cited = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]*)\}", body))
    statics = static_labels(cited & app_labels, combined)
    abstract = drop_comments(flatten("sections/abstract_mlj")).strip()
    ms = build_manuscript(to_template(body), macros, statics, abstract, supplement_macros(supp))
    # The declarations also cite appendix tables (those of Appendix B, C and F),
    # some of which the body does not cite: define their numbers too.
    back_cited = set(re.findall(r"\\(?:ref|eqref|pageref)\{([^}]*)\}",
                                ms.split("\\backmatter", 1)[1]))
    extra = (back_cited - body_labels) & set(combined)
    if extra - (cited & app_labels):
        statics = static_labels((cited & app_labels) | extra, combined)
        ms = build_manuscript(to_template(body), macros, statics, abstract, supplement_macros(supp))
    undefined = back_cited - body_labels - set(combined)
    if undefined:
        raise SystemExit(f"the declarations cite undefined labels: {sorted(undefined)}")
    (BUILD / "manuscript.tex").write_text(ms)
    latexmk("manuscript.tex", BUILD)
    manuscript = aux_labels(BUILD / "manuscript.aux")
    mismatch = {lab: (manuscript.get(lab, ("?",))[0], combined[lab][0])
                for lab in body_labels if manuscript.get(lab, ("?",))[0] != combined[lab][0]}
    if mismatch:
        raise SystemExit(f"manuscript and combined numbering differ: {mismatch}")

    # 4. Contribution information sheet and cover letter (hand-written
    #    sources in submission_mlj/, reading numbers from the manuscript).
    for doc in ["MLJ_contribution_information_sheet", "cover_letter"]:
        latexmk(f"{doc}.tex", OUT)
    for doc, limit in [("MLJ_contribution_information_sheet", 2), ("cover_letter", 1)]:
        n = len(PdfReader(str(OUT / f"{doc}.pdf")).pages)
        if n > limit:
            raise SystemExit(f"{doc}.pdf has {n} pages; the limit is {limit}")

    # 5. Upload files.  Springer's compiler is most reliable with the
    #    bibliography pasted into the .tex, so the uploaded manuscript.tex
    #    carries the .bbl; references.bib and the .bst are included as sources.
    bbl = (BUILD / "manuscript.bbl").read_text()
    # sn-apacite leaves empty \newblock paragraphs after some entries, which
    # add a blank line under raggedbottom; drop them.
    while True:
        new = re.sub(r"\n\\newblock\n\n(?=\\newblock\n\n|\\PrintBackRefs)", "\n", bbl)
        if new == bbl:
            break
        bbl = new
    # Close the gap that apacite leaves before a DOI, and end page ranges
    # followed by a URL with a full stop (APA), as in "273--306. Retrieved from".
    bbl = replace_once(bbl, "\\begin{thebibliography}{}",
                       "\\begin{thebibliography}{}\n"
                       "\\renewcommand{\\doi}[1]{\\unskip\\unskip\\unskip\\space\\url{https://doi.org/#1}}",
                       "start of the bibliography")
    bbl = re.sub(r",\}(\s*\\newblock\s*\\begin\{APACrefURL\})", r".}\1", bbl)
    upload_tex = replace_once(ms, "\\bibliography{references}", bbl.strip(), "bibliography")
    upload = {"manuscript.tex": upload_tex}
    files = ["references.bib", "sn-jnl.cls", BST, *[f"{n}.pdf" for n in FIGURES.values()]]
    check = BUILD / "upload_check"
    check.mkdir()
    (check / "manuscript.tex").write_text(upload_tex)
    for f in files:
        shutil.copy(BUILD / f, check / f)
    latexmk("manuscript.tex", check)  # compiles from the upload files alone
    for f in ["manuscript.tex", "manuscript.pdf"]:
        shutil.copy(check / f, OUT / f)
    for new in FIGURES.values():
        shutil.copy(BUILD / f"{new}.pdf", OUT / f"{new}.pdf")
    with zipfile.ZipFile(OUT / "source_package.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manuscript.tex", upload_tex)
        for f in files:
            z.write(BUILD / f, arcname=f)

    abstract_txt = plain_abstract()
    (OUT / "abstract.txt").write_text(abstract_txt + "\n")

    # Report.
    print(f"abstract: {len(abstract_txt.split())} words (limit 150-250)")
    if not 150 <= len(abstract_txt.split()) <= 250:
        raise SystemExit("abstract outside 150-250 words")
    pages = {p: len(PdfReader(str(OUT / p)).pages)
             for p in ["manuscript.pdf", "ESM_1.pdf", "ESM_2.pdf",
                       "MLJ_contribution_information_sheet.pdf", "cover_letter.pdf"]}
    print(f"pages: {pages} (Online Resource 1 from combined page {first}, {n_or1} pages)")
    print(f"appendix labels cited in the manuscript: {len(cited & app_labels)}")
    logs = [BUILD / f"{d}.log" for d in ["combined", "manuscript", "supplement_mlj"]]
    logs += [check / "manuscript.log"]
    logs += [OUT / f"{d}.log" for d in ["MLJ_contribution_information_sheet", "cover_letter"]]
    for log in logs:
        doc = log.stem
        probs = log_problems(log)
        print(f"{doc}.log: {len(probs)} problems")
        for p in probs[:40]:
            print("   ", p)


if __name__ == "__main__":
    main()

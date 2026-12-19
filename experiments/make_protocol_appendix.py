"""Convert PROTOCOL.md into the LaTeX appendix, verbatim apart from typesetting.

    python experiments/make_protocol_appendix.py

The appendix reproduces the protocol and every amendment with its time stamp,
so that a reader can check what was fixed before which result was seen.
"""

import os
import re
import subprocess

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PANDOC = "/Users/ihorkendiukhov/anaconda3/bin/pandoc"


def fix_tables(tex: str) -> str:
    """Replace pandoc's longtable column specification (which needs arithmetic
    the article class does not load) by fixed widths, and its minipage header
    cells by bold text."""
    out, pos = [], 0
    key = "\\begin{longtable}[]{"
    while True:
        i = tex.find(key, pos)
        if i < 0:
            out.append(tex[pos:])
            break
        out.append(tex[pos:i])
        j, depth = i + len(key), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(tex[j], 0)
            j += 1
        spec = tex[i + len(key): j - 1]
        ncol = spec.count("p{")
        widths = {2: (0.27, 0.69)}.get(ncol, tuple([round(0.96 / max(ncol, 1), 3)] * ncol))
        cols = "".join(f">{{\\raggedright\\arraybackslash}}p{{{w}\\linewidth}}" for w in widths)
        out.append("\\begin{longtable}{@{}" + cols + "@{}}")
        pos = j
    tex = "".join(out)
    tex = re.sub(r"\\begin\{minipage\}\[b\]\{\\linewidth\}\\raggedright\n(.*?)\n\\end\{minipage\}",
                 r"\\textbf{\1}", tex, flags=re.S)
    return tex


def main() -> None:
    src = open(os.path.join(ROOT, "PROTOCOL.md")).read()
    # the first-level title is replaced by the appendix heading; demote the rest by one level
    src = re.sub(r"^# .*\n", "", src, count=1, flags=re.M)
    tex = subprocess.run([PANDOC, "-f", "markdown", "-t", "latex", "--wrap=preserve",
                          "--shift-heading-level-by=0"], input=src, capture_output=True, text=True,
                         check=True).stdout
    # pandoc emits \tightlist and longtable; keep the output self-contained for the article class
    tex = tex.replace("\\tightlist\n", "")
    tex = re.sub(r"\\def\\LTcaptype\{none\} % do not increment counter\n", "", tex)
    tex = re.sub(r"\\begin\{longtable\}\[\]\{@\{\}(.*?)@\{\}\}", r"\\begin{longtable}{\1}", tex)
    tex = re.sub(r"\\real\{([0-9.]+)\}", r"\1", tex)
    tex = tex.replace("\\label{", "\\label{protocol:")
    tex = re.sub(r"\\hypertarget\{[^}]*\}\{%\n", "", tex)
    tex = re.sub(r"\}\n(?=\\subsection|\\subsubsection|\\paragraph)", "\n", tex)
    tex = fix_tables(tex)
    # longtable steps the table counter even without a caption (the \LTcaptype
    # line removed above would have prevented it); give the number back.
    tex = tex.replace("\\end{longtable}\n",
                      "\\end{longtable}\n\\addtocounter{table}{-1}% no caption, so no number\n")
    tex = re.sub(r"(\\label\{protocol:[^}]*\})\}", r"\1", tex)
    tex = re.sub(r"\\(sub)*section\{([0-9]+)\. ", lambda m: m.group(0)[: m.group(0).index("{") + 1], tex)
    umap = {"α": "$\\alpha$", "γ": "$\\gamma$", "θ": "$\\theta$", "Δ": "$\\Delta$", "ε": "$\\varepsilon$", "≤": "$\\le$",
            "≥": "$\\ge$", "≈": "$\\approx$", "×": "$\\times$", "−": "$-$", "·": "$\\cdot$", "‖": "$\\|$",
            "→": "$\\to$", "≠": "$\\ne$", "λ": "$\\lambda$", "φ": "$\\varphi$", "π": "$\\pi$",
            "σ": "$\\sigma$", "ρ": "$\\rho$", "μ": "$\\mu$", "…": "\\dots{}", "—": "---", "–": "--",
            "“": "``", "”": "''", "’": "'", "‘": "`", "²": "$^2$", "√": "$\\surd$", "∈": "$\\in$",
            "≥": "$\\ge$", "∞": "$\\infty$", "±": "$\\pm$", "τ": "$\\tau$", "ν": "$\\nu$"}
    for a, b in umap.items():
        tex = tex.replace(a, b)
    left = sorted({ch for ch in tex if ord(ch) > 127})
    if left:
        print("non-ASCII characters left:", left)
    header = ("% Generated from PROTOCOL.md by experiments/make_protocol_appendix.py -- do not edit.\n"
              "The protocol below was written before the first run of the experiments on the new task pools;\n"
              "it is reproduced as it stands at the end of the study, with every amendment, newest first in\n"
              "its last part, each with the time at which it was made and what had been seen by then.\n\n")
    out = os.path.join(ROOT, "paper", "generated", "protocol.tex")
    with open(out, "w") as f:
        f.write(header + tex)
    print("wrote", out, len(tex), "characters")


if __name__ == "__main__":
    main()

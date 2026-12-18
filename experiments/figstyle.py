"""One visual system for every figure of the paper.

The figures are static (PDF) on a white surface.  Colours are the first slots
of a categorical palette that was checked for separation under colour-vision
deficiency (all pairs for the first three slots, adjacent pairs for the first
four); because two of them have low contrast against white, every series is
also named by a direct label or a legend entry and, in scatter plots, by a
marker shape.  Text is never drawn in a series colour.

Marks: lines 2 pt, markers at least 8 px with a white ring, thin bars, solid
hairline grid, dashed 1.5 pt reference lines in the secondary text colour that
carry their name and value.  One y-axis per panel.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)
MARKERS = ("o", "s", "^", "D")
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
MUTED = "#b5b5b5"  # de-emphasised context marks
SURFACE = "#ffffff"

FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures")


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "regular",
        "axes.titlelocation": "left",
        "axes.labelsize": 8.5,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "text.color": INK,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 1.4,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.5,
        "lines.markeredgecolor": SURFACE,
        "lines.markeredgewidth": 1.2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
    })


def reference(ax, value: float, label: str, axis: str = "y", pos: float = 0.99, ha: str = "right",
              va: str = "bottom") -> None:
    """A dashed reference line in the secondary ink, carrying its name and value."""
    kw = dict(color=INK2, linewidth=1.2, linestyle=(0, (5, 3.5)), zorder=1.5)
    if axis == "y":
        ax.axhline(value, **kw)
        ax.text(pos, value, " " + label + " ", transform=ax.get_yaxis_transform(), ha=ha, va=va, color=INK2,
                fontsize=7.5)
    else:
        ax.axvline(value, **kw)
        ax.text(value, pos, " " + label + " ", transform=ax.get_xaxis_transform(), ha=ha, va=va, color=INK2,
                fontsize=7.5, rotation=90)


def dots(ax, x, y, color, marker="o", size=44, zorder=3, alpha=1.0, **kw):
    """Markers with a white ring so that overlapping points stay legible."""
    return ax.scatter(x, y, s=size, color=color, marker=marker, edgecolors=SURFACE, linewidths=1.0,
                      zorder=zorder, alpha=alpha, **kw)


def end_label(ax, x, y, text, dx=4, dy=0, ha="left", va="center", **kw) -> None:
    """A direct label next to the last point of a series, in the text colour."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, color=INK,
                fontsize=7.5, **kw)


def panel_label(ax, letter: str) -> None:
    ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom",
            color=INK)


def save(fig, name: str) -> str:
    os.makedirs(FIGDIR, exist_ok=True)
    path = os.path.join(FIGDIR, name)
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    return path + ".pdf"

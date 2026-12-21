"""Shared figure style. Subtype colours are fixed so a subtype looks the same in every figure."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402

SUBTYPE_COLORS = {"Basal": "#257de0", "Her2": "#f47230", "LumA": "#00b894", "LumB": "#f2a600"}
SCHEME_COLORS = {"cell": "#ec4647", "donor": "#257de0", "cohort": "#6a4ce2"}
NEUTRAL = "#9a9a9a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "text.color": TEXT,
    })


def save(fig, name: str) -> Path:
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = C.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def panel_label(ax, letter: str) -> None:
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")

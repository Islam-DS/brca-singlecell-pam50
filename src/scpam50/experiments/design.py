"""Figure 0: the three evaluation designs, drawn from the real cohort structure."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C
from .. import plotting as pl
from ..data import load


def run(quick: bool = False) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    co = load()
    d = co.donors.reset_index()
    pl.setup()

    # a small illustrative slice: 3 cohorts x 4 tumours x 6 cells
    rng = np.random.default_rng(3)
    cohorts = d.groupby("cohort").size().sort_values(ascending=False).index[:3]
    tumours = pd.concat([d[d.cohort == c].groupby("label").head(1).head(4) for c in cohorts])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    designs = [
        ("Cell-level split", "cells of one tumour land in both sets", "cell"),
        ("Donor-level split", "each tumour is entirely train or test", "donor"),
        ("Leave-one-cohort-out", "a whole study is held out", "cohort"),
    ]
    n_cells = 6
    for ax, (title, sub, kind) in zip(axes[:3], designs):
        for i, (_, t) in enumerate(tumours.iterrows()):
            row = len(tumours) - 1 - i
            ci = list(cohorts).index(t.cohort)
            for j in range(n_cells):
                if kind == "cell":
                    test = rng.random() < 0.25
                elif kind == "donor":
                    test = i % 4 == 1
                else:
                    test = ci == 1
                ax.add_patch(Rectangle((j, row), 0.86, 0.8, facecolor=pl.SUBTYPE_COLORS[t.label],
                                       edgecolor=pl.TEXT if test else "white", linewidth=1.8 if test else 0.5,
                                       alpha=1.0 if test else 0.45))
            ax.text(-0.3, row + 0.4, f"tumour {i + 1}", ha="right", va="center", fontsize=7.5, color=pl.TEXT_2)
            if i % 4 == 0:
                ax.text(n_cells + 0.2, row - 1.1, f"study {ci + 1}", rotation=90, va="center", fontsize=7.5,
                        color=pl.TEXT_2)
        for k in range(1, len(cohorts)):
            ax.axhline(len(tumours) - 4 * k, color=pl.TEXT_2, lw=0.8, ls=":")
        ax.set_xlim(-3.2, n_cells + 0.9)
        ax.set_ylim(-0.3, len(tumours) + 0.1)
        ax.axis("off")
        ax.set_title(f"{title}\n", fontsize=10.5)
        ax.text(0.5, 1.0, sub, transform=ax.transAxes, ha="center", fontsize=8.5, color=pl.TEXT_2)

    ax = axes[3]
    ax.axis("off")
    y = 0.92
    ax.text(0, y, "Legend", fontweight="bold", fontsize=9.5, transform=ax.transAxes)
    for c in C.SUBTYPES:
        y -= 0.1
        ax.add_patch(Rectangle((0, y - 0.03), 0.07, 0.06, facecolor=pl.SUBTYPE_COLORS[c], transform=ax.transAxes))
        ax.text(0.1, y, f"PAM50 {c} tumour", va="center", fontsize=8.5, transform=ax.transAxes)
    y -= 0.13
    ax.add_patch(Rectangle((0, y - 0.03), 0.07, 0.06, facecolor="white", edgecolor=pl.TEXT, lw=1.8,
                           transform=ax.transAxes))
    ax.text(0.1, y, "test cell (outlined)", va="center", fontsize=8.5, transform=ax.transAxes)
    y -= 0.16
    ax.text(0, y, f"Data: {len(co.obs):,} cells, {len(d)} tumours,\n{d.cohort.nunique()} studies, "
            f"{co.X.shape[1]:,} genes.\nOne PAM50 label per tumour.", fontsize=8.5, va="top",
            transform=ax.transAxes, color=pl.TEXT_2)

    fig.tight_layout()
    pl.save(fig, "fig0_study_design")

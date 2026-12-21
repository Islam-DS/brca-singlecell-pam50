"""Experiment 4: what does single-cell resolution add? Intra-tumour subtype mixing.

PAM50 assigns one label per tumour. Using out-of-fold predictions from the
donor-level CV (every cell is scored by a model that never saw its tumour), we
ask how many cells of each tumour look like a different subtype, and whether
those discordant cells differ in independent, precomputed programme scores
(Hallmark proliferation / oestrogen response, HBCA lineage states).

The scores are computed from the same transcriptome, so this characterises
discordant cells rather than validating them with an orthogonal assay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, wilcoxon
from statsmodels.stats.multitest import multipletests

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import aggregate_patients, donor_split, expected_calibration_error
from .benchmark import cached_oof

PROGRAMMES = [
    "G2m Checkpoint (Hall.)", "E2f Targets (Hall.)", "Estrogen Response Early (Hall.)",
    "Estrogen Response Late (Hall.)", "Epithelial Mesenchymal Transition (Hall.)",
    "Basal (HBCA)", "Lumhr-Major (HBCA)", "Lumsec-Major (HBCA)", "Malignancy_Score",
]
MIN_CELLS = 15  # per tumour and per called-subtype group, for a paired comparison


def _oof(co) -> np.ndarray:
    return cached_oof(co, "hvg", "logreg", "expr", donor_split(co.obs), resume=True)


def paired_tests(diffs: dict) -> pd.DataFrame:
    """Wilcoxon signed-rank test per (tumour subtype, called subtype, programme), BH-adjusted.

    ``diffs`` maps each key to per-tumour median differences. Tumours without a score
    (NaN) are dropped, so one missing score cannot invalidate the adjustment.
    """
    rows = []
    for (true, called, prog), v in diffs.items():
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        if len(v) < 5:
            continue
        rows.append({"tumour_subtype": true, "cells_called": called, "programme": prog, "n_tumours": len(v),
                     "median_shift": float(np.median(v)), "frac_tumours_up": float((v > 0).mean()),
                     "p": float(wilcoxon(v).pvalue)})
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = multipletests(out["p"], method="fdr_bh")[1]
    return out


def run(quick: bool = False) -> None:
    co = load()
    obs = co.obs.copy()
    P = _oof(co)
    obs["called"] = np.asarray(C.SUBTYPES)[P.argmax(1)]
    obs["confidence"] = P.max(1)
    obs["label"] = obs["label"].astype(str)
    sc = co.scores.loc[obs.index]
    sc["Malignancy_Score"] = obs["Malignancy_Score"]

    # per-tumour composition --------------------------------------------------------
    pt = aggregate_patients(P, obs)
    fr = pt[[f"frac_{c}" for c in C.SUBTYPES]].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(fr > 0, fr * np.log(fr), 0), axis=1) / np.log(len(C.SUBTYPES))
    pt["entropy"] = ent
    pt["concordant_fraction"] = [pt.loc[d, f"frac_{pt.loc[d, 'label']}"] for d in pt.index]
    pt["grade"] = obs.groupby("donor_id")["grade"].first()
    pt.to_csv(C.RESULTS_DIR / "heterogeneity_per_tumour.csv")

    # paired programme comparison: discordant vs concordant cells within tumours --------
    diffs = {}
    for true in C.SUBTYPES:
        for called in C.SUBTYPES:
            if called == true:
                continue
            for d, g in obs[obs["label"] == true].groupby("donor_id"):
                a, b = g[g["called"] == called].index, g[g["called"] == true].index
                if len(a) < MIN_CELLS or len(b) < MIN_CELLS:
                    continue
                for p in PROGRAMMES:
                    diffs.setdefault((true, called, p), []).append(sc.loc[a, p].median() - sc.loc[b, p].median())
    tests = paired_tests(diffs)
    tests.to_csv(C.RESULTS_DIR / "heterogeneity_discordant_programmes.csv", index=False)

    # heterogeneity vs histological grade ------------------------------------------------
    g = pt.dropna(subset=["grade"])
    groups = [g.loc[g.grade == k, "entropy"].to_numpy() for k in sorted(g.grade.unique())]
    kw = kruskal(*groups) if len(groups) > 1 else None

    y_idx = np.array([C.SUBTYPES.index(v) for v in obs["label"]])
    summary = {
        "median_concordant_fraction": float(pt["concordant_fraction"].median()),
        "tumours_with_>=20pct_discordant": int((pt["concordant_fraction"] <= 0.8).sum()),
        "n_tumours": int(len(pt)),
        "entropy_vs_grade_kruskal_p": float(kw.pvalue) if kw else None,
        "cell_ece": expected_calibration_error(P, y_idx),
    }
    pd.Series(summary).to_json(C.RESULTS_DIR / "heterogeneity_summary.json", indent=2)
    print(summary, flush=True)
    print(tests[tests.q < 0.05].sort_values("q").round(4).to_string(), flush=True)
    figure(pt, obs, sc, P, y_idx, tests)


def _reliability(ax, P, y_idx, n_bins=10):
    conf = P.max(1)
    ok = P.argmax(1) == y_idx
    edges = np.linspace(0.25, 1, n_bins + 1)
    mids, accs, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 50:
            mids.append(conf[m].mean()); accs.append(ok[m].mean()); ns.append(m.sum())
    ax.plot([0.25, 1], [0.25, 1], color=pl.NEUTRAL, ls="--", lw=1)
    ax.plot(mids, accs, "-o", color=pl.SCHEME_COLORS["donor"], lw=2, ms=5)
    ax.set_xlabel("Predicted confidence (cell)")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0.25, 1)
    ax.set_ylim(0, 1)


def figure(pt, obs, sc, P, y_idx, tests) -> None:
    import matplotlib.pyplot as plt

    pl.setup()
    fig = plt.figure(figsize=(13, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.55, wspace=0.35)

    # a: composition of every tumour
    ax = fig.add_subplot(gs[0, :])
    order = pt.assign(k=pt["label"].map(C.SUBTYPES.index)).sort_values(["k", "concordant_fraction"],
                                                                        ascending=[True, False])
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for c in C.SUBTYPES:
        v = order[f"frac_{c}"].to_numpy()
        ax.bar(x, v, 0.86, bottom=bottom, color=pl.SUBTYPE_COLORS[c], label=f"cells called {c}",
               edgecolor="white", linewidth=0.3)
        bottom += v
    start = 0
    for c in C.SUBTYPES:
        n = int((order["label"] == c).sum())
        ax.annotate("", xy=(start - 0.4, 1.04), xytext=(start + n - 0.6, 1.04), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color=pl.SUBTYPE_COLORS[c], lw=3))
        ax.text(start + n / 2 - 0.5, 1.07, f"PAM50 {c} tumours (n={n})", transform=ax.get_xaxis_transform(),
                ha="center", fontsize=8.5)
        start += n
    ax.set_xlim(-0.7, len(order) - 0.3)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_ylabel("Fraction of cells")
    ax.set_xlabel("Tumours (each bar = one tumour, never seen by the model that scored it)")
    ax.grid(False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8)
    ax.set_title("Single-cell subtype composition of each tumour", pad=24)
    pl.panel_label(ax, "a")

    # b: proliferation of LumA- and LumB-like cells inside luminal tumours, both directions
    ax = fig.add_subplot(gs[1, 0])
    prog = "G2m Checkpoint (Hall.)"
    q = tests.set_index(["tumour_subtype", "cells_called", "programme"])["q"]
    for x0, (true, other) in zip((0, 2.4), (("LumA", "LumB"), ("LumB", "LumA"))):
        pairs = []
        for d, g in obs[obs["label"] == true].groupby("donor_id"):
            a, b = g[g["called"] == "LumA"].index, g[g["called"] == "LumB"].index
            if len(a) >= MIN_CELLS and len(b) >= MIN_CELLS:
                pairs.append((sc.loc[a, prog].median(), sc.loc[b, prog].median()))
        pairs = np.array(pairs)
        for a, b in pairs:
            ax.plot([x0, x0 + 1], [a, b], color=pl.NEUTRAL, lw=0.8, zorder=1)
        for k, c in enumerate(("LumA", "LumB")):
            ax.scatter(np.full(len(pairs), x0 + k), pairs[:, k], s=24, color=pl.SUBTYPE_COLORS[c], zorder=3,
                       edgecolor="white", linewidth=0.6)
        ax.text(x0 + 0.5, 1.0, f"{true} tumours\nn={len(pairs)}, q={q[(true, other, prog)]:.1g}", ha="center", va="top",
                fontsize=8, transform=ax.get_xaxis_transform())
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))
    ax.set_xticks([0, 1, 2.4, 3.4], ["called\nLumA", "called\nLumB"] * 2)
    ax.set_xlim(-0.5, 3.9)
    ax.set_ylabel("G2/M score (tumour median)")
    ax.set_title("Proliferation of discordant cells", fontsize=9.5)
    pl.panel_label(ax, "b")

    # c: heterogeneity vs grade
    ax = fig.add_subplot(gs[1, 1])
    g = pt.dropna(subset=["grade"])
    grades = sorted(g.grade.unique())
    data = [g.loc[g.grade == k, "entropy"].to_numpy() for k in grades]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=pl.TEXT, lw=1.5))
    for b in bp["boxes"]:
        b.set(facecolor="#dbe9fb", edgecolor=pl.SCHEME_COLORS["donor"])
    rng = np.random.default_rng(1)
    for i, v in enumerate(data, 1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=14, color=pl.SCHEME_COLORS["donor"], zorder=3,
                   edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(1, len(grades) + 1), [f"grade {int(k)}\n(n={len(v)})" for k, v in zip(grades, data)])
    ax.set_ylabel("Subtype entropy within tumour")
    kwp = kruskal(*data).pvalue if len(data) > 1 else np.nan
    ax.set_title(f"Mixing vs histological grade\n(Kruskal-Wallis p={kwp:.2g})", fontsize=9.5)
    pl.panel_label(ax, "c")

    # d: calibration
    ax = fig.add_subplot(gs[1, 2])
    _reliability(ax, P, y_idx)
    ax.set_title(f"Cell-level calibration\n(ECE={expected_calibration_error(P, y_idx):.3f})", fontsize=9.5)
    pl.panel_label(ax, "d")

    pl.save(fig, "fig4_intratumour_heterogeneity")

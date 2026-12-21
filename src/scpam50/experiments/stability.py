"""Experiment 2b: how much of a benchmark score is the luck of the fold assignment?

With 110 patients, one 5-fold partition is a noisy yardstick. The fast models are
re-evaluated on ten independent patient-level partitions. All models see the same
partitions, so differences between models are compared within a partition.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import aggregate_patients, donor_split, oof_proba, scores
from ..models import make_model
from .benchmark import PSEUDOBULK, pseudobulk

N_REPEATS = 10
MODELS = [
    ("HVG-2000 + logistic", "hvg", "expr"),
    ("HVG-2000 without PAM50 genes + logistic", "hvg_nopam", "expr"),
    ("PAM50 genes + logistic", "pam50", "expr"),
    ("PAM50 ranks + logistic", "pam50rank", "expr"),
    ("Programme scores + logistic", "scores", "scores"),
]
REFERENCE = MODELS[0][0]


def run(quick: bool = False) -> None:
    co = load()
    obs = co.obs
    S = co.scores.loc[obs.index].to_numpy(np.float32)
    rows = []
    for r in range(2 if quick else N_REPEATS):
        splits = list(donor_split(obs, seed=C.SEED + r))
        fold = np.empty(len(obs), dtype=int)
        for k, (_, te) in enumerate(splits):
            fold[te] = k
        donor_fold = pd.Series(fold, index=obs["donor_id"].to_numpy()).groupby(level=0).first()
        tables = {}
        for name, feats, matrix in MODELS:
            P, _ = oof_proba(make_model(feats, "logreg", co.var), co.X if matrix == "expr" else S, obs, splits)
            tables[name] = aggregate_patients(P, obs)
        for name, feats, learner in PSEUDOBULK:
            tables[name] = pseudobulk(co, donor_fold, feats, learner)
        rows += [{"repeat": r, "model": n, **scores(t["label"], t["pred"])} for n, t in tables.items()]
        pd.DataFrame(rows).to_csv(C.RESULTS_DIR / "stability_repeated_cv.csv", index=False)
        print(r, {n: round(x["balanced_accuracy"], 3) for n, x in zip(tables, rows[-len(tables):])}, flush=True)

    df = pd.DataFrame(rows)
    wide = df.pivot(index="repeat", columns="model", values="balanced_accuracy")
    out = pd.DataFrame({"mean": wide.mean(), "sd": wide.std(), "min": wide.min(), "max": wide.max()})
    diff = wide.sub(wide[REFERENCE], axis=0)
    out["mean_diff_vs_reference"] = diff.mean()
    out["repeats_better_than_reference"] = (diff > 0).sum()
    out["n_repeats"] = len(wide)
    out.sort_values("mean", ascending=False).to_csv(C.RESULTS_DIR / "stability_summary.csv")
    print(out.round(3).to_string(), flush=True)
    figure(wide)


def figure(wide: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    pl.setup()
    order = wide.mean().sort_values().index
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(order) + 1.3))
    for i, m in enumerate(order):
        ax.scatter(wide[m], np.full(len(wide), i), s=26, color=pl.SCHEME_COLORS["donor"], alpha=0.45,
                   edgecolor="none", label="one 5-fold partition" if i == 0 else None)
        ax.scatter(wide[m].mean(), i, s=130, marker="|", color=pl.TEXT, linewidth=2.2, zorder=3,
                   label="mean" if i == 0 else None)
        ax.text(1.01, i, f"{wide[m].mean():.2f}", va="center", fontsize=8.5, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Per-tumour balanced accuracy on unseen patients")
    ax.set_title(f"Same data, {len(wide)} different patient partitions")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    pl.save(fig, "fig2b_split_stability")

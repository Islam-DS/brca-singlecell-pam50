"""Experiment 3: does the classifier survive a change of study?

Leave-one-cohort-out: train on seven studies, predict every tumour of the
eighth. Cohorts differ in chemistry (10x 3' v2/v3, 5'), dissociation protocol
and patient population, so this is a dataset-shift test, harder than unseen
patients from already-seen studies. The rank-based PAM50 representation is the
candidate for robustness because it ignores per-cell scale differences.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone

from .. import config as C
from .. import plotting as pl
from ..data import load
from ..evaluation import aggregate_patients, bootstrap_ci, cohort_split, patient_ids
from ..models import make_model

MODELS = [
    ("HVG-2000 + logistic", "hvg", "logreg", "expr"),
    ("HVG-2000 without PAM50 genes + logistic", "hvg_nopam", "logreg", "expr"),
    ("PAM50 genes + logistic", "pam50", "logreg", "expr"),
    ("PAM50 ranks + logistic", "pam50rank", "logreg", "expr"),
    ("Programme scores + logistic", "scores", "logreg", "scores"),
]


def run(quick: bool = False) -> None:
    co = load()
    obs = co.obs
    y = obs["label"].astype(str).to_numpy()
    models = MODELS[2:4] if quick else MODELS
    per_cohort, pooled = [], []
    all_pt = []

    for name, feats, learner, matrix in models:
        X = co.X if matrix == "expr" else co.scores.loc[obs.index].to_numpy(np.float32)
        P = np.zeros((len(obs), len(C.SUBTYPES)), dtype=np.float32)
        for cohort, tr, te in cohort_split(obs):
            m = clone(make_model(feats, learner, co.var)).fit(X[tr], y[tr])
            p = m.predict_proba(X[te])
            for j, c in enumerate(m.classes_):
                P[te, C.SUBTYPES.index(c)] = p[:, j]
        pt = aggregate_patients(P, obs)
        pt["model"] = name
        all_pt.append(pt)
        for cohort, g in pt.groupby("cohort"):
            per_cohort.append({"model": name, "cohort": cohort, "n_tumours": len(g),
                               "n_subtypes": g["label"].nunique(),
                               "accuracy": float((g["label"] == g["pred"]).mean())})
        b = bootstrap_ci(pt["label"], pt["pred"], n=300 if quick else 2000,
                         groups=patient_ids(pt.index))
        pooled.append({"model": name, "loco_patient_balanced_accuracy": b[0], "ci_low": b[1], "ci_high": b[2]})
        print(pooled[-1], flush=True)

    pooled = pd.DataFrame(pooled)
    per_cohort = pd.DataFrame(per_cohort)
    pooled.to_csv(C.RESULTS_DIR / "cohort_loco_pooled.csv", index=False)
    per_cohort.to_csv(C.RESULTS_DIR / "cohort_loco_per_cohort.csv", index=False)
    pd.concat(all_pt).to_csv(C.RESULTS_DIR / "cohort_loco_patient_predictions.csv")
    figure(pooled, per_cohort)


def figure(pooled: pd.DataFrame, per_cohort: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    pl.setup()
    bench_path = C.RESULTS_DIR / "stability_summary.csv"
    bench = pd.read_csv(bench_path).set_index("model") if bench_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1, 1.35]})

    ax = axes[0]
    models = pooled["model"].tolist()
    yy = np.arange(len(models))[::-1]
    for yi, (_, r) in zip(yy, pooled.iterrows()):
        ax.hlines(yi, r.ci_low, r.ci_high, color=pl.SCHEME_COLORS["cohort"], lw=2)
        ax.scatter(r.loco_patient_balanced_accuracy, yi, s=55, color=pl.SCHEME_COLORS["cohort"], zorder=3,
                   edgecolor="white", label="unseen cohort" if yi == yy[0] else None)
        if bench is not None and r.model in bench.index:
            v = bench.loc[r.model, "mean"]
            ax.scatter(v, yi + 0.22, s=36, facecolor="white", edgecolor=pl.SCHEME_COLORS["donor"], linewidth=1.5,
                       zorder=4, label="unseen patient, seen cohorts (mean of 10 partitions)" if yi == yy[0] else None)
    ax.axvline(0.25, color=pl.NEUTRAL, ls="--", lw=1)
    ax.set_yticks(yy, models)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Per-tumour balanced accuracy (95% CI)")
    ax.set_title("New study vs new patient")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=8)
    pl.panel_label(ax, "a")

    ax = axes[1]
    tab = per_cohort.pivot(index="model", columns="cohort", values="accuracy").loc[models]
    n = per_cohort.drop_duplicates("cohort").set_index("cohort")["n_tumours"]
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#84b9f3", "#2370cd", "#0e3d7e"])
    im = ax.imshow(tab.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.45 else pl.TEXT)
    ax.set_xticks(range(tab.shape[1]), [f"{c.rsplit('_', 1)[0].replace('_', ' ')}\n{c.rsplit('_', 1)[1]}\nn={n[c]}" for c in tab.columns],
                  fontsize=7.5)
    ax.set_yticks(range(tab.shape[0]), [])
    ax.grid(False)
    ax.set_title("Fraction of tumours correct in each held-out study (rows as in a)")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    pl.panel_label(ax, "b")

    fig.tight_layout(w_pad=2)
    pl.save(fig, "fig3_cross_cohort")

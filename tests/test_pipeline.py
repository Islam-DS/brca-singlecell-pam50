"""Fast tests on synthetic data: they guard the properties the conclusions depend on."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from scpam50 import config as C
from scpam50.evaluation import (aggregate_patients, assert_disjoint, cell_split, cohort_split,
                                donor_split, oof_proba)
from scpam50.experiments.audit import _permuted
from scpam50.experiments.heterogeneity import paired_tests
from scpam50.features import HVGSelector, WithinCellRank
from scpam50.models import SpearmanCentroid, make_model


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    donors = [f"d{i}" for i in range(24)]
    labels = {d: C.SUBTYPES[i % 4] for i, d in enumerate(donors)}
    cohorts = {d: f"c{i % 3}" for i, d in enumerate(donors)}
    rows = [(d, labels[d], cohorts[d]) for d in donors for _ in range(30)]
    obs = pd.DataFrame(rows, columns=["donor_id", "label", "cohort"])
    obs["label"] = pd.Categorical(obs["label"], categories=C.SUBTYPES)
    signal = np.zeros((len(obs), 40))
    signal[np.arange(len(obs)), obs["label"].cat.codes.to_numpy() * 5] = 3.0
    X = sp.csr_matrix(np.log1p(rng.poisson(1.0, (len(obs), 40)) + signal))
    var = pd.DataFrame({"symbol": [C.PAM50_GENES[i] for i in range(40)]})
    return X, obs, var


def test_donor_split_never_shares_a_tumour(toy):
    _, obs, _ = toy
    for tr, te in donor_split(obs):
        assert_disjoint(obs, tr, te)
        assert set(obs.label.iloc[te]) == set(C.SUBTYPES)


def test_samples_of_one_patient_share_a_fold(toy):
    _, obs, _ = toy
    a, b = "pal_Patient 0029-7C", "pal_Patient 0029-9C"
    obs = obs.assign(donor_id=obs["donor_id"].replace({"d0": a, "d4": b}))
    for tr, te in donor_split(obs):
        assert len({a, b} & set(obs.donor_id.iloc[te])) in (0, 2)
    with pytest.raises(AssertionError):
        assert_disjoint(obs, np.flatnonzero(obs.donor_id == a), np.flatnonzero(obs.donor_id == b))


def test_cell_split_does_share_tumours(toy):
    _, obs, _ = toy
    tr, te = next(iter(cell_split(obs)))
    with pytest.raises(AssertionError):
        assert_disjoint(obs, tr, te)


def test_cohort_split_holds_out_whole_cohorts(toy):
    _, obs, _ = toy
    for c, tr, te in cohort_split(obs):
        assert set(obs.cohort.iloc[te]) == {c}
        assert c not in set(obs.cohort.iloc[tr])


def test_permutation_keeps_one_label_per_tumour(toy):
    _, obs, _ = toy
    p = _permuted(obs, np.random.default_rng(1))
    assert (p.groupby("donor_id", observed=True)["label"].nunique() == 1).all()
    assert sorted(p.groupby("donor_id")["label"].first()) == sorted(obs.groupby("donor_id")["label"].first())


def test_hvg_selector_keeps_forced_genes_and_size():
    X = sp.csr_matrix(np.random.default_rng(0).gamma(1.0, 1.0, (200, 100)))
    sel = HVGSelector(n_top=10, force=[0, 1]).fit(X)
    assert {0, 1} <= set(sel.support_)
    assert 10 <= len(sel.support_) <= 12
    assert sel.transform(X).shape == (200, len(sel.support_))


def test_hvg_selector_never_picks_excluded_genes():
    X = sp.csr_matrix(np.random.default_rng(0).gamma(1.0, 1.0, (200, 100)))
    best = HVGSelector(n_top=10).fit(X).support_
    assert not set(best) & set(HVGSelector(n_top=10, exclude=best).fit(X).support_)


def test_within_cell_rank_is_scale_invariant():
    X = np.random.default_rng(0).gamma(1.0, 1.0, (5, 30))
    scaled = X * np.array([[1.0], [3.0], [0.2], [10.0], [7.0]])
    np.testing.assert_allclose(WithinCellRank().transform(X), WithinCellRank().transform(scaled))


def test_patient_aggregation_uses_mean_log_probability():
    obs = pd.DataFrame({"donor_id": ["a"] * 3, "label": ["LumA"] * 3, "cohort": ["c"] * 3})
    P = np.array([[0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.7, 0.1], [0.7, 0.1, 0.1, 0.1]])
    pt = aggregate_patients(P, obs)
    assert pt.loc["a", "pred"] == "LumA"
    assert pt.loc["a", "frac_LumA"] == pytest.approx(2 / 3)


def test_models_learn_planted_signal_on_unseen_tumours(toy):
    X, obs, var = toy
    for features, learner in [("pam50", "logreg"), ("pam50", "centroid"), ("pam50rank", "logreg")]:
        P, _ = oof_proba(make_model(features, learner, var), X, obs, donor_split(obs))
        acc = (np.asarray(C.SUBTYPES)[P.argmax(1)] == obs.label.astype(str).to_numpy()).mean()
        assert acc > 0.8, (features, learner, acc)


def test_spearman_centroid_probabilities_sum_to_one():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 10)), np.repeat(["a", "b"], 20)
    p = SpearmanCentroid().fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p.sum(1), 1.0)


def test_centroids_are_empty_on_sparse_single_cells():
    """Why the centroid rule is applied to pseudobulk only."""
    rng = np.random.default_rng(0)
    y = np.repeat(C.SUBTYPES, 200)
    up = np.arange(40) % 4 == np.arange(4).repeat(200)[:, None]
    X = np.log1p(rng.poisson(np.where(up, 0.45, 0.1))).astype(float)
    np.testing.assert_allclose(SpearmanCentroid().fit(X, y).centroids_.std(axis=1), 0)

    tumour = np.arange(len(y)) // 20
    bulk = np.stack([X[tumour == t].mean(0) for t in np.unique(tumour)])
    m = SpearmanCentroid().fit(bulk[::2], y[::20][::2])
    assert (m.predict(bulk[1::2]) == y[::20][1::2]).mean() > 0.9


def test_missing_scores_do_not_break_multiple_testing():
    v = np.arange(1.0, 11.0)
    out = paired_tests({("LumA", "LumB", "ok"): v, ("LumA", "LumB", "some_missing"): np.r_[v, np.nan],
                        ("LumA", "LumB", "all_missing"): np.full(10, np.nan)})
    assert list(out.programme) == ["ok", "some_missing"]
    assert out.n_tumours.tolist() == [10, 10]
    assert out[["p", "q"]].notna().all().all() and (out.q < 0.05).all()

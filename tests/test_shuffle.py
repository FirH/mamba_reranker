"""Tests for the shuffled-label control (docs/shuffled_label_experiment.md §3).

The control's entire value rests on it being identical to the real probe *except* the labels,
so these tests pin the ways it could silently stop being identical:

  * ``test_shuffle_preserves_label_multiset`` / ``test_shuffle_preserves_pair_count`` — the
    within-query permutation must not change per-query base rate or pair count, or the control
    would be easier/harder to beat for a reason unrelated to decodability.
  * ``test_shuffle_leaves_features_untouched`` — features (hence the train-fit scaler) must be
    bit-identical between conditions.
  * ``test_shuffle_is_within_query_not_global`` — a global permutation is the wrong null.
  * ``test_shuffled_control_identity_matches_cross_validate`` — the load-bearing one. The
    driver re-implements ``cross_validate``'s outer loop (it must, to keep true labels on the
    held-out fold), so this asserts the re-implementation is bit-for-bit ``cross_validate``
    under the identity permutation. Without it the two can drift and the control stops being
    a control.
  * ``test_heldout_labels_are_true_labels`` — the shuffle reaches training folds ONLY.
"""

from __future__ import annotations

import numpy as np
import pytest

from probe.cv import cross_validate, query_level_folds
from probe.linear_probe import QueryData, build_pairs
from probe.shuffle import shuffle_labels_within_query, shuffle_query_map
from scripts.run_shuffled_label_control import cross_validate_condition

SEED = 0
D_MODEL = 8


def _synthetic_queries(n_queries: int = 12, n_docs: int = 6, seed: int = SEED):
    """Small synthetic {qid: QueryData} with graded labels and a weak linear signal."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=D_MODEL).astype(np.float32)
    queries: dict[str, QueryData] = {}
    for i in range(n_queries):
        X = rng.normal(size=(n_docs, D_MODEL)).astype(np.float32)
        # Graded labels correlated with a linear direction, so pairs exist and training moves.
        labels = np.clip(np.round((X @ w) / 2.0 + 1).astype(int), 0, 3)
        if labels.max() == labels.min():  # guarantee at least one pair
            labels[0] = labels.min() + 1
        queries[f"q{i}"] = QueryData(f"q{i}", [f"d{i}_{j}" for j in range(n_docs)], X, labels)
    return queries


# ---------------------------------------------------------------------------
# Permutation semantics (§3 shuffle semantics)
# ---------------------------------------------------------------------------


def test_shuffle_preserves_label_multiset():
    """Within-query permutation keeps each query's label multiset — base rate is preserved."""
    queries = _synthetic_queries()
    shuffled = shuffle_query_map(queries, seed=1)
    for qid, q in queries.items():
        assert sorted(shuffled[qid].labels.tolist()) == sorted(q.labels.tolist())


def test_shuffle_preserves_pair_count():
    """Pair count out of build_pairs is identical — the control trains on the same pair budget."""
    queries = _synthetic_queries()
    shuffled = shuffle_query_map(queries, seed=1)
    for qid, q in queries.items():
        assert build_pairs(shuffled[qid].labels).shape == build_pairs(q.labels).shape


def test_shuffle_leaves_features_untouched():
    """Features/doc_ids/qid are unchanged, so the train-fit scaler is identical by construction."""
    queries = _synthetic_queries()
    shuffled = shuffle_query_map(queries, seed=1)
    for qid, q in queries.items():
        np.testing.assert_array_equal(shuffled[qid].features, q.features)
        assert shuffled[qid].doc_ids == q.doc_ids
        assert shuffled[qid].qid == q.qid


def test_shuffle_does_not_mutate_input():
    """The true-label map must survive the shuffle — held-out folds still need it."""
    queries = _synthetic_queries()
    before = {qid: q.labels.copy() for qid, q in queries.items()}
    shuffle_query_map(queries, seed=1)
    for qid, q in queries.items():
        np.testing.assert_array_equal(q.labels, before[qid])


def test_shuffle_is_within_query_not_global():
    """Labels stay inside their query — a global permutation would break base rates (§3)."""
    # Distinct label ranges per query: if any label crossed queries, the multiset check fails.
    queries = {
        "a": QueryData("a", ["d0", "d1", "d2"], np.zeros((3, D_MODEL), np.float32),
                       np.array([0, 0, 1])),
        "b": QueryData("b", ["e0", "e1", "e2"], np.zeros((3, D_MODEL), np.float32),
                       np.array([2, 3, 3])),
    }
    shuffled = shuffle_query_map(queries, seed=3)
    assert sorted(shuffled["a"].labels.tolist()) == [0, 0, 1]
    assert sorted(shuffled["b"].labels.tolist()) == [2, 3, 3]


def test_shuffle_seed_is_deterministic_and_order_independent():
    """A seed defines one permutation regardless of dict insertion (cache glob) order."""
    queries = _synthetic_queries()
    reversed_order = {qid: queries[qid] for qid in reversed(list(queries))}
    a = shuffle_query_map(queries, seed=7)
    b = shuffle_query_map(reversed_order, seed=7)
    for qid in queries:
        np.testing.assert_array_equal(a[qid].labels, b[qid].labels)


def test_different_seeds_give_different_permutations():
    """N≥5 seeds must actually sample the null, not repeat one draw."""
    queries = _synthetic_queries(n_queries=8, n_docs=10)
    a = shuffle_query_map(queries, seed=0)
    b = shuffle_query_map(queries, seed=1)
    assert any(not np.array_equal(a[qid].labels, b[qid].labels) for qid in queries)


def test_shuffle_actually_permutes():
    """Sanity: the permutation is not the identity on a set this size."""
    queries = _synthetic_queries(n_queries=8, n_docs=10)
    shuffled = shuffle_query_map(queries, seed=2)
    assert any(not np.array_equal(shuffled[qid].labels, queries[qid].labels) for qid in queries)


def test_shuffle_labels_within_query_uses_supplied_rng():
    """The primitive draws from the caller's rng, so seed bookkeeping stays with the driver."""
    q = _synthetic_queries(n_queries=1, n_docs=10)["q0"]
    a = shuffle_labels_within_query(q, np.random.default_rng(5))
    b = shuffle_labels_within_query(q, np.random.default_rng(5))
    np.testing.assert_array_equal(a.labels, b.labels)


# ---------------------------------------------------------------------------
# The control loop is cross_validate (§3 "identical in every respect except the labels")
# ---------------------------------------------------------------------------


def test_shuffled_control_identity_matches_cross_validate():
    """With no shuffle, the control's loop reproduces ``cross_validate`` bit-for-bit.

    The driver cannot call ``cross_validate`` (it would shuffle the held-out loss labels too),
    so this is what stops the re-implementation from drifting away from the real probe's
    training/selection/metric path.
    """
    queries = _synthetic_queries()
    qids = list(queries.keys())
    folds = query_level_folds(qids, 3, seed=SEED)

    reference = cross_validate(
        queries, layer=7, n_folds=3, inner_folds=2, epochs=20, seed=SEED, outer_folds=folds
    )
    mine = cross_validate_condition(
        queries, queries, 7, folds, train_labels=None, inner_folds=2, epochs=20, seed=SEED
    )

    assert len(mine) == len(reference.folds)
    for got, want in zip(mine, reference.folds):
        assert got.test_qids == want.test_qids
        assert got.l2_selected == want.l2_selected
        assert got.inner_loss_by_l2 == want.inner_loss_by_l2
        assert got.train_loss == want.train_loss
        assert got.heldout_loss == want.heldout_loss
        assert got.heldout_scores.keys() == want.heldout_scores.keys()
        for qid, scores in got.heldout_scores.items():
            assert scores == want.heldout_scores[qid]


def test_heldout_labels_are_true_labels(monkeypatch):
    """The shuffle reaches training folds ONLY — held-out loss is scored on true labels (§3).

    Captures the QueryData lists ``heldout_pairwise_loss`` is called with, and asserts the
    held-out call carries labels identical to the true-label map even though training used the
    permuted one.
    """
    import scripts.run_shuffled_label_control as mod

    queries = _synthetic_queries()
    folds = query_level_folds(list(queries.keys()), 3, seed=SEED)
    shuffled = shuffle_query_map(queries, seed=1)

    seen: list[list[QueryData]] = []
    real = mod.heldout_pairwise_loss

    def spy(probe, qs):
        seen.append(list(qs))
        return real(probe, qs)

    monkeypatch.setattr(mod, "heldout_pairwise_loss", spy)
    mod.cross_validate_condition(
        queries, queries, 7, folds, train_labels=shuffled, inner_folds=2, epochs=20, seed=SEED
    )

    # Calls alternate (train_loss, heldout_loss) per fold; the odd ones are the held-out set.
    heldout_calls = seen[1::2]
    assert len(heldout_calls) == len(folds)
    for qs in heldout_calls:
        for q in qs:
            np.testing.assert_array_equal(q.labels, queries[q.qid].labels)


def test_shuffled_condition_trains_on_permuted_labels(monkeypatch):
    """Complement of the above: the *training* fold really does receive permuted labels."""
    import scripts.run_shuffled_label_control as mod

    queries = _synthetic_queries()
    folds = query_level_folds(list(queries.keys()), 3, seed=SEED)
    shuffled = shuffle_query_map(queries, seed=1)

    seen: list[list[QueryData]] = []
    real = mod.train_probe

    def spy(train, **kw):
        seen.append(list(train))
        return real(train, **kw)

    monkeypatch.setattr(mod, "train_probe", spy)
    mod.cross_validate_condition(
        queries, queries, 7, folds, train_labels=shuffled, inner_folds=2, epochs=20, seed=SEED
    )

    assert seen, "train_probe was never called"
    for train in seen:
        for q in train:
            np.testing.assert_array_equal(q.labels, shuffled[q.qid].labels)


def test_shuffled_condition_changes_nothing_when_labels_are_constant():
    """A query whose labels are all equal has no pair; permuting it is a no-op (regression)."""
    q = QueryData("a", ["d0", "d1"], np.zeros((2, D_MODEL), np.float32), np.array([1, 1]))
    out = shuffle_labels_within_query(q, np.random.default_rng(0))
    np.testing.assert_array_equal(out.labels, q.labels)
    assert build_pairs(out.labels).shape[0] == 0


# ---------------------------------------------------------------------------
# Summary aggregation (§4 output schema)
# ---------------------------------------------------------------------------


def test_summary_spread_is_across_seeds_not_pooled_folds():
    """Shuffled spread must be seed-to-seed (aggregate within seed first), per §4."""
    from scripts.run_shuffled_label_control import SHUFFLED, TRUE, DatasetSpec, summarize

    def row(cond, seed, fold, metric):
        return {"condition": cond, "layer": 7, "fold": fold, "train_pairwise_loss": 0.1,
                "heldout_pairwise_loss": 0.5, "heldout_metric": metric, "l2_selected": 1.0,
                "seed": seed}

    # Two seeds, each with high within-seed fold variance but identical seed means (0.5).
    rows = [row(TRUE, 0, 0, 0.9), row(TRUE, 0, 1, 0.9)]
    rows += [row(SHUFFLED, 0, 0, 0.0), row(SHUFFLED, 0, 1, 1.0)]
    rows += [row(SHUFFLED, 1, 0, 1.0), row(SHUFFLED, 1, 1, 0.0)]

    spec = DatasetSpec("t", "mrr10", {}, "t")
    out = summarize(rows, [7], spec, [0, 1])["7"]
    assert out["shuffled"]["heldout_metric_mean"] == pytest.approx(0.5)
    # Pooled fold variance would be 0.5; the seed-to-seed spread is 0.
    assert out["shuffled"]["heldout_metric_sd"] == pytest.approx(0.0)
    assert out["separation"]["heldout_metric_true_minus_shuffled"] == pytest.approx(0.4)

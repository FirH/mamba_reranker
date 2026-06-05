"""Unit tests for Reciprocal Rank Fusion (Cormack et al. 2009)."""

from __future__ import annotations

import pytest

from mamba_reranker.rrf import ReciprocalRankFusion


def test_default_k_is_60():
    assert ReciprocalRankFusion().k == 60


def test_non_positive_k_rejected():
    with pytest.raises(ValueError):
        ReciprocalRankFusion(k=0)


def test_fuse_formula_single_ranker():
    rrf = ReciprocalRankFusion(k=60)
    scores = rrf.fuse({"rank_delta": {"a": 1, "b": 2, "c": 3}})
    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62)
    assert scores["c"] == pytest.approx(1 / 63)


def test_fuse_sums_across_rankers():
    rrf = ReciprocalRankFusion(k=60)
    rankings = {
        "rank_delta": {"a": 1, "b": 2},
        "rank_B": {"a": 3, "b": 1},
        "rank_C": {"a": 2, "b": 2},
    }
    scores = rrf.fuse(rankings)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 63 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61 + 1 / 62)


def test_rank_orders_by_descending_score():
    rrf = ReciprocalRankFusion(k=60)
    rankings = {
        "rank_delta": {"a": 3, "b": 1, "c": 2},
        "rank_B": {"a": 3, "b": 1, "c": 2},
    }
    ranked = rrf.rank(rankings)
    assert [doc for doc, _ in ranked] == ["b", "c", "a"]


def test_rank_tie_break_is_deterministic_by_doc_id():
    rrf = ReciprocalRankFusion(k=60)
    # a and b have symmetric ranks -> identical RRF score -> tie broken by doc_id.
    rankings = {"rank_delta": {"a": 1, "b": 2}, "rank_B": {"a": 2, "b": 1}}
    ranked = rrf.rank(rankings)
    assert ranked[0][0] == "a"
    assert ranked[0][1] == pytest.approx(ranked[1][1])


def test_missing_doc_in_one_ranker_contributes_nothing_there():
    rrf = ReciprocalRankFusion(k=60)
    rankings = {"rank_delta": {"a": 1}, "rank_B": {"a": 2, "b": 1}}
    scores = rrf.fuse(rankings)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 61)

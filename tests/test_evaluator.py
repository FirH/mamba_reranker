"""Integration tests: Evaluator output matches an independent manual calculation."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pytrec_eval")

from mamba_reranker.evaluator import Evaluator  # noqa: E402


def _ranking_from_run(run_q: dict[str, float]) -> list[str]:
    return [doc for doc, _ in sorted(run_q.items(), key=lambda kv: (-kv[1], kv[0]))]


def manual_ndcg(qrels_q: dict[str, int], ranking: list[str], k: int) -> float:
    dcg = sum(
        qrels_q.get(doc, 0) / math.log2(rank + 1) for rank, doc in enumerate(ranking[:k], start=1)
    )
    ideal = sorted(qrels_q.values(), reverse=True)
    idcg = sum(rel / math.log2(rank + 1) for rank, rel in enumerate(ideal[:k], start=1))
    return dcg / idcg if idcg > 0 else 0.0


def manual_mrr(qrels_q: dict[str, int], ranking: list[str], k: int, thresh: int = 1) -> float:
    for rank, doc in enumerate(ranking[:k], start=1):
        if qrels_q.get(doc, 0) >= thresh:
            return 1.0 / rank
    return 0.0


QRELS = {
    "q1": {"d1": 3, "d2": 2, "d3": 0, "d4": 1},
    "q2": {"a": 1, "b": 0, "c": 0},
}
RUN = {
    "q1": {"d1": 0.9, "d2": 0.4, "d3": 0.8, "d4": 0.2},
    "q2": {"a": 0.1, "b": 0.5, "c": 0.3},
}


def test_ndcg_matches_manual():
    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))
    results = evaluator.evaluate(QRELS, RUN)
    expected = sum(manual_ndcg(QRELS[q], _ranking_from_run(RUN[q]), 10) for q in QRELS) / len(QRELS)
    assert results["NDCG@10"] == pytest.approx(expected, abs=1e-6)


def test_mrr_matches_manual():
    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))
    results = evaluator.evaluate(QRELS, RUN)
    expected = sum(manual_mrr(QRELS[q], _ranking_from_run(RUN[q]), 10) for q in QRELS) / len(QRELS)
    assert results["MRR@10"] == pytest.approx(expected, abs=1e-6)


def test_mrr_cutoff_truncates():
    # q2 best-by-score order is b(0.5) > c(0.3) > a(0.1); only 'a' is relevant at rank 3.
    evaluator = Evaluator(mrr_cutoffs=(2,), ndcg_cutoffs=(10,))
    results = evaluator.evaluate({"q2": QRELS["q2"]}, {"q2": RUN["q2"]})
    # With cutoff 2, the relevant doc at rank 3 is excluded -> MRR@2 = 0.
    assert results["MRR@2"] == pytest.approx(0.0)


def test_empty_run_returns_zeros():
    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))
    results = evaluator.evaluate(QRELS, {})
    assert results["MRR@10"] == 0.0
    assert results["NDCG@10"] == 0.0

"""Unit tests for document-span pooling, score splitting, and per-matrix ranking."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from mamba_reranker.extractor import pool_document_span, split_x_proj  # noqa: E402
from mamba_reranker.scorer import CandidateScore, DocumentScorer, PerMatrixRanker  # noqa: E402


def test_split_x_proj_shapes_and_softplus_positive():
    torch.manual_seed(42)
    dt_rank, d_state, seq_len = 4, 16, 7
    x_proj_out = torch.randn(1, seq_len, dt_rank + 2 * d_state)
    delta, b_t, c_t = split_x_proj(x_proj_out, dt_rank, d_state)
    assert delta.shape == (1, seq_len, dt_rank)
    assert b_t.shape == (1, seq_len, d_state)
    assert c_t.shape == (1, seq_len, d_state)
    assert torch.all(delta >= 0)  # softplus output is non-negative


def test_pool_document_span_excludes_query_tokens():
    dt_rank, d_state, seq_len = 4, 16, 8
    delta = torch.zeros(1, seq_len, dt_rank)
    b_t = torch.zeros(1, seq_len, d_state)
    c_t = torch.zeros(1, seq_len, d_state)
    # Put nonzero signal in query span [0:3]; document span starts after sep_pos=3.
    delta[:, :3, :] = 99.0
    b_t[:, :3, :] = 99.0
    c_t[:, :3, :] = 99.0
    score_delta, score_b, score_c = pool_document_span(delta, b_t, c_t, sep_pos=3)
    # Document tokens [4:8] are all zero -> scores must be zero (query excluded).
    assert score_delta == pytest.approx(0.0)
    assert score_b == pytest.approx(0.0)
    assert score_c == pytest.approx(0.0)


def test_pool_document_span_computes_mean_and_norm():
    dt_rank, d_state, seq_len = 2, 3, 4
    delta = torch.ones(1, seq_len, dt_rank) * 2.0
    b_t = torch.ones(1, seq_len, d_state)  # mean-pooled -> ones(3) -> norm sqrt(3)
    c_t = torch.ones(1, seq_len, d_state) * 2.0  # norm of [2,2,2] = 2*sqrt(3)
    score_delta, score_b, score_c = pool_document_span(delta, b_t, c_t, sep_pos=0)
    assert score_delta == pytest.approx(2.0)
    assert score_b == pytest.approx(3.0**0.5)
    assert score_c == pytest.approx(2.0 * 3.0**0.5)


def test_pool_document_span_empty_span_falls_back_to_last_token():
    delta = torch.ones(1, 4, 2)
    b_t = torch.ones(1, 4, 3)
    c_t = torch.ones(1, 4, 3)
    # sep at the final position -> document span empty -> fall back to last token.
    score_delta, score_b, score_c = pool_document_span(delta, b_t, c_t, sep_pos=3)
    assert score_delta == pytest.approx(1.0)


def test_per_matrix_ranker_descending_with_tie_break():
    ranker = PerMatrixRanker()
    ranks = ranker.rank_by({"a": 0.5, "b": 0.9, "c": 0.5})
    assert ranks["b"] == 1
    # a and c tie on score 0.5 -> tie broken by ascending doc_id (a before c).
    assert ranks["a"] == 2
    assert ranks["c"] == 3


def test_rank_all_produces_three_rankings():
    ranker = PerMatrixRanker()
    scores = [
        CandidateScore("a", score_delta=0.1, score_B=0.9, score_C=0.5),
        CandidateScore("b", score_delta=0.9, score_B=0.1, score_C=0.5),
    ]
    rankings = ranker.rank_all(scores)
    assert set(rankings) == {"rank_delta", "rank_B", "rank_C"}
    assert rankings["rank_delta"]["b"] == 1
    assert rankings["rank_B"]["a"] == 1


class _FakeExtractor:
    """Stand-in extractor returning fixed per-matrix scores (no model needed)."""

    batch_size = 1

    def score_batch(self, query: str, documents: list[str]) -> list[dict[str, float]]:
        return [{"delta": float(len(doc)), "B": 1.0, "C": 2.0} for doc in documents]


def test_document_scorer_wires_scores_to_candidates():
    scorer = DocumentScorer(_FakeExtractor())
    candidates = [("d1", "short"), ("d2", "a longer document body")]
    results = scorer.score_candidates("q", candidates)
    assert [r.doc_id for r in results] == ["d1", "d2"]
    assert results[0].score_delta == float(len("short"))
    assert results[1].score_B == 1.0
    assert results[1].score_C == 2.0

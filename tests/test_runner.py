"""Tests for ScoringRunner: vectorized path vs loop oracle, and per-query isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mamba_reranker.runner import ScoringRunner

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "trec-dl-19"
ORACLE_QUERIES = ["19335", "855410", "104861"]

_BASE_CFG = {
    "config_id": "test_delta_C",
    "matrices": ["delta", "C"],
    "reduce": {"delta": "mean", "B": "l2norm", "C": "l2norm"},
    "normalize": "identity",
    "aggregate": "arithmetic_mean",
    "layers": [16, 24, 32],
    "rrf_k": 60,
}


@pytest.fixture(scope="module")
def runner():
    return ScoringRunner(_BASE_CFG, CACHE_DIR)


@pytest.mark.skipif(not CACHE_DIR.exists(), reason="TREC DL-19 cache not present")
@pytest.mark.parametrize("query_id", ORACLE_QUERIES)
def test_vectorized_matches_loop(runner, query_id):
    vec = runner._score_query_vectorized(query_id)
    loop = runner._score_query_loop(query_id)
    assert set(vec) == set(loop), "doc_id sets differ"
    for doc_id in vec:
        assert abs(vec[doc_id] - loop[doc_id]) < 1e-9, (
            f"score mismatch for {doc_id}: vectorized={vec[doc_id]}, loop={loop[doc_id]}"
        )


@pytest.mark.skipif(not CACHE_DIR.exists(), reason="TREC DL-19 cache not present")
def test_normalize_sees_only_one_query(tmp_path):
    """Permuting a different query's cache file must not change a given query's scores."""
    import shutil

    # Copy two query caches into an isolated tmp dir
    q_a, q_b = ORACLE_QUERIES[0], ORACLE_QUERIES[1]
    for qid in (q_a, q_b):
        shutil.copy(CACHE_DIR / f"{qid}.npz", tmp_path / f"{qid}.npz")

    runner_a = ScoringRunner(_BASE_CFG, tmp_path)
    scores_before = runner_a._score_query_vectorized(q_a)

    # Overwrite q_b's cache with q_a's data (simulate a different pool for q_b)
    shutil.copy(CACHE_DIR / f"{q_a}.npz", tmp_path / f"{q_b}.npz")

    scores_after = runner_a._score_query_vectorized(q_a)

    assert scores_before == scores_after, (
        "q_a scores changed after replacing q_b's cache — normalization leaked across queries"
    )

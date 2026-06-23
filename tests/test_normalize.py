"""Unit tests for the three normalize_layers implementations."""

from __future__ import annotations

import numpy as np
import pytest

from mamba_reranker.runner import normalize_layers


def _make_scores(n_docs=20, n_layers=3, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.exponential(scale=1.0, size=(n_docs, n_layers)).astype(np.float32)


# ---------------------------------------------------------------------------
# identity (regression guard)
# ---------------------------------------------------------------------------

def test_identity_is_noop():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "identity"})
    np.testing.assert_array_equal(out, s)


# ---------------------------------------------------------------------------
# log
# ---------------------------------------------------------------------------

def test_log_output_finite():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "log"}, matrix="C")
    assert np.all(np.isfinite(out))


def test_log_skips_delta_by_default():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "log"}, matrix="delta")
    np.testing.assert_array_equal(out, s)


def test_log_applies_to_delta_when_configured():
    s = _make_scores()
    cfg = {"normalize": "log", "log_matrices": ["delta", "B", "C"]}
    out = normalize_layers(s, cfg, matrix="delta")
    assert not np.array_equal(out, s)


def test_log_eps_is_per_layer():
    # Two layers with very different scales; log should shift each independently.
    s = np.ones((10, 2), dtype=np.float32)
    s[:, 0] *= 1e-3   # tiny scale
    s[:, 1] *= 1e3    # large scale
    out = normalize_layers(s, {"normalize": "log"}, matrix="B")
    assert np.all(np.isfinite(out))
    # Values in both layers should be distinct (not collapsed to same number)
    assert not np.allclose(out[:, 0], out[:, 1])


def test_log_monotone():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "log"}, matrix="B")
    # log is monotone: relative ordering within each layer must be preserved
    for j in range(s.shape[1]):
        np.testing.assert_array_equal(np.argsort(s[:, j]), np.argsort(out[:, j]))


# ---------------------------------------------------------------------------
# rank_perquery
# ---------------------------------------------------------------------------

def test_rank_range():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "rank_perquery"})
    assert out.min() >= 0.0 - 1e-6
    assert out.max() <= 1.0 + 1e-6


def test_rank_monotone():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "rank_perquery"})
    for j in range(s.shape[1]):
        np.testing.assert_array_equal(np.argsort(s[:, j]), np.argsort(out[:, j]))


def test_rank_no_matrix_dependency():
    # rank_perquery is matrix-agnostic
    s = _make_scores()
    for m in ("delta", "B", "C", ""):
        out = normalize_layers(s, {"normalize": "rank_perquery"}, matrix=m)
        np.testing.assert_array_equal(
            out, normalize_layers(s, {"normalize": "rank_perquery"})
        )


# ---------------------------------------------------------------------------
# zscore_perquery
# ---------------------------------------------------------------------------

def test_zscore_output_finite():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "zscore_perquery"}, matrix="B")
    assert np.all(np.isfinite(out))


def test_zscore_near_zero_mean_per_layer():
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "zscore_perquery"}, matrix="delta")
    means = out.mean(axis=0)
    np.testing.assert_allclose(means, 0.0, atol=1e-5)


def test_zscore_near_unit_std_per_layer():
    s = _make_scores(n_docs=100)
    out = normalize_layers(s, {"normalize": "zscore_perquery"}, matrix="delta")
    stds = out.std(axis=0, ddof=1)
    np.testing.assert_allclose(stds, 1.0, atol=1e-4)


def test_zscore_constant_layer_zeroed():
    s = _make_scores()
    s[:, 1] = 5.0  # constant layer
    out = normalize_layers(s, {"normalize": "zscore_perquery"}, matrix="delta")
    np.testing.assert_array_equal(out[:, 1], 0.0)


def test_zscore_monotone_for_delta():
    # z-score preserves ordering for delta (no log pre-transform)
    s = _make_scores()
    out = normalize_layers(s, {"normalize": "zscore_perquery"}, matrix="delta")
    for j in range(s.shape[1]):
        np.testing.assert_array_equal(np.argsort(s[:, j]), np.argsort(out[:, j]))


# ---------------------------------------------------------------------------
# per-query isolation: permuting another query's data must not change scores
# ---------------------------------------------------------------------------

def test_per_query_isolation_all_normalizers():
    rng = np.random.default_rng(99)
    s_a = rng.exponential(size=(50, 4)).astype(np.float32)
    s_b = rng.exponential(size=(50, 4)).astype(np.float32)

    for fn in ("log", "rank_perquery", "zscore_perquery"):
        cfg = {"normalize": fn}
        out_a_before = normalize_layers(s_a.copy(), cfg, matrix="C")
        # "Score" query b (simulates running b's pool through the normalizer)
        normalize_layers(s_b.copy(), cfg, matrix="C")
        out_a_after = normalize_layers(s_a.copy(), cfg, matrix="C")
        np.testing.assert_array_equal(
            out_a_before, out_a_after,
            err_msg=f"normalizer={fn!r} leaked state across queries",
        )

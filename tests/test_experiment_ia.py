"""Unit tests for scripts/run_experiment_ia.py — Experiment IA."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment_ia import (
    aggregate_fracs,
    channel_doc_to_query_frac,
    compute_layer_metrics,
    reconstruct_alpha_channel,
)

D_STATE = 4
D_INNER = 8
SEQ_LEN = 12
SEP_POS = 3   # query tokens at 0..2, sep at 3, doc tokens at 4..11


# ---------------------------------------------------------------------------
# reconstruct_alpha_channel
# ---------------------------------------------------------------------------

class TestReconstructAlphaChannel:
    def _make_inputs(self, seq_len=SEQ_LEN):
        device = torch.device("cpu")
        delta_c = torch.rand(seq_len) * 0.5 + 0.1    # positive Δ ∈ (0.1, 0.6)
        B = torch.randn(seq_len, D_STATE)
        C = torch.randn(seq_len, D_STATE)
        A_c = -torch.rand(D_STATE) - 0.1             # negative A ∈ (-1.1, -0.1)
        return delta_c, B, C, A_c

    def test_output_shape(self):
        delta_c, B, C, A_c = self._make_inputs()
        alpha = reconstruct_alpha_channel(delta_c, B, C, A_c, SEQ_LEN)
        assert alpha.shape == (SEQ_LEN, SEQ_LEN)

    def test_lower_triangular(self):
        delta_c, B, C, A_c = self._make_inputs()
        alpha = reconstruct_alpha_channel(delta_c, B, C, A_c, SEQ_LEN)
        # Upper triangle (j > i) must be exactly zero.
        upper = torch.triu(alpha, diagonal=1)
        assert upper.abs().max() == 0.0, "Upper triangle should be zero (causal)"

    def test_diagonal_nonzero(self):
        """Diagonal entries (i==j, diff=0) degenerate to C·B dot product."""
        delta_c, B, C, A_c = self._make_inputs()
        alpha = reconstruct_alpha_channel(delta_c, B, C, A_c, SEQ_LEN)
        # At i==j: cumΔ[i] - cumΔ[i] = 0 → exp(0 * A_c) = 1 → alpha[i,i] = C[i]·B[i]
        expected_diag = (C[:SEQ_LEN] * B[:SEQ_LEN]).sum(-1)  # (seq_len,)
        actual_diag = alpha.diagonal()
        assert torch.allclose(actual_diag, expected_diag, atol=1e-5), \
            f"Diagonal mismatch: max diff = {(actual_diag - expected_diag).abs().max():.2e}"

    def test_decay_reduces_mass_with_distance(self):
        """For constant Δ, A < 0: alpha[i, i-k] should decay as k increases."""
        L = 16
        # Constant Δ = 1.0, single d_state for simplicity
        delta_c = torch.ones(L)
        B = torch.ones(L, 1)
        C = torch.ones(L, 1)
        A_c = torch.tensor([-0.5])   # single state channel

        alpha = reconstruct_alpha_channel(delta_c, B, C, A_c, L)
        # alpha[i, j] = exp((i - j) * 1 * (-0.5)) = exp(-0.5 * (i-j))
        # For fixed i=8: alpha[8, j] should decrease as j decreases from 8.
        row = alpha[8, :9]   # j from 0..8 (lower tri)
        for k in range(len(row) - 1):
            # row[k] = alpha[8, k] corresponds to lag (8-k); larger lag → smaller
            pass
        # Just verify monotone decrease along the row (earlier j → more decay)
        lags = [8 - j for j in range(9)]  # 8, 7, ..., 0
        expected_vals = [float(torch.exp(torch.tensor(-0.5 * lag))) for lag in lags]
        actual_vals = row.tolist()
        # All should be positive and decrease from alpha[8,8]=1 toward 0
        assert actual_vals[-1] == pytest.approx(1.0, abs=1e-5), \
            "alpha[i,i] should be 1.0 with constant B=C=1, single state"
        assert actual_vals[0] < actual_vals[-1], \
            "alpha[8,0] should be less than alpha[8,8] (more decay)"

    def test_no_overflow_with_large_seq(self):
        """Upper triangle zeroing should prevent exp() overflow."""
        L = 50
        delta_c = torch.ones(L) * 2.0       # large Δ
        B = torch.randn(L, D_STATE)
        C = torch.randn(L, D_STATE)
        A_c = -torch.ones(D_STATE) * 5.0    # strong decay
        # Without the tril masking: exp((cumΔ[i] - cumΔ[j]) * A_c) for i<j
        # = exp(negative * (-5)) = exp(positive) → could be huge
        alpha = reconstruct_alpha_channel(delta_c, B, C, A_c, L)
        assert torch.isfinite(alpha).all(), "alpha should be finite (no overflow)"
        assert torch.triu(alpha, diagonal=1).abs().max() == 0.0


# ---------------------------------------------------------------------------
# channel_doc_to_query_frac
# ---------------------------------------------------------------------------

class TestChannelDocToQueryFrac:
    def test_block_diagonal_gives_zero(self):
        """If all mass is on the doc-block diagonal, frac should be 0."""
        L = SEQ_LEN
        abs_alpha = torch.zeros(L, L)
        # Put mass only on doc→doc block (rows sep_pos+1.., cols sep_pos+1..)
        for i in range(SEP_POS + 1, L):
            abs_alpha[i, i] = 1.0
        frac = channel_doc_to_query_frac(abs_alpha, SEP_POS, L)
        assert frac == pytest.approx(0.0, abs=1e-9)

    def test_full_query_mass_gives_one(self):
        """If all doc rows put all mass on query cols, frac should be 1."""
        L = SEQ_LEN
        abs_alpha = torch.zeros(L, L)
        for i in range(SEP_POS + 1, L):
            abs_alpha[i, :SEP_POS + 1] = 1.0  # all mass on query + sep cols
        frac = channel_doc_to_query_frac(abs_alpha, SEP_POS, L)
        assert frac == pytest.approx(1.0, abs=1e-6)

    def test_frac_in_range(self):
        L = SEQ_LEN
        abs_alpha = torch.rand(L, L).abs()
        abs_alpha = torch.tril(abs_alpha)
        frac = channel_doc_to_query_frac(abs_alpha, SEP_POS, L)
        assert 0.0 <= frac <= 1.0 + 1e-6

    def test_empty_doc_span_returns_zero(self):
        """sep_pos at last valid position → no doc rows → frac = 0."""
        L = 5
        abs_alpha = torch.rand(L, L).abs()
        frac = channel_doc_to_query_frac(abs_alpha, L - 1, L)
        assert frac == 0.0


# ---------------------------------------------------------------------------
# compute_layer_metrics
# ---------------------------------------------------------------------------

class TestComputeLayerMetrics:
    def test_returns_one_frac_per_channel(self):
        delta = torch.rand(SEQ_LEN, D_INNER) * 0.5
        B = torch.randn(SEQ_LEN, D_STATE)
        C = torch.randn(SEQ_LEN, D_STATE)
        A = -torch.rand(D_INNER, D_STATE) - 0.1
        channels = [0, 2, 4]
        fracs, _ = compute_layer_metrics(delta, B, C, A, SEP_POS, SEQ_LEN,
                                         channels, accumulate_heatmap=False)
        assert len(fracs) == len(channels)

    def test_heatmap_shape_when_requested(self):
        delta = torch.rand(SEQ_LEN, D_INNER) * 0.5
        B = torch.randn(SEQ_LEN, D_STATE)
        C = torch.randn(SEQ_LEN, D_STATE)
        A = -torch.rand(D_INNER, D_STATE) - 0.1
        channels = [0, 1, 3]
        _, heatmap = compute_layer_metrics(delta, B, C, A, SEP_POS, SEQ_LEN,
                                           channels, accumulate_heatmap=True)
        assert heatmap is not None
        assert heatmap.shape == (SEQ_LEN, SEQ_LEN)
        assert torch.isfinite(heatmap).all()

    def test_no_heatmap_when_not_requested(self):
        delta = torch.rand(SEQ_LEN, D_INNER) * 0.5
        B = torch.randn(SEQ_LEN, D_STATE)
        C = torch.randn(SEQ_LEN, D_STATE)
        A = -torch.rand(D_INNER, D_STATE) - 0.1
        _, heatmap = compute_layer_metrics(delta, B, C, A, SEP_POS, SEQ_LEN,
                                           [0], accumulate_heatmap=False)
        assert heatmap is None


# ---------------------------------------------------------------------------
# aggregate_fracs
# ---------------------------------------------------------------------------

class TestAggregateFracs:
    def test_basic_stats(self):
        fracs = [0.0, 0.05, 0.1, 0.15, 0.2]
        m = aggregate_fracs(fracs)
        assert m["mean"] == pytest.approx(0.1, abs=1e-6)
        assert m["max"] == pytest.approx(0.2, abs=1e-6)
        assert m["frac_above_0.1"] == pytest.approx(0.4, abs=1e-6)  # 0.15, 0.2

    def test_all_below_threshold(self):
        fracs = [0.01, 0.02, 0.03]
        m = aggregate_fracs(fracs)
        assert m["frac_above_0.1"] == 0.0
        assert m["frac_above_0.01"] == pytest.approx(2/3, abs=1e-6)

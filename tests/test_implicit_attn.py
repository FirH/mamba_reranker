"""Tests for the rung-1 implicit-attention scorer (spec §5).

Covers: (1) shape/format contract, (2) causality (no future leak), (3) no ``(L, L)``
allocation (memory linear in L), (4) A actually enters the score, (5) discretization
applied (Δ is post-``dt_proj``/post-softplus, not the raw slice).

The function-level tests exercise the math directly (no model load). The format test
uses a lightweight fake extractor so the full ``score_query`` -> RRF path is validated
without instantiating a real Mamba checkpoint.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scoring.implicit_attn import (
    ImplicitAttnScorer,
    build_scorer_if_enabled,
    discretize_from_hooks,
    pooled_attention_scan,
    reconstruct_delta,
)


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------

DT_RANK = 3
D_STATE = 4
D_INNER = 5
N_LAYERS = 2
SEQ_LEN = 6


def _toy_discretization_inputs(batch: int = 2, seq_len: int = SEQ_LEN, *, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    dt_raw = torch.randn(batch, seq_len, DT_RANK, generator=g)
    B_t = torch.randn(batch, seq_len, D_STATE, generator=g)
    C_t = torch.randn(batch, seq_len, D_STATE, generator=g)
    A = -torch.exp(torch.randn(D_INNER, D_STATE, generator=g))  # A < 0
    weight = torch.randn(D_INNER, DT_RANK, generator=g)
    bias = torch.randn(D_INNER, generator=g)
    return dt_raw, B_t, C_t, A, weight, bias


class _FakeMixer(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # A_log such that A = -exp(A_log) is finite and negative.
        self.A_log = nn.Parameter(torch.randn(D_INNER, D_STATE, generator=g))
        self.dt_proj = nn.Linear(DT_RANK, D_INNER)


class _FakeLayer(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.mixer = _FakeMixer(seed)


class _FakeBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_FakeLayer(seed=10 + i) for i in range(N_LAYERS))


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _FakeBackbone()


class _FakeExtractor:
    """Minimal stand-in exposing exactly the surface ``ImplicitAttnScorer`` reads."""

    def __init__(self) -> None:
        self.model = _FakeModel()
        self.device = torch.device("cpu")
        self.layer_indices = list(range(N_LAYERS))
        self.dt_rank = DT_RANK
        self.d_state = D_STATE
        self.batch_size = 2
        self.sep_pos = 1  # doc span is positions [2, SEQ_LEN)

    def tokenize_batch(self, query, documents):
        b = len(documents)
        # Encode each doc's hash into the ids so distinct docs differ; the separator
        # token sits at a fixed position for _find_sep_batch.
        ids = torch.zeros(b, SEQ_LEN, dtype=torch.long)
        for i, doc in enumerate(documents):
            ids[i] = torch.tensor(
                [hash((doc, j)) % 100 for j in range(SEQ_LEN)], dtype=torch.long
            )
        attention_mask = torch.ones(b, SEQ_LEN, dtype=torch.long)
        return ids, attention_mask

    def _find_sep_batch(self, input_ids):
        return [self.sep_pos] * input_ids.shape[0]

    def _capture(self, input_ids):
        b = input_ids.shape[0]
        out = {}
        for idx in self.layer_indices:
            # Deterministic per-row capture derived from the row contents so distinct
            # documents produce distinct selectivity parameters (and thus distinct scores).
            rows = []
            for i in range(b):
                seed = int(input_ids[i].sum().item()) * 1000 + idx
                g = torch.Generator().manual_seed(seed % (2**31))
                rows.append(torch.randn(SEQ_LEN, DT_RANK + 2 * D_STATE, generator=g))
            out[idx] = torch.stack(rows, dim=0)
        return out


# ---------------------------------------------------------------------------
# Test 1 — shape / format contract
# ---------------------------------------------------------------------------


def test_output_format_matches_rrf_contract():
    scorer = ImplicitAttnScorer(_FakeExtractor(), rrf_k=60)
    candidates = [("docA", "alpha"), ("docB", "beta"), ("docC", "gamma"), ("docD", "delta")]
    out = scorer.score_query("a query", candidates)

    assert isinstance(out, dict)
    assert set(out.keys()) == {"docA", "docB", "docC", "docD"}
    for v in out.values():
        assert isinstance(v, float)
        assert math.isfinite(v)
    # Empty pool -> empty mapping.
    assert scorer.score_query("q", []) == {}


def test_pooled_scan_shape_contract():
    dt_raw, B_t, C_t, A, weight, bias = _toy_discretization_inputs()
    A_bar, B_bar = discretize_from_hooks(dt_raw, B_t, A, weight, bias)
    doc_mask = torch.zeros(dt_raw.shape[0], SEQ_LEN, dtype=torch.bool)
    doc_mask[:, 2:] = True
    out = pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)
    assert out.shape == (dt_raw.shape[0],)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Test 2 — causality (future positions do not leak)
# ---------------------------------------------------------------------------


def test_causality_no_future_leak():
    dt_raw, B_t, C_t, A, weight, bias = _toy_discretization_inputs(seed=1)
    A_bar, B_bar = discretize_from_hooks(dt_raw, B_t, A, weight, bias)

    # Pool only early query positions {0, 1, 2}; position 5 is in nobody's causal past.
    doc_mask = torch.zeros(dt_raw.shape[0], SEQ_LEN, dtype=torch.bool)
    doc_mask[:, 0:3] = True
    j = SEQ_LEN - 1

    base = pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)

    # Perturb every input at the future position j.
    C_p = C_t.clone()
    A_p = A_bar.clone()
    B_p = B_bar.clone()
    C_p[:, j] += 5.0
    A_p[:, j] *= 0.1
    B_p[:, j] += 5.0
    perturbed = pooled_attention_scan(C_p, A_p, B_p, doc_mask)

    assert torch.allclose(base, perturbed, atol=1e-6)

    # Sanity: perturbing a position INSIDE the pooled past DOES change the score.
    C_q = C_t.clone()
    C_q[:, 1] += 5.0
    changed = pooled_attention_scan(C_q, A_bar, B_bar, doc_mask)
    assert not torch.allclose(base, changed, atol=1e-6)


# ---------------------------------------------------------------------------
# Test 3 — no (L, L) allocation: peak memory linear, not quadratic, in L
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA peak-memory stats")
def test_no_LL_allocation_memory_linear():
    device = torch.device("cuda")

    def peak_for(L: int) -> int:
        b, d_inner, d_state = 1, 8, 4
        C = torch.randn(b, L, d_state, device=device)
        A_bar = torch.rand(b, L, d_inner, d_state, device=device)  # in (0,1]
        B_bar = torch.randn(b, L, d_inner, d_state, device=device)
        mask = torch.ones(b, L, dtype=torch.bool, device=device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        pooled_attention_scan(C, A_bar, B_bar, mask)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(device)

    # Warmup (allocator init) then measure.
    peak_for(64)
    p1 = peak_for(256)
    p2 = peak_for(512)
    # Linear in L => doubling L ~doubles peak; quadratic would ~quadruple it.
    assert p2 < 3.0 * p1, f"peak grew super-linearly: {p1} -> {p2}"


# ---------------------------------------------------------------------------
# Test 4 — A actually enters the score
# ---------------------------------------------------------------------------


def test_A_enters_score():
    dt_raw, B_t, C_t, A, weight, bias = _toy_discretization_inputs(seed=2)
    doc_mask = torch.zeros(dt_raw.shape[0], SEQ_LEN, dtype=torch.bool)
    doc_mask[:, 2:] = True

    A_bar, B_bar = discretize_from_hooks(dt_raw, B_t, A, weight, bias)
    with_A = pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)

    A_bar0, B_bar0 = discretize_from_hooks(dt_raw, B_t, torch.zeros_like(A), weight, bias)
    without_A = pooled_attention_scan(C_t, A_bar0, B_bar0, doc_mask)

    assert not torch.allclose(with_A, without_A, atol=1e-5)


# ---------------------------------------------------------------------------
# Test 5 — discretization applied (post-dt_proj, post-softplus)
# ---------------------------------------------------------------------------


def test_discretization_applied():
    dt_raw, _, _, _, weight, bias = _toy_discretization_inputs(seed=3)
    delta = reconstruct_delta(dt_raw, weight, bias)

    # dt_proj is applied: Δ has the d_inner feature dim, not the raw dt_rank dim.
    assert delta.shape == (dt_raw.shape[0], SEQ_LEN, D_INNER)

    # Exactly softplus(dt_proj(dt_raw)) ...
    expected = F.softplus(F.linear(dt_raw, weight, bias))
    assert torch.allclose(delta, expected, atol=1e-6)

    # ... softplus is genuinely applied (differs from the pre-softplus projection) ...
    pre = F.linear(dt_raw, weight, bias)
    assert not torch.allclose(delta, pre, atol=1e-4)

    # ... and Δ is post-softplus (all positive).
    assert (delta > 0).all()


# ---------------------------------------------------------------------------
# Config flag wiring
# ---------------------------------------------------------------------------


def test_flag_off_returns_none():
    ext = _FakeExtractor()
    assert build_scorer_if_enabled({}, ext) is None
    assert build_scorer_if_enabled({"scoring_mode": "baseline"}, ext) is None


def test_flag_on_returns_scorer():
    ext = _FakeExtractor()
    scorer = build_scorer_if_enabled({"scoring_mode": "implicit_attn", "rrf": {"k": 30}}, ext)
    assert isinstance(scorer, ImplicitAttnScorer)
    assert scorer.fuser.k == 30

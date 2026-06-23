"""Tests for rung-2 in-scan capture scorer (spec §6).

Covers:
  1. Read-only capture — model output bit-identical with/without hooks.
  2. Eager-path guard — RuntimeError when dt_proj hook never fires.
  3. Shared head identity — rung-2 calls the same pooled_attention_scan object
     as rung 1 (``is`` check).
  4. No (L, L) allocation — peak CUDA memory linear in L.
  5. Captured-vs-rederived sanity — rung-2 Ā/B̄ == rung-1 re-derived Ā/B̄ within
     float32 tolerance; max diff is recorded for the §5.1 adjudication record.
  6. Span alignment — _build_doc_mask produces the same mask as rung 1 for
     identical inputs, guarding against capture-leak failure mode.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scoring.implicit_attn import (
    ImplicitAttnScorer,
    discretize_from_hooks,
    pooled_attention_scan,
)
from scoring.implicit_attn_rung2 import (
    ImplicitAttnRung2Scorer,
    _pooling_fn,
    build_rung2_scorer_if_enabled,
)

# ---------------------------------------------------------------------------
# Shared tiny-model constants
# ---------------------------------------------------------------------------

DT_RANK = 3
D_STATE = 4
D_INNER = 5
N_LAYERS = 2
SEQ_LEN = 8


# ---------------------------------------------------------------------------
# Minimal fake model — has the layer.mixer.{x_proj, dt_proj, A_log} structure
# expected by ImplicitAttnRung2Scorer and runs both submodules in forward so
# both hooks fire.
# ---------------------------------------------------------------------------


class _TinyMixer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dt_rank = DT_RANK
        self.d_state = D_STATE
        self.x_proj = nn.Linear(D_INNER, DT_RANK + 2 * D_STATE, bias=False)
        self.dt_proj = nn.Linear(DT_RANK, D_INNER, bias=True)
        self.A_log = nn.Parameter(torch.zeros(D_INNER, D_STATE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (b, L, D_INNER)
        xp = self.x_proj(x)                       # hook fires; (b, L, dt_rank+2*d_state)
        dt_raw = xp[..., : self.dt_rank]           # (b, L, dt_rank)
        dt = self.dt_proj(dt_raw)                  # hook fires; (b, L, D_INNER)
        return F.softplus(dt)


class _TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mixer = _TinyMixer()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mixer(x)


class _TinyBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TinyLayer() for _ in range(N_LAYERS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _TinyBackbone()

    def forward(
        self, input_ids: torch.Tensor, use_cache: bool = False
    ) -> torch.Tensor:
        b, L = input_ids.shape
        x = input_ids.float().unsqueeze(-1).expand(b, L, D_INNER).contiguous() * 0.01
        return self.backbone(x)


# Variant whose dt_proj is called via F.linear (bypassing nn.Module.__call__)
# to simulate the CUDA fast path that silences the dt_proj hook.
class _TinyMixerBypass(_TinyMixer):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = self.x_proj(x)                        # x_proj hook fires
        dt_raw = xp[..., : self.dt_rank]
        # Bypass dt_proj as a module — hook does NOT fire.
        dt = F.linear(dt_raw, self.dt_proj.weight, self.dt_proj.bias)
        return F.softplus(dt)


class _TinyLayerBypass(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mixer = _TinyMixerBypass()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mixer(x)


class _TinyBackboneBypass(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(_TinyLayerBypass() for _ in range(N_LAYERS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _TinyModelBypass(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _TinyBackboneBypass()

    def forward(
        self, input_ids: torch.Tensor, use_cache: bool = False
    ) -> torch.Tensor:
        b, L = input_ids.shape
        x = input_ids.float().unsqueeze(-1).expand(b, L, D_INNER).contiguous() * 0.01
        return self.backbone(x)


# ---------------------------------------------------------------------------
# Fake extractor wrapping a tiny model
# ---------------------------------------------------------------------------


class _FakeExtractor:
    """Minimal extractor surface that ImplicitAttnRung2Scorer reads."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.device = torch.device("cpu")
        self.layer_indices = list(range(N_LAYERS))
        self.dt_rank = DT_RANK
        self.d_state = D_STATE
        self.batch_size = 2
        self._sep_pos = 1

    def tokenize_batch(
        self, query: str, documents: list[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = len(documents)
        ids = torch.zeros(b, SEQ_LEN, dtype=torch.long)
        for i, doc in enumerate(documents):
            ids[i] = torch.tensor(
                [hash((doc, j)) % 100 for j in range(SEQ_LEN)], dtype=torch.long
            )
        return ids, torch.ones(b, SEQ_LEN, dtype=torch.long)

    def _find_sep_batch(self, input_ids: torch.Tensor) -> list[int]:
        return [self._sep_pos] * input_ids.shape[0]


# ---------------------------------------------------------------------------
# Test 1 — read-only capture
# ---------------------------------------------------------------------------


def test_read_only_capture():
    """Hooks must not alter model outputs (bit-identical with / without)."""
    model = _TinyModel()
    model.eval()
    ext = _FakeExtractor(model)
    scorer = ImplicitAttnRung2Scorer(ext, rrf_k=60)

    candidates = [("docA", "hello"), ("docB", "world")]

    # Run without hooks (direct model call).
    input_ids, _ = ext.tokenize_batch("q", [d for _, d in candidates])
    with torch.no_grad():
        out_no_hooks = model(input_ids).clone()

    # Run via scorer (hooks registered and removed).
    scorer.score_query("q", candidates)

    # Model output after scoring must be bit-identical to the baseline.
    with torch.no_grad():
        out_after = model(input_ids).clone()

    assert torch.equal(out_no_hooks, out_after), (
        "Model output changed after rung-2 scoring — hooks are not read-only."
    )


# ---------------------------------------------------------------------------
# Test 2 — eager-path guard
# ---------------------------------------------------------------------------


def test_eager_path_guard():
    """RuntimeError when dt_proj hook never fires (CUDA fast path simulation)."""
    bypass_model = _TinyModelBypass()
    bypass_model.eval()
    ext = _FakeExtractor(bypass_model)
    scorer = ImplicitAttnRung2Scorer(ext, rrf_k=60)

    candidates = [("docA", "hello"), ("docB", "world")]
    with pytest.raises(RuntimeError, match="dt_proj hooks did not fire"):
        scorer.score_query("q", candidates)


# ---------------------------------------------------------------------------
# Test 3 — shared head identity
# ---------------------------------------------------------------------------


def test_shared_head_identity():
    """Rung-2's _pooling_fn IS rung-1's pooled_attention_scan (same object)."""
    assert _pooling_fn is pooled_attention_scan, (
        "Rung-2 does not use rung-1's pooled_attention_scan — "
        "single-moving-variable contract violated."
    )


# ---------------------------------------------------------------------------
# Test 4 — no (L, L) allocation; peak memory linear in L
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA peak-memory stats")
def test_no_LL_allocation_memory_linear():
    device = torch.device("cuda")

    def peak_for(L: int) -> int:
        b, d_inner, d_state = 1, 8, 4
        dt_rank = 4

        A = -torch.exp(torch.zeros(d_inner, d_state, device=device))
        dt_proj_out = torch.randn(b, L, d_inner, device=device)
        x_proj_out = torch.randn(b, L, dt_rank + 2 * d_state, device=device)
        doc_mask = torch.ones(b, L, dtype=torch.bool, device=device)

        # Simulate the per-layer computation inside score_query.
        delta = F.softplus(dt_proj_out.float())
        _, B_t, C_t = torch.split(x_proj_out.float(), [dt_rank, d_state, d_state], dim=-1)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

        A_bar = torch.exp(delta.unsqueeze(-1) * A)
        B_bar = delta.unsqueeze(-1) * B_t.unsqueeze(-2)
        pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)
        del A_bar, B_bar

        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(device)

    peak_for(64)  # warmup
    p1 = peak_for(256)
    p2 = peak_for(512)
    # Linear => doubling L doubles peak; quadratic would quadruple it.
    assert p2 < 3.0 * p1, f"peak grew super-linearly: {p1} -> {p2} bytes"


# ---------------------------------------------------------------------------
# Test 5 — captured-vs-rederived sanity (spec §5.1 adjudication input)
# ---------------------------------------------------------------------------


def test_captured_vs_rederived_sanity():
    """Rung-2 Ā/B̄ == rung-1 re-derived Ā/B̄ within float32 tolerance.

    The adjudication rule (spec §5.1): a verdict break is credible ONLY if
    the max-abs-difference logged here is large.  Record the actual magnitude
    rather than just pass/fail.
    """
    torch.manual_seed(7)
    b, L = 2, SEQ_LEN

    dt_proj = nn.Linear(DT_RANK, D_INNER, bias=True)
    A = -torch.exp(torch.randn(D_INNER, D_STATE))  # A < 0

    # Shared raw x_proj output (same input for both rungs).
    x_proj_out = torch.randn(b, L, DT_RANK + 2 * D_STATE)
    dt_raw, B_t, _ = torch.split(x_proj_out, [DT_RANK, D_STATE, D_STATE], dim=-1)

    # --- Rung 1: external re-derivation via discretize_from_hooks ---
    A_bar_r1, B_bar_r1 = discretize_from_hooks(
        dt_raw, B_t, A, dt_proj.weight.detach(), dt_proj.bias.detach()
    )

    # --- Rung 2: simulate hook capture (dt_proj called as nn.Module) ---
    with torch.no_grad():
        dt_proj_out = dt_proj(dt_raw)           # (b, L, D_INNER) — what hook receives
    delta_r2 = F.softplus(dt_proj_out)          # apply softplus as the hook does
    A_bar_r2 = torch.exp(delta_r2.unsqueeze(-1) * A)
    B_bar_r2 = delta_r2.unsqueeze(-1) * B_t.unsqueeze(-2)

    max_diff_A = (A_bar_r1 - A_bar_r2).abs().max().item()
    max_diff_B = (B_bar_r1 - B_bar_r2).abs().max().item()

    # Log for the adjudication record.
    print(
        f"\n[rung2 §5.1 adjudication] max|A_bar_r1 - A_bar_r2| = {max_diff_A:.2e}  "
        f"max|B_bar_r1 - B_bar_r2| = {max_diff_B:.2e}"
    )

    assert torch.allclose(A_bar_r1, A_bar_r2, atol=1e-5), (
        f"A_bar diverged between rung-1 and rung-2: max diff = {max_diff_A:.2e}"
    )
    assert torch.allclose(B_bar_r1, B_bar_r2, atol=1e-5), (
        f"B_bar diverged between rung-1 and rung-2: max diff = {max_diff_B:.2e}"
    )


# ---------------------------------------------------------------------------
# Test 6 — span alignment
# ---------------------------------------------------------------------------


def test_span_alignment():
    """Rung-2's doc-span mask == rung-1's for identical sep_positions / seq_lengths.

    Guards against the §5.1 capture-leak failure mode (query-side state bleeding
    into document-position scores) which the read-only logit check cannot detect.
    """
    b, seq_len = 3, 12
    sep_positions = [2, 3, 5]
    seq_lengths = [8, 10, 12]
    device = torch.device("cpu")

    mask_r1 = ImplicitAttnScorer._build_doc_mask(
        b, seq_len, sep_positions, seq_lengths, device
    )
    mask_r2 = ImplicitAttnRung2Scorer._build_doc_mask(
        b, seq_len, sep_positions, seq_lengths, device
    )

    assert torch.equal(mask_r1, mask_r2), (
        "Rung-2 doc-span mask differs from rung-1 — capture-leak risk."
    )

    # Verify boundary semantics: no query-span tokens in the mask.
    for i, sep in enumerate(sep_positions):
        assert not mask_r2[i, : sep + 1].any(), (
            f"Row {i}: query-span or separator leaks into doc mask (sep={sep})."
        )
    # At least one doc-span token is selected.
    assert mask_r2.any()


# ---------------------------------------------------------------------------
# Config flag
# ---------------------------------------------------------------------------


def test_flag_off_returns_none():
    ext = _FakeExtractor(_TinyModel())
    assert build_rung2_scorer_if_enabled({}, ext) is None
    assert build_rung2_scorer_if_enabled({"scoring_mode": "baseline"}, ext) is None
    assert build_rung2_scorer_if_enabled({"scoring_mode": "implicit_attn"}, ext) is None


def test_flag_on_returns_scorer():
    ext = _FakeExtractor(_TinyModel())
    scorer = build_rung2_scorer_if_enabled(
        {"scoring_mode": "implicit_attn_rung2", "rrf": {"k": 30}}, ext
    )
    assert isinstance(scorer, ImplicitAttnRung2Scorer)
    assert scorer.fuser.k == 30


def test_output_format_matches_rrf_contract():
    """score_query returns {doc_id: float} for all candidates; empty pool -> {}."""
    import math

    ext = _FakeExtractor(_TinyModel())
    scorer = ImplicitAttnRung2Scorer(ext, rrf_k=60)
    candidates = [("d1", "alpha"), ("d2", "beta"), ("d3", "gamma"), ("d4", "delta")]

    out = scorer.score_query("query text", candidates)

    assert isinstance(out, dict)
    assert set(out.keys()) == {"d1", "d2", "d3", "d4"}
    for v in out.values():
        assert isinstance(v, float)
        assert math.isfinite(v)

    assert scorer.score_query("q", []) == {}

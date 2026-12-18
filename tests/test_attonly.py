"""Tests for the att-only ablation flag (docs/attn_only_spec.md §8 test list).

att-only is LaTIM minus the ``Z/Φ/W_o`` contribution wrapping: it scores the raw
implicit-attention block ``att`` directly via ``cij_att = ‖att‖₂`` over ``d_inner``,
reusing ``block_aggregate`` verbatim and skipping ``token_contributions_block``. These
tests pin the four isolation guarantees from §3/§8 (single forward / no second capture,
contributions skipped, default path byte-identical, span alignment shared) plus the
``test_silu_gate_sign_range`` documentation test that replaces the old ``test_ZPhi_positivity``.
There is intentionally **no** faithfulness test — att-only drops ``Z/Φ/W_o`` by design (§3).
"""

from __future__ import annotations

from unittest import mock

import torch
from transformers import MambaConfig, MambaForCausalLM

from latim.aggregate import cij_from_contributions
from latim.capture import capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import attention_block, compute_ABC
from latim.rerank import LatimReranker, block_aggregate, latim_layer_scores
from scripts._common import SmokeTokenizer

SEED = 0
SEP_ID = 0  # SmokeTokenizer.eos_token_id


def _model() -> MambaForCausalLM:
    torch.manual_seed(SEED)
    config = MambaConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=3,
        state_size=8,
        expand=2,
        conv_kernel=4,
    )
    m = MambaForCausalLM(config)
    m.config.use_cache = False
    m.eval()
    return m


def _input_ids(seq_len: int = 12) -> torch.Tensor:
    torch.manual_seed(SEED + 1)
    ids = torch.randint(1, 64, (1, seq_len))
    ids[0, 5] = SEP_ID  # separator at position 5: query=[0..4], doc=[6..]
    return ids


def _spans(ids: torch.Tensor):
    return span_indices(ids, SEP_ID)


# ---------------------------------------------------------------------------
# §8: att-only reuses the existing att tensor; one forward per pair.
# ---------------------------------------------------------------------------


def test_attonly_reuses_att_no_second_forward() -> None:
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)

    with mock.patch(
        "latim.rerank.capture_hidden_states", wraps=capture_hidden_states
    ) as spy_capture, mock.patch(
        "latim.rerank.attention_block", wraps=attention_block
    ) as spy_att:
        latim_layer_scores(model, ids, spans, [0, 1, 2], scorer="attonly")

    # One forward pass for the whole pair regardless of #layers (no second capture path).
    assert spy_capture.call_count == 1
    # att is materialized once per scored layer (reused, not recomputed elsewhere).
    assert spy_att.call_count == 3


# ---------------------------------------------------------------------------
# §8: att-only skips token_contributions_block; score comes from the direct norm.
# ---------------------------------------------------------------------------


def test_attonly_skips_contributions() -> None:
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)

    with mock.patch("latim.rerank.token_contributions_block") as spy_contribs:
        scores = latim_layer_scores(model, ids, spans, [1], scorer="attonly")
    spy_contribs.assert_not_called()

    # Score equals block_aggregate over the direct ℓ₂ norm of the att block.
    hidden_states = capture_hidden_states(model, ids)
    layer = model.backbone.layers[1]
    nhs = layer.norm(hidden_states[1].to(layer.norm.weight.dtype))
    dec = compute_ABC(layer.mixer, nhs)
    rows = torch.tensor(spans.doc, dtype=torch.long)
    cols = torch.tensor(spans.query, dtype=torch.long)
    att = attention_block(dec.dA, dec.dB, dec.C, rows, cols)
    cij_att = torch.linalg.vector_norm(att, ord=2, dim=2)
    expected = block_aggregate(cij_att, "mean")
    assert scores[1] == expected


def test_latim_path_calls_contributions() -> None:
    """Sanity counterpart: the default path *does* call token_contributions_block."""
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)
    with mock.patch(
        "latim.rerank.token_contributions_block", wraps=token_contributions_block
    ) as spy_contribs:
        latim_layer_scores(model, ids, spans, [1], scorer="latim")
    spy_contribs.assert_called_once()


# ---------------------------------------------------------------------------
# §3/§8: default path is byte-identical to the pre-flag pipeline (isolation guard).
# ---------------------------------------------------------------------------


def test_latim_path_byte_identical_when_default() -> None:
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)
    layers = [0, 1, 2]

    got = latim_layer_scores(model, ids, spans, layers, scorer="latim")
    # default scorer argument omitted must match the explicit "latim".
    got_default = latim_layer_scores(model, ids, spans, layers)

    # Reference: the explicit pre-flag pipeline (att → yij → cij → block_aggregate).
    hidden_states = capture_hidden_states(model, ids)
    rows = torch.tensor(spans.doc, dtype=torch.long)
    cols = torch.tensor(spans.query, dtype=torch.long)
    ref: dict[int, float] = {}
    for ell in layers:
        layer = model.backbone.layers[ell]
        nhs = layer.norm(hidden_states[ell].to(layer.norm.weight.dtype))
        dec = compute_ABC(layer.mixer, nhs)
        att = attention_block(dec.dA, dec.dB, dec.C, rows, cols)
        yij = token_contributions_block(
            att, dec.phi, dec.gate, layer.mixer.out_proj.weight, rows, cols, D=None
        )
        cij = cij_from_contributions(yij, method="c2")
        ref[ell] = block_aggregate(cij, "mean")

    for ell in layers:
        assert got[ell] == ref[ell]          # exact, not approx (isolation guard)
        assert got_default[ell] == ref[ell]  # omitting scorer == scorer="latim"


# ---------------------------------------------------------------------------
# §3/§8: att-only shares the LaTIM span alignment (Doc rows × Query cols).
# ---------------------------------------------------------------------------


def test_attonly_span_alignment() -> None:
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)

    captured: dict[str, torch.Tensor] = {}

    def _record(dA, dB, C, rows, cols):
        captured["rows"] = rows.clone()
        captured["cols"] = cols.clone()
        return attention_block(dA, dB, C, rows, cols)

    with mock.patch("latim.rerank.attention_block", side_effect=_record):
        latim_layer_scores(model, ids, spans, [1], scorer="attonly")

    assert captured["rows"].tolist() == spans.doc    # i ∈ Doc
    assert captured["cols"].tolist() == spans.query  # j ∈ Query


# ---------------------------------------------------------------------------
# §0a/§8: replaces test_ZPhi_positivity — the SiLU gate is NOT strictly positive,
# so att-only ≠ LaTIM divergence is expected behaviour (wrapping can flip signs),
# not a bug.
# ---------------------------------------------------------------------------


def test_silu_gate_sign_range() -> None:
    model = _model()
    ids = _input_ids()
    spans = _spans(ids)
    hidden_states = capture_hidden_states(model, ids)

    saw_negative = False
    for ell in range(model.config.num_hidden_layers):
        layer = model.backbone.layers[ell]
        nhs = layer.norm(hidden_states[ell].to(layer.norm.weight.dtype))
        dec = compute_ABC(layer.mixer, nhs)
        z_i = dec.gate.index_select(0, torch.tensor(spans.doc, dtype=torch.long))
        # SiLU(z) = z·sigmoid(z) has a global minimum of ≈ -0.2785; it is bounded below
        # but unbounded above, i.e. z_i ∈ [≈ -0.28, ∞) — NOT strictly positive.
        assert torch.all(z_i >= -0.2785 - 1e-4)
        saw_negative = saw_negative or bool((z_i < 0).any())

    # The gate genuinely takes negative values on the doc span here, so the Z⊙Φ⊙W_o
    # wrapping has the means to reorder documents — att-only diverging from LaTIM is
    # therefore informative, not a positivity-violation bug.
    assert saw_negative


# ---------------------------------------------------------------------------
# End-to-end: the reranker threads scorer="attonly" through to scoring.
# ---------------------------------------------------------------------------


def test_reranker_threads_attonly() -> None:
    model = _model()
    tokenizer = SmokeTokenizer(vocab_size=64)
    reranker = LatimReranker(
        model, tokenizer, layers=[1, 2], combine="mean", max_length=64, scorer="attonly"
    )
    assert reranker.scorer == "attonly"
    candidates = [
        ("d1", "the quick brown fox"),
        ("d2", "lorem ipsum dolor sit"),
        ("d3", "completely different text here"),
    ]
    ranked = reranker.rerank("what is a fox", candidates)
    assert len(ranked) == 3
    assert all(isinstance(s, float) and s == s for _, s in ranked)  # finite, not NaN

    # att-only and full LaTIM are different scorers -> generally different scores.
    latim_reranker = LatimReranker(
        model, tokenizer, layers=[1, 2], combine="mean", max_length=64, scorer="latim"
    )
    attonly_score = reranker.score_pair("what is a fox", "the quick brown fox")
    latim_score = latim_reranker.score_pair("what is a fox", "the quick brown fox")
    assert attonly_score != latim_score

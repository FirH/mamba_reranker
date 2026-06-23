"""Tests for the LaTIM reranker (docs/latim_implementation_spec.md).

The headline test is a *faithfulness reconstruction*: for Mamba-1 the default LaTIM
contribution path is exact, so summing the token contributions over source positions
``Σ_{j≤i} T_i(x_j)`` must reproduce the layer mixer's actual output ``y_i`` to numerical
precision (no SiLU approximation enters — the gate ``Z_i`` is a fixed destination-side
multiplier). This single check validates ``compute_ABC`` (§2a), ``attention_block`` (§2b),
and ``token_contributions_block`` (§2c) at once. The remaining tests cover span indexing,
causality, the ``C_ij`` reductions, block aggregators, Kendall τ, and the end-to-end
reranker on a tiny randomly-initialized Mamba (CPU eager path).
"""

from __future__ import annotations

import pytest
import torch
from transformers import MambaConfig, MambaForCausalLM

from latim.aggregate import CIJ_METHODS, cij_from_contributions
from latim.capture import capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import attention_block, compute_ABC
from latim.rerank import BLOCK_AGGREGATORS, LatimReranker, block_aggregate, combine_layers
from latim.validate import full_cij_matrix, kendall_tau
from scripts._common import SmokeTokenizer

SEED = 0
SEP_ID = 0  # SmokeTokenizer.eos_token_id


@pytest.fixture(scope="module")
def model() -> MambaForCausalLM:
    """A tiny, deterministically-initialized Mamba on CPU (forces the eager path)."""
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


@pytest.fixture(scope="module")
def tokenizer() -> SmokeTokenizer:
    return SmokeTokenizer(vocab_size=64)


def _make_input_ids(seq_len: int = 12) -> torch.Tensor:
    torch.manual_seed(SEED + 1)
    ids = torch.randint(1, 64, (1, seq_len))
    ids[0, 5] = SEP_ID  # put a separator at position 5: query=[0..4], doc=[6..]
    return ids


# ---------------------------------------------------------------------------
# Faithfulness: Σ_j T_i(x_j) reconstructs the true mixer output (exact, §2c).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer", [0, 1, 2])
def test_contributions_reconstruct_mixer_output(model: MambaForCausalLM, layer: int) -> None:
    input_ids = _make_input_ids()
    n = input_ids.shape[1]
    hidden_states = capture_hidden_states(model, input_ids)

    block = model.backbone.layers[layer]
    nhs = block.norm(hidden_states[layer].to(block.norm.weight.dtype))

    # Ground truth: the layer mixer's actual output on the same normed input.
    with torch.no_grad():
        y_true = block.mixer(nhs).squeeze(0)  # (n, d_model)

    idx = torch.arange(n, dtype=torch.long)
    dec = compute_ABC(block.mixer, nhs)
    att = attention_block(dec.dA, dec.dB, dec.C, idx, idx)
    yij = token_contributions_block(
        att, dec.phi, dec.gate, block.mixer.out_proj.weight, idx, idx, D=dec.D
    )
    y_recon = yij.sum(dim=1)  # Σ_{j≤i} T_i(x_j) ; non-causal pairs already zeroed

    assert torch.allclose(y_recon, y_true.float(), atol=1e-4, rtol=1e-4), (
        f"layer {layer}: max abs err {(y_recon - y_true.float()).abs().max().item():.2e}"
    )


def test_attention_block_is_causal(model: MambaForCausalLM) -> None:
    input_ids = _make_input_ids()
    hidden_states = capture_hidden_states(model, input_ids)
    block = model.backbone.layers[0]
    nhs = block.norm(hidden_states[0])
    dec = compute_ABC(block.mixer, nhs)

    rows = torch.tensor([2, 5])  # destinations
    cols = torch.tensor([0, 3, 7])  # sources; 7 > both rows -> must be zero, 3 > 2 -> zero
    att = attention_block(dec.dA, dec.dB, dec.C, rows, cols)
    assert torch.all(att[:, 2, :] == 0)        # col 7 strictly future for both rows
    assert torch.all(att[0, 1, :] == 0)        # row 2 < col 3
    assert torch.any(att[1, 1, :] != 0)        # row 5 >= col 3 -> populated


# ---------------------------------------------------------------------------
# Spans / tokenization
# ---------------------------------------------------------------------------


def test_span_indices_splits_on_separator() -> None:
    ids = _make_input_ids()
    spans = span_indices(ids, SEP_ID)
    assert spans.sep == 5
    assert spans.query == [0, 1, 2, 3, 4]
    assert spans.doc == [6, 7, 8, 9, 10, 11]
    assert spans.seq_len == 12


def test_span_indices_empty_doc_falls_back() -> None:
    ids = torch.tensor([[3, 4, SEP_ID]])  # separator is the final token
    spans = span_indices(ids, SEP_ID)
    assert spans.doc == [2]  # falls back to the separator position, never empty


def test_span_indices_missing_separator_raises() -> None:
    with pytest.raises(ValueError):
        span_indices(torch.tensor([[1, 2, 3]]), SEP_ID)


def test_tokenize_pair_order(tokenizer: SmokeTokenizer) -> None:
    qd = tokenize_pair(tokenizer, "abc", "xyz", max_length=64)
    dq = tokenize_pair(tokenizer, "abc", "xyz", max_length=64, document_first=True)
    # Separator (id 0) present in both; the spans flip when document_first.
    assert SEP_ID in qd[0].tolist()
    assert SEP_ID in dq[0].tolist()
    assert qd[0].tolist() != dq[0].tolist()


# ---------------------------------------------------------------------------
# C_ij reductions and block aggregators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", CIJ_METHODS)
def test_cij_methods_shape(method: str) -> None:
    yij = torch.randn(4, 3, 16)
    cij = cij_from_contributions(yij, method=method)
    assert cij.shape == (4, 3)
    assert torch.isfinite(cij).all()


def test_cij_alti_row_normalized() -> None:
    yij = torch.randn(4, 3, 16)
    cij = cij_from_contributions(yij, method="alti")
    # ALTI rows are relu'd and normalized -> nonnegative, each row sums to <= 1.
    assert (cij >= 0).all()
    assert torch.all(cij.sum(dim=1) <= 1.0 + 1e-5)


def test_cij_unknown_method_raises() -> None:
    with pytest.raises(ValueError):
        cij_from_contributions(torch.randn(2, 2, 4), method="bogus")


@pytest.mark.parametrize("mode", BLOCK_AGGREGATORS)
def test_block_aggregators(mode: str) -> None:
    cij = torch.tensor([[1.0, 2.0, 3.0], [0.0, 5.0, 1.0]])
    val = block_aggregate(cij, mode, topk=2)
    assert isinstance(val, float)
    assert val == pytest.approx(
        {"mean": 2.0, "sum": 12.0, "max_mean": 4.0, "topk_mean": 4.0}[mode]
    )


def test_block_aggregate_empty() -> None:
    assert block_aggregate(torch.empty(0, 0)) == 0.0


def test_block_aggregate_unknown_raises() -> None:
    with pytest.raises(ValueError):
        block_aggregate(torch.zeros(2, 2), "bogus")


def test_combine_layers() -> None:
    scores = {16: 1.0, 17: 3.0}
    assert combine_layers(scores, [16, 17], "mean") == pytest.approx(2.0)
    assert combine_layers(scores, [17], "single") == pytest.approx(3.0)
    with pytest.raises(ValueError):
        combine_layers(scores, [16], "bogus")


# ---------------------------------------------------------------------------
# Kendall tau
# ---------------------------------------------------------------------------


def test_kendall_tau_identity_and_reverse() -> None:
    order = ["a", "b", "c", "d"]
    assert kendall_tau(order, order) == pytest.approx(1.0)
    assert kendall_tau(order, list(reversed(order))) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# End-to-end reranker
# ---------------------------------------------------------------------------


def test_reranker_end_to_end(model: MambaForCausalLM, tokenizer: SmokeTokenizer) -> None:
    reranker = LatimReranker(
        model, tokenizer, layers=[1, 2], combine="mean", max_length=64
    )
    candidates = [
        ("d1", "the quick brown fox"),
        ("d2", "lorem ipsum dolor sit"),
        ("d3", "completely different text here"),
    ]
    ranked = reranker.rerank("what is a fox", candidates)
    assert [doc_id for doc_id, _ in ranked] == sorted(
        [doc_id for doc_id, _ in ranked], key=lambda d: -dict(ranked)[d]
    )
    assert len(ranked) == 3
    assert all(isinstance(s, float) and s == s for _, s in ranked)  # finite, not NaN


def test_full_cij_matrix_shape(model: MambaForCausalLM, tokenizer: SmokeTokenizer) -> None:
    cij, spans, token_ids = full_cij_matrix(
        model, tokenizer, "hello world", "a document", layer=1, max_length=64
    )
    n = spans.seq_len
    assert cij.shape == (n, n)
    assert len(token_ids) == n
    assert torch.isfinite(cij).all()  # no inf/NaN leak from non-causal exp overflow
    # Strictly-upper (future) entries must be zero (causal).
    assert torch.all(torch.triu(cij, diagonal=1) == 0)

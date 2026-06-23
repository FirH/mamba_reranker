"""Validation helpers for the LaTIM reranker (spec §6).

These support the pre-trust checks the spec mandates before any ranking is believed:
heatmap sanity (§6.1), the null-query control (§6.2), the input-order test (§6.3), and the
layer sweep (§6.4). The full ``(n, n)`` interaction matrix is materialized here (small ``n``
only) for heatmaps; the reranker itself only ever forms the ``Doc × Query`` block.

Reference: Pitorro & Treviso, *LaTIM*, ACL 2025 (arXiv:2502.15612).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from latim.aggregate import cij_from_contributions
from latim.capture import Spans, capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import attention_block, compute_ABC

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


@torch.no_grad()
def full_cij_matrix(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    query: str,
    document: str,
    layer: int,
    *,
    cij_method: str = "c2",
    separator: str = "<|endoftext|>",
    max_length: int = 512,
    document_first: bool = False,
) -> tuple[torch.Tensor, Spans, list[int]]:
    """Compute the full ``(n, n)`` interaction matrix at one layer (spec §6.1 heatmap).

    Unlike the reranker, this materializes every ``(i, j)`` pair (including the diagonal,
    where the ``D`` skip term applies) so the heatmap can be inspected directly. Use only
    for small ``n`` (single (q, d) pairs) — memory is ``O(n² · d_inner)``.

    Args:
        model: ``MambaForCausalLM`` (HF).
        tokenizer: GPT-NeoX tokenizer.
        query: Query text.
        document: Document text.
        layer: Layer index to decompose.
        cij_method: ``C_ij`` reduction (``"c2"`` default).
        separator: Query/document separator.
        max_length: Tokenizer truncation length.
        document_first: Build ``{document} <sep> {query}`` instead (input-order test).

    Returns:
        Tuple ``(cij, spans, token_ids)`` where ``cij`` is ``(n, n)``, ``spans`` gives the
        query/doc index sets, and ``token_ids`` is the input id list (for axis labels).
    """
    device = next(model.parameters()).device
    input_ids = tokenize_pair(
        tokenizer, query, document, separator=separator,
        max_length=max_length, document_first=document_first,
    ).to(device)
    spans = span_indices(input_ids, tokenizer.eos_token_id)
    n = spans.seq_len
    idx = torch.arange(n, dtype=torch.long, device=device)

    hidden_states = capture_hidden_states(model, input_ids)
    block = model.backbone.layers[layer]
    nhs = block.norm(hidden_states[layer].to(block.norm.weight.dtype))
    dec = compute_ABC(block.mixer, nhs)
    att = attention_block(dec.dA, dec.dB, dec.C, idx, idx)            # (n, n, d_inner)
    yij = token_contributions_block(
        att, dec.phi, dec.gate, block.mixer.out_proj.weight, idx, idx, D=dec.D
    )                                                                # diagonal skip included
    cij = cij_from_contributions(yij, method=cij_method)             # (n, n)
    return cij, spans, input_ids[0].tolist()


def kendall_tau(order_a: list[str], order_b: list[str]) -> float:
    """Kendall's τ-b between two rankings of the same item set (spec §6.2 null-query).

    Args:
        order_a: Item ids in ranked order (best first).
        order_b: Item ids in ranked order (best first); must be a permutation of ``order_a``.

    Returns:
        Kendall's τ-b in ``[-1, 1]``. ``1.0`` means identical orderings (rank-invariant);
        a material drop versus the real query means LaTIM recovered query sensitivity.
    """
    items = list(order_a)
    rank_b = {item: i for i, item in enumerate(order_b)}
    rank_a = {item: i for i, item in enumerate(order_a)}
    common = [it for it in items if it in rank_b]
    n = len(common)
    if n < 2:
        return 1.0
    concordant = discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_i, a_j = rank_a[common[i]], rank_a[common[j]]
            b_i, b_j = rank_b[common[i]], rank_b[common[j]]
            sign = (a_i - a_j) * (b_i - b_j)
            if sign > 0:
                concordant += 1
            elif sign < 0:
                discordant += 1
    total = n * (n - 1) / 2
    return (concordant - discordant) / total if total else 1.0

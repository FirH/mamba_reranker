"""Per-layer hidden-state capture for the LaTIM reranker.

LaTIM is a *post-hoc* decomposition: nothing is hooked mid-forward. The model is run
once with ``output_hidden_states=True`` and the **input** hidden state of every block is
cached. Every other quantity (Ā, B̄, C, Φ, the gate Z) is reconstructed offline from the
layer's own ``in_proj`` / ``conv1d`` / ``x_proj`` / ``dt_proj`` / ``A_log`` weights
(see :mod:`latim.decompose`). Because the reconstruction reads weights rather than
intermediate activations, it is **independent of whether the forward used the fused CUDA
kernels or the eager path** — only ``hidden_states`` is consumed, and HF returns those
identically on both paths.

``hidden_states[ℓ]`` is the *pre-norm* input to block ℓ (HF appends it to
``all_hidden_states`` before calling the block); :mod:`latim.decompose` re-applies
``block.norm`` exactly as :meth:`MambaBlock.forward` does.

Reference: Pitorro & Treviso, *LaTIM: Measuring Latent Token-to-Token Interactions in
Mamba Models*, ACL 2025 (arXiv:2502.15612); reference code ``deep-spin/latim``,
``src/models/mamba/interpretability_utils.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


@dataclass(frozen=True)
class Spans:
    """Token-index sets for a ``{query} <sep> {document}`` sequence.

    Attributes:
        query: Positions of the query tokens (before the separator).
        sep: Position of the ``<|endoftext|>`` separator.
        doc: Positions of the document tokens (after the separator).
        seq_len: Total (unpadded) sequence length.
    """

    query: list[int]
    sep: int
    doc: list[int]
    seq_len: int


def span_indices(input_ids: torch.Tensor, sep_token_id: int) -> Spans:
    """Locate the query / separator / document spans in a single sequence.

    Follows the established query-first causal convention ``{query} <sep> {document}``.
    Because the model is causal and the query precedes the document, document tokens
    ``i`` can attend back to query tokens ``j``; the query→document interaction therefore
    lives in entries ``C[i ∈ doc, j ∈ query]`` (spec §3).

    Args:
        input_ids: Tensor of shape ``(1, L)`` or ``(L,)`` (single, unpadded sequence).
        sep_token_id: Token id of the ``<|endoftext|>`` separator.

    Returns:
        A :class:`Spans` with the query, separator, and document index sets.

    Raises:
        ValueError: If the separator token is absent.
    """
    if input_ids.dim() == 2:
        if input_ids.shape[0] != 1:
            raise ValueError("span_indices expects a single sequence (batch size 1).")
        ids = input_ids[0]
    else:
        ids = input_ids
    positions = (ids == sep_token_id).nonzero(as_tuple=True)[0]
    if positions.numel() == 0:
        raise ValueError("Separator token <|endoftext|> not found in input_ids.")
    sep = int(positions[0].item())  # first separator marks the query/document boundary
    seq_len = int(ids.shape[0])
    query = list(range(sep))                 # everything strictly before the separator
    doc = list(range(sep + 1, seq_len))      # everything strictly after the separator
    if not doc:  # document fully truncated away — fall back to the separator position so the doc span is never empty
        doc = [sep]
    return Spans(query=query, sep=sep, doc=doc, seq_len=seq_len)


@torch.no_grad()
def capture_hidden_states(
    model: PreTrainedModel, input_ids: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """Run a single forward pass and return the per-block input hidden states.

    Args:
        model: A ``MambaForCausalLM`` (HF). The fused or eager path may be used — the
            decomposition downstream recomputes from weights, so the path is irrelevant.
        input_ids: Tensor of shape ``(1, L)`` already on the model's device.

    Returns:
        Tuple of length ``num_layers + 1``. ``hidden_states[ℓ]`` (for ``ℓ`` in
        ``[0, num_layers)``) is the *pre-norm* input to block ℓ, shape ``(1, L, D)``.
    """
    out = model(input_ids, output_hidden_states=True, use_cache=False)
    if out.hidden_states is None:
        raise RuntimeError(
            "model did not return hidden_states; ensure output_hidden_states=True is honoured."
        )
    return out.hidden_states


def tokenize_pair(
    tokenizer: PreTrainedTokenizerBase,
    query: str,
    document: str,
    *,
    separator: str = "<|endoftext|>",
    max_length: int = 512,
    document_first: bool = False,
) -> torch.Tensor:
    """Tokenize a ``(query, document)`` pair into ``input_ids`` of shape ``(1, L)``.

    Args:
        tokenizer: GPT-NeoX tokenizer shipped with the Mamba checkpoint.
        query: Query text.
        document: Document/passage text.
        separator: Separator string (``<|endoftext|>`` for GPT-NeoX).
        max_length: Right-side truncation length.
        document_first: If ``True`` build ``{document} <sep> {query}`` instead — used by
            the input-order ablation (spec §6.3); causality means only the second-placed
            span can attend to the first.

    Returns:
        ``input_ids`` tensor of shape ``(1, L)``.
    """
    if document_first:
        text = f"{document} {separator} {query}"
    else:
        text = f"{query} {separator} {document}"
    encoded = tokenizer(text, max_length=max_length, truncation=True, return_tensors="pt")
    return encoded["input_ids"]

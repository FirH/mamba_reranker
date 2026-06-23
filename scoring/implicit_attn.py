"""Rung-1 implicit-attention document scoring (faithful reconstruction from hooks).

This module adds the ``implicit_attn`` scoring mode described in
``docs/rung_1_implementation_spec.md``. It reconstructs Mamba's implicit
hidden-attention map per layer from the selectivity parameters the existing
forward hooks already capture, pools the attention-derived quantity over the
document span, and emits a per-(query, document) score in the format the existing
RRF fusion / evaluator consume.

Faithfulness (rung 1): the reconstruction includes the state-decay term ``Ā`` and
applies discretization — it is **not** a bare ``B_t·C_tᵀ`` proxy. It does not
modify the model forward pass and never enters ``selective_scan_cuda``.

Isolation: this module only *reads* the existing extractor/model (hooks, tokenizer,
static parameters) and reuses :class:`mamba_reranker.rrf.ReciprocalRankFusion` and
:meth:`mamba_reranker.scorer.PerMatrixRanker.rank_by` unchanged. No existing module
is modified beyond the single additive ``scoring_mode`` config flag.

Discretization conventions (committed; rung 2 reuses the reduction head verbatim):
  * Δ  = ``softplus(dt_proj(dt_raw))``            -> ``(b, L, d_inner)``   (decision 1)
  * Ā  = ``exp(Δ ⊙ A)``  (zero-order hold)        -> ``(b, L, d_inner, d_state)`` (decision 2)
  * B̄ = ``Δ ⊙ B_t``     (Euler / Mamba simpl.)   -> ``(b, L, d_inner, d_state)``

Pooled quantity (decisions 3 & 5): the *row-sum* / attend-to form. The linear
recurrence ``h_i = Ā_i ⊙ h_{i-1} + B̄_i`` is run forward over the full sequence;
at query position ``i`` the attention-derived quantity is ``y_i = C_i · h_i``
(contracted over ``d_state``). Causality is automatic (the state carries only
``j ≤ i``). The ``(L, L)`` attention matrix is never materialized; the scan is
``O(L · d_inner · d_state)``, flat in ``L``.

Reduction order (committed): ``y_i`` -> mean over ``d_inner`` channels -> per-token
scalar; then mean over document-span query positions -> per-(query, doc) scalar.

Numerical stability: with Δ > 0 and A < 0, ``Ā ∈ (0, 1]`` so the recurrence is
contractive; the running state accumulates ``Δ ⊙ A`` additively in the exponent and
no explicit cumulative product of ``exp()`` terms is ever formed (spec §3 note).

Reference (not depended on): Ali, Zimerman & Wolf, *The Hidden Attention of Mamba
Models*, ACL 2025 (arXiv:2403.01590).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.scorer import PerMatrixRanker

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mamba_reranker.extractor import MambaProjectionExtractor


# ---------------------------------------------------------------------------
# Rung-1 discretization (hook-derived). Rung 2 replaces *only* this step.
# ---------------------------------------------------------------------------


def reconstruct_delta(
    dt_raw: torch.Tensor,
    dt_proj_weight: torch.Tensor,
    dt_proj_bias: torch.Tensor | None,
) -> torch.Tensor:
    """Reconstruct the discretized Δ from the raw ``x_proj`` dt slice (decision 1).

    The captured ``x_proj`` slice is **pre-``dt_proj``, pre-softplus**. The faithful
    Δ is ``softplus(dt_proj(dt_raw))`` of shape ``(b, L, d_inner)`` — distinct from the
    ``dt_rank``-dim ``softplus``-only value the baseline ``split_x_proj`` returns.

    Args:
        dt_raw: ``(b, L, dt_rank)`` raw dt slice (pre-softplus, pre-projection).
        dt_proj_weight: ``dt_proj`` weight ``(d_inner, dt_rank)``.
        dt_proj_bias: ``dt_proj`` bias ``(d_inner,)`` or ``None``.

    Returns:
        Δ of shape ``(b, L, d_inner)``, post-``dt_proj`` and post-softplus.
    """
    delta_pre = F.linear(dt_raw, dt_proj_weight, dt_proj_bias)  # (b, L, d_inner)
    return F.softplus(delta_pre)


def discretize_from_hooks(
    dt_raw: torch.Tensor,
    B_t: torch.Tensor,
    A: torch.Tensor,
    dt_proj_weight: torch.Tensor,
    dt_proj_bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build discretized ``(Ā, B̄)`` from hook-captured selectivity parameters.

    This is the **rung-1-specific** step: it derives the discretized state-transition
    and input-projection tensors from quantities the forward hooks already capture.
    Rung 2 will produce ``(Ā, B̄)`` from inside the selective scan and feed them to the
    same :func:`pooled_attention_scan` head; nothing else changes between rungs.

    Args:
        dt_raw: ``(b, L, dt_rank)`` raw dt slice (pre-softplus, pre-projection).
        B_t: ``(b, L, d_state)`` continuous input-projection selection parameter.
        A: ``(d_inner, d_state)`` state matrix (``A = -exp(A_log)``, static).
        dt_proj_weight: ``dt_proj`` weight ``(d_inner, dt_rank)``.
        dt_proj_bias: ``dt_proj`` bias ``(d_inner,)`` or ``None``.

    Returns:
        Tuple ``(A_bar, B_bar)`` each of shape ``(b, L, d_inner, d_state)``.
    """
    delta = reconstruct_delta(dt_raw, dt_proj_weight, dt_proj_bias)  # (b, L, d_inner)
    # A enters here and only here (decision 2): Ā = exp(Δ ⊙ A), broadcasting
    # delta (b, L, d_inner, 1) against A (d_inner, d_state).
    A_bar = torch.exp(delta.unsqueeze(-1) * A)                 # (b, L, d_inner, d_state)
    # B̄ = Δ ⊙ B_t : outer product of delta (..., d_inner, 1) and B_t (..., 1, d_state).
    B_bar = delta.unsqueeze(-1) * B_t.unsqueeze(-2)            # (b, L, d_inner, d_state)
    return A_bar, B_bar


# ---------------------------------------------------------------------------
# Shared reduction head (rung 2 imports this UNCHANGED).
# ---------------------------------------------------------------------------


def pooled_attention_scan(
    C_t: torch.Tensor,
    A_bar: torch.Tensor,
    B_bar: torch.Tensor,
    doc_mask: torch.Tensor,
) -> torch.Tensor:
    """Fused forward scan + document-span pooling + reduction to a per-sample scalar.

    Standalone head shared by both rungs. Runs the linear recurrence
    ``h_i = Ā_i ⊙ h_{i-1} + B̄_i`` forward over the sequence, contracts the running
    state with ``C_i`` to obtain ``y_i = C_i · h_i``, reduces over ``d_inner`` and pools
    over document-span query positions (committed reduction order). The ``(L, L)``
    attention matrix is never formed; only an ``(b, d_inner, d_state)`` state persists,
    so memory is flat in ``L``.

    Args:
        C_t: ``(b, L, d_state)`` output-projection selection parameter.
        A_bar: ``(b, L, d_inner, d_state)`` discretized state transition.
        B_bar: ``(b, L, d_inner, d_state)`` discretized input projection.
        doc_mask: ``(b, L)`` boolean mask selecting document-span query positions to pool.

    Returns:
        ``(b,)`` per-sample relevance scalar.
    """
    batch, seq_len, d_inner, d_state = A_bar.shape
    dtype = torch.float32  # accumulate in float32 for stability regardless of model dtype
    h = torch.zeros(batch, d_inner, d_state, dtype=dtype, device=A_bar.device)

    mask_f = doc_mask.to(dtype)                                # (b, L)
    score_sum = torch.zeros(batch, dtype=dtype, device=A_bar.device)

    C_f = C_t.to(dtype)
    A_f = A_bar.to(dtype)
    B_f = B_bar.to(dtype)

    for i in range(seq_len):
        # Linear-recurrence step: state carries only positions j <= i (causal by
        # construction). No cumulative product of exp() terms is ever materialized.
        h = A_f[:, i] * h + B_f[:, i]                          # (b, d_inner, d_state)
        # y_i = C_i · h_i, contracted over d_state -> (b, d_inner).
        y_i = (C_f[:, i].unsqueeze(1) * h).sum(dim=-1)         # (b, d_inner)
        s_i = y_i.mean(dim=-1)                                 # (b,)  mean over d_inner
        score_sum = score_sum + s_i * mask_f[:, i]            # pool only doc-span positions

    count = mask_f.sum(dim=1).clamp(min=1.0)                   # (b,)
    return score_sum / count


# ---------------------------------------------------------------------------
# Per-query scorer (reads the extractor read-only; fuses 48 layers by RRF).
# ---------------------------------------------------------------------------


class ImplicitAttnScorer:
    """Score a query's candidates via per-layer implicit attention, fused by RRF.

    For each selected layer the scorer captures the full per-token ``x_proj`` sequences
    (via the existing extractor hooks), reconstructs ``(Ā, B̄)``, runs
    :func:`pooled_attention_scan`, and ranks documents by the resulting scalar. The
    per-layer rankings are fused with :class:`~mamba_reranker.rrf.ReciprocalRankFusion`
    (spec §4) into a single ``{doc_id: score}`` mapping consumed by the evaluator.
    """

    def __init__(self, extractor: MambaProjectionExtractor, *, rrf_k: int = 60) -> None:
        """Initialize the scorer.

        Args:
            extractor: A configured :class:`~mamba_reranker.extractor.MambaProjectionExtractor`
                (used read-only: tokenizer, hooks, static parameters).
            rrf_k: RRF damping constant for fusing the per-layer rankings.
        """
        self.extractor = extractor
        self.model = extractor.model
        self.fuser = ReciprocalRankFusion(k=rrf_k)
        self._static: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}

    def _layer_static(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Fetch (and cache) static ``(A, dt_proj_weight, dt_proj_bias)`` for a layer."""
        if idx not in self._static:
            mixer = self.model.backbone.layers[idx].mixer
            A = -torch.exp(mixer.A_log.float())               # (d_inner, d_state)
            weight = mixer.dt_proj.weight.float()             # (d_inner, dt_rank)
            bias = mixer.dt_proj.bias
            bias = bias.float() if bias is not None else None
            self._static[idx] = (A, weight, bias)
        return self._static[idx]

    @staticmethod
    def _build_doc_mask(
        batch: int,
        seq_len: int,
        sep_positions: list[int],
        seq_lengths: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Boolean ``(b, L)`` mask over document-span positions ``[sep+1, seq_len)``.

        Mirrors the baseline doc-span convention (``_pool_document_span_batch``): the
        query span and separator are excluded; an empty span falls back to the last token.
        """
        mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
        for i in range(batch):
            start = sep_positions[i] + 1
            end = int(seq_lengths[i])
            if start >= end:
                start = max(0, end - 1)
            mask[i, start:end] = True
        return mask

    @torch.no_grad()
    def score_query(
        self, query: str, candidates: list[tuple[str, str]]
    ) -> dict[str, float]:
        """Score one query's candidate pool; return ``{doc_id: rrf_score}``.

        Args:
            query: Query text.
            candidates: ``[(doc_id, document_text), ...]`` (e.g. top-100 BM25).

        Returns:
            ``{doc_id: rrf_score}`` fused across the selected layers (higher = better).
        """
        if not candidates:
            return {}

        ext = self.extractor
        dt_rank, d_state = ext.dt_rank, ext.d_state
        layer_indices = ext.layer_indices
        batch_size = getattr(ext, "batch_size", 1)

        # Accumulate one scalar per (layer, doc_id) across batches.
        per_layer_scores: dict[int, dict[str, float]] = {idx: {} for idx in layer_indices}

        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            doc_ids = [doc_id for doc_id, _ in chunk]
            documents = [doc for _, doc in chunk]

            input_ids, attention_mask = ext.tokenize_batch(query, documents)
            input_ids = input_ids.to(ext.device)
            attention_mask = attention_mask.to(ext.device)

            sep_positions = ext._find_sep_batch(input_ids)
            seq_lengths = [int(s) for s in attention_mask.sum(dim=1).tolist()]

            batch_n, seq_len = input_ids.shape
            doc_mask = self._build_doc_mask(
                batch_n, seq_len, sep_positions, seq_lengths, ext.device
            )

            storage = ext._capture(input_ids)  # {idx: (b, L, dt_rank + 2*d_state)}

            for idx in layer_indices:
                x_proj_out = storage[idx].float()
                dt_raw, B_t, C_t = torch.split(
                    x_proj_out, [dt_rank, d_state, d_state], dim=-1
                )
                A, weight, bias = self._layer_static(idx)
                A_bar, B_bar = discretize_from_hooks(dt_raw, B_t, A, weight, bias)
                scores = pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)  # (b,)
                for i, doc_id in enumerate(doc_ids):
                    per_layer_scores[idx][doc_id] = float(scores[i].item())

        # Per-layer ranking (deterministic tie-break) -> RRF across the 48 layers.
        rankings: dict[str, dict[str, int]] = {
            str(idx): PerMatrixRanker.rank_by(per_layer_scores[idx])
            for idx in layer_indices
        }
        return self.fuser.fuse(rankings)


def build_scorer_if_enabled(
    config: dict, extractor: MambaProjectionExtractor
) -> ImplicitAttnScorer | None:
    """Return an :class:`ImplicitAttnScorer` iff ``scoring_mode == "implicit_attn"``.

    This is the consumer of the single additive ``scoring_mode`` config flag (spec §6).
    For any other value (including the default ``"baseline"``) it returns ``None`` and
    this module contributes nothing, leaving baseline behavior byte-identical.

    Args:
        config: Loaded config dict.
        extractor: A configured extractor to wrap if the mode is enabled.

    Returns:
        An :class:`ImplicitAttnScorer`, or ``None`` if the mode is not ``implicit_attn``.
    """
    if config.get("scoring_mode", "baseline") != "implicit_attn":
        return None
    rrf_k = int(config.get("rrf", {}).get("k", 60)) if isinstance(config.get("rrf"), dict) else 60
    return ImplicitAttnScorer(extractor, rrf_k=rrf_k)

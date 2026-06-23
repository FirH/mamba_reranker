"""Rung-2 in-scan capture: fidelity-robustness control for rung 1.

Single moving variable vs rung 1: the *source* of the discretized Ā/B̄.

Rung 1 re-derives Ā/B̄ outside the scan by applying ``dt_proj`` + softplus to the
raw ``x_proj`` Δ-slice it already captures.  Rung 2 captures the model's actual
``dt_proj(time_step)`` output directly from inside ``MambaMixer.slow_forward`` —
the value that the sequential scan itself uses — by registering a
``register_forward_hook`` on the ``dt_proj`` ``nn.Linear`` submodule.  Everything
downstream (axis conventions, ``pooled_attention_scan``, RRF) is imported from rung 1
unchanged.

The expected result is that both rungs produce bit-identical discretized selectivity
parameters, confirming that rung 1's re-derivation is faithful and that the
DOCUMENT_SIDE_BIAS finding is not an artifact of an outside-scan approximation.

Isolation:
  - Never used unless ``scoring_mode == "implicit_attn_rung2"``.
  - Does NOT call ``extractor._capture`` — registers its own hooks and runs the full
    forward pass (no ``StopForwardException``).
  - Hooks are read-only: ``output.detach()`` does not modify the model computation.
  - ``dt_proj`` hook fires only on the eager (sequential) path.  If the fused CUDA
    kernel path is active, the hook is silent and the scorer hard-errors.

References: Ali, Zimerman & Wolf, *The Hidden Attention of Mamba Models*, ACL 2025.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.scorer import PerMatrixRanker
from scoring.implicit_attn import pooled_attention_scan

if TYPE_CHECKING:  # pragma: no cover
    from mamba_reranker.extractor import MambaProjectionExtractor

# Exposed for the spec §6.3 identity assertion: rung-2 uses the SAME pooling
# function object as rung 1.
_pooling_fn = pooled_attention_scan


# ---------------------------------------------------------------------------
# Capture hooks (read-only — do NOT alter module outputs)
# ---------------------------------------------------------------------------


def _make_xproj_hook(storage: dict, idx: int):
    """Capture ``x_proj`` output without aborting the forward pass."""

    def hook(module: torch.nn.Module, input: tuple, output: torch.Tensor) -> None:
        storage[idx] = output.detach()

    return hook


def _make_dtproj_hook(storage: dict, idx: int, fired: dict):
    """Capture ``dt_proj`` output (pre-softplus, pre-transpose).

    The hook fires when ``self.dt_proj(time_step)`` is called inside
    ``MambaMixer.slow_forward`` (line 317 of the HF transformers source).  The
    output has shape ``(b, L, d_inner)`` — same axis order as rung-1's delta —
    so no permutation is needed before discretization.

    The hook will NOT fire on the fused-CUDA path (which uses
    ``dt_proj.weight @ time_step`` bypassing ``nn.Module.__call__``), making hook
    silence the eager-path guard signal.
    """

    def hook(module: torch.nn.Module, input: tuple, output: torch.Tensor) -> None:
        storage[idx] = output.detach()  # (b, L, d_inner), pre-softplus
        fired[idx] = True

    return hook


# ---------------------------------------------------------------------------
# Scorer
# ---------------------------------------------------------------------------


class ImplicitAttnRung2Scorer:
    """Score a query's candidates via in-scan-captured Ā/B̄, fused by RRF.

    Registers ``x_proj`` and ``dt_proj`` hooks on all selected layers, runs the
    **full** forward pass (no ``StopForwardException``), then for each layer:
    computes Δ from the captured ``dt_proj`` output, derives Ā/B̄, and calls
    :func:`~scoring.implicit_attn.pooled_attention_scan` (same function reference
    as rung 1) to pool over the document span.  The 48 per-layer rankings are fused
    with :class:`~mamba_reranker.rrf.ReciprocalRankFusion`.
    """

    def __init__(self, extractor: MambaProjectionExtractor, *, rrf_k: int = 60) -> None:
        self.extractor = extractor
        self.model = extractor.model
        self.fuser = ReciprocalRankFusion(k=rrf_k)
        self._A_cache: dict[int, torch.Tensor] = {}

    def _layer_A(self, idx: int) -> torch.Tensor:
        """Return (and cache) A = -exp(A_log) for layer ``idx``."""
        if idx not in self._A_cache:
            mixer = self.model.backbone.layers[idx].mixer
            self._A_cache[idx] = -torch.exp(mixer.A_log.float())  # (d_inner, d_state)
        return self._A_cache[idx]

    @staticmethod
    def _build_doc_mask(
        batch: int,
        seq_len: int,
        sep_positions: list[int],
        seq_lengths: list[int],
        device: torch.device,
    ) -> torch.Tensor:
        """Boolean ``(b, L)`` mask over document-span positions ``[sep+1, seq_len)``.

        Identical logic to rung 1's ``ImplicitAttnScorer._build_doc_mask`` — ensuring
        the spec §6.6 span-alignment guarantee holds.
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

        Registers read-only hooks on every layer's ``x_proj`` and ``dt_proj``,
        runs the **full** forward pass, then processes captured tensors per-layer
        (pool-then-discard) to stay within rung-1's memory footprint.
        """
        if not candidates:
            return {}

        ext = self.extractor
        dt_rank, d_state = ext.dt_rank, ext.d_state
        layer_indices = ext.layer_indices
        batch_size = getattr(ext, "batch_size", 1)

        per_layer_scores_all: dict[int, dict[str, float]] = {
            idx: {} for idx in layer_indices
        }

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

            x_proj_storage: dict[int, torch.Tensor] = {}
            dt_proj_storage: dict[int, torch.Tensor] = {}
            fired: dict[int, bool] = {}

            handles = []
            for idx in layer_indices:
                mixer = self.model.backbone.layers[idx].mixer
                handles.append(
                    mixer.x_proj.register_forward_hook(
                        _make_xproj_hook(x_proj_storage, idx)
                    )
                )
                handles.append(
                    mixer.dt_proj.register_forward_hook(
                        _make_dtproj_hook(dt_proj_storage, idx, fired)
                    )
                )

            try:
                self.model(input_ids, use_cache=False)
            finally:
                for h in handles:
                    h.remove()

            # Eager-path guard: dt_proj hook fires only in slow_forward.
            if len(fired) < len(layer_indices):
                missing = [idx for idx in layer_indices if idx not in fired]
                raise RuntimeError(
                    f"dt_proj hooks did not fire for layers {missing}. "
                    "The fused CUDA kernel path may be active — rung 2 requires "
                    "the sequential (eager) path. Run without mamba-ssm / "
                    "causal-conv1d fused kernels."
                )

            # Process per-layer, pool-then-discard (never holds all 48 A_bar/B_bar
            # tensors simultaneously).
            for idx in layer_indices:
                x = x_proj_storage.pop(idx).float()  # free after use
                _, B_t, C_t = torch.split(x, [dt_rank, d_state, d_state], dim=-1)

                # delta: softplus applied to dt_proj output captured inside the scan.
                # Shape (b, L, d_inner) — same axis order as rung-1's delta,
                # so discretization below needs no permutation.
                delta = F.softplus(dt_proj_storage.pop(idx).float())  # free dt storage

                A = self._layer_A(idx)                               # (d_inner, d_state)
                A_bar = torch.exp(delta.unsqueeze(-1) * A)           # (b, L, d_inner, d_state)
                B_bar = delta.unsqueeze(-1) * B_t.unsqueeze(-2)      # (b, L, d_inner, d_state)

                # Call rung-1's pooling head: same function reference (spec §6.3).
                scores = pooled_attention_scan(C_t, A_bar, B_bar, doc_mask)
                del A_bar, B_bar  # free the two large tensors immediately

                for i, doc_id in enumerate(doc_ids):
                    per_layer_scores_all[idx][doc_id] = float(scores[i].item())

        rankings = {
            str(idx): PerMatrixRanker.rank_by(per_layer_scores_all[idx])
            for idx in layer_indices
        }
        return self.fuser.fuse(rankings)


# ---------------------------------------------------------------------------
# Config-flag entry point
# ---------------------------------------------------------------------------


def build_rung2_scorer_if_enabled(
    config: dict, extractor: MambaProjectionExtractor
) -> ImplicitAttnRung2Scorer | None:
    """Return a scorer iff ``scoring_mode == "implicit_attn_rung2"``, else ``None``.

    When the mode is not ``implicit_attn_rung2`` this function returns ``None``
    and this module is never imported, leaving the model's forward pass completely
    untouched.
    """
    if config.get("scoring_mode", "baseline") != "implicit_attn_rung2":
        return None
    rrf_k = (
        int(config.get("rrf", {}).get("k", 60))
        if isinstance(config.get("rrf"), dict)
        else 60
    )
    return ImplicitAttnRung2Scorer(extractor, rrf_k=rrf_k)

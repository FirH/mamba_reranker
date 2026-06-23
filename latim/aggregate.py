"""Scalar interaction score ``C_ij`` from token contributions ``yij`` (spec §2d).

Two branches are ported from the reference ``compute_alti_score``:

  * ``"c2"`` — **LaTIM (ℓ₂)**, reference key ``contribs-c2``. ``C_ij = ‖yij‖₂`` over the
    ``d_model`` dimension. This is the spec default (best Mamba-1 faithfulness, Table 2).
  * ``"alti"`` — **LaTIM (ALTI)**, reference key ``alti``. Distance of each contribution
    from the full layer output ``y_i = Σ_j yij``, rectified and row-normalized (Eq. 6).

``"c1"`` (ℓ₁) is included for the aggregator ablation (spec §6.5).

Reference: Pitorro & Treviso, *LaTIM*, ACL 2025 (arXiv:2502.15612).
"""

from __future__ import annotations

import torch

CIJ_METHODS = ("c2", "c1", "alti")


def cij_from_contributions(yij: torch.Tensor, method: str = "c2") -> torch.Tensor:
    """Collapse per-token contributions ``yij`` to a scalar ``C_ij`` matrix (spec §2d).

    Args:
        yij: Token contributions ``(R, Q, d_model)`` from
            :func:`latim.contribs.token_contributions_block`.
        method: ``"c2"`` (ℓ₂, default), ``"c1"`` (ℓ₁), or ``"alti"`` (row-normalized
            distance-from-output, Eq. 6).

    Returns:
        ``C_ij`` of shape ``(R, Q)``.

    Raises:
        ValueError: If ``method`` is not one of :data:`CIJ_METHODS`.
    """
    yij = yij.float()
    if method == "c2":
        return torch.linalg.vector_norm(yij, ord=2, dim=2)        # ‖yij‖₂ ; (R, Q)
    if method == "c1":
        return torch.linalg.vector_norm(yij, ord=1, dim=2)        # ‖yij‖₁ ; (R, Q)
    if method == "alti":
        # y_i = Σ_j T_i(x_j) is the reconstructed layer output at row i.
        y = yij.sum(dim=1)                                        # (R, d_model)
        distances = torch.linalg.vector_norm(
            y.unsqueeze(1) - yij, ord=1, dim=2
        )                                                         # ‖y_i − T_i(x_j)‖₁ ; (R, Q)
        y_norm = torch.linalg.vector_norm(y, ord=1, dim=1, keepdim=True)  # (R, 1)
        cij = torch.relu(-distances + y_norm)                    # rectify (Eq. 6)
        return cij / (cij.sum(dim=1, keepdim=True) + 1e-6)       # row-normalize
    raise ValueError(f"Unknown C_ij method {method!r}; expected one of {CIJ_METHODS}.")

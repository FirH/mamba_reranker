"""LaTIM token contributions ``T_i(x_j)`` — the default (full-conv) path (spec §2c).

The reference's *default* contribution function does **not** unfold the conv into ``w=4``
taps; it uses the per-position post-activation input Φ directly (the tap-window form in
Eq. 21 lives only in the ``*_manual_convs_*`` variants and is not used here). For a
destination ``i`` and source ``j``::

    T_i(x_j) = W_oᵀ ( Z_i ⊙ [ att[:, i, j] ⊙ Φ_j  +  δ_{ij} · D ⊙ Φ_j ] )

shape ``(d_model,)``. The skip term ``D ⊙ Φ_j`` is added **only on the diagonal**
``i == j`` (self-interaction); for the off-diagonal ``Doc × Query`` block that the
reranker scores it never fires, so ``D`` is harmless there (spec §2c note).

Reference: Pitorro & Treviso, *LaTIM*, ACL 2025 (arXiv:2502.15612).
"""

from __future__ import annotations

import torch


def token_contributions_block(
    att: torch.Tensor,
    phi: torch.Tensor,
    gate: torch.Tensor,
    out_proj_weight: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    D: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reconstruct ``T_i(x_j)`` for a ``rows × cols`` block (spec §2c, default path).

    Args:
        att: Implicit-attention block ``(R, Q, d_inner)`` from
            :func:`latim.decompose.attention_block`.
        phi: Φ, shape ``(L, d_inner)``.
        gate: Z = SiLU(z), shape ``(L, d_inner)``.
        out_proj_weight: ``out_proj.weight``, shape ``(d_model, d_inner)``.
        rows: Destination positions ``i``, shape ``(R,)``.
        cols: Source positions ``j``, shape ``(Q,)``.
        D: Optional skip parameter ``(d_inner,)``. If given, the diagonal skip
            ``D ⊙ Φ_j`` is added wherever ``rows[r] == cols[q]``. Pass ``None`` for the
            off-diagonal ``Doc × Query`` reranking block (the skip never applies there).

    Returns:
        ``yij`` of shape ``(R, Q, d_model)``.
    """
    phi = phi.float()
    gate = gate.float()
    out_proj_weight = out_proj_weight.float()

    phi_j = phi.index_select(0, cols)                # (Q, d_inner)
    z_i = gate.index_select(0, rows)                 # (R, d_inner)

    ssm = att * phi_j.unsqueeze(0)                   # att ⊙ Φ_j ; (R, Q, d_inner)
    if D is not None:
        # Diagonal-only skip term D ⊙ Φ_j wherever i == j.
        diag = (rows[:, None] == cols[None, :])      # (R, Q) bool
        skip = (D.float() * phi_j).unsqueeze(0) * diag.unsqueeze(-1)  # (R, Q, d_inner)
        ssm = ssm + skip

    path = ssm * z_i.unsqueeze(1)                    # gate at destination i; (R, Q, d_inner)
    yij = path @ out_proj_weight.t()                 # W_oᵀ path; (R, Q, d_model)
    return yij

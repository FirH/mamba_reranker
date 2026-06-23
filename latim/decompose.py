"""LaTIM Mamba-1 decomposition: reconstruct Ā/B̄/C/Φ/Z and the implicit-attention map.

Ports §2a (``compute_ABC``) and §2b (``compute_att_matrix``, Eq. 15, log-space) of the
implementation spec, matched to the reference ``interpretability_utils.py``. Everything
is recomputed in plain PyTorch from a layer's own weights given that layer's normed input
hidden state — no mid-forward hooks, no selective-scan kernel.

Discretization (ZOH / Euler, matched to the reference and to the existing rung-1 path in
``scoring.implicit_attn``):
  * Δ  = softplus(dt_proj(Δ_pre))            -> (1, L, d_inner)
  * Ā  = exp(Δ ⊙ A)                          -> (1, L, d_inner, d_state)   A = -exp(A_log)
  * B̄  = Δ ⊙ B                               -> (1, L, d_inner, d_state)   plain Δ·B (no
                                                (exp(ΔA)−1)/A correction; spec §2a)

The implicit-attention scalar per channel ``d`` and pair ``(i, j)`` is (spec §2b):

    att[d, i, j] = Σ_r  c_i[r] · (∏_{k=j+1..i} Ā_k[d, r]) · B̄_j[d, r]

The ``∏ Ā`` is done in log space via a cumulative sum of ``log Ā`` (spec §5), and only the
requested ``rows × cols`` block is materialized — for reranking this is ``Doc × Query``,
which is tiny because ``|Query| ≪ |Doc|`` (spec §5).

Reference: Pitorro & Treviso, *LaTIM*, ACL 2025 (arXiv:2502.15612).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class LayerDecomposition:
    """Reconstructed per-layer quantities for one sequence (batch size 1, squeezed).

    Attributes:
        dA: Discretized Ā, shape ``(L, d_inner, d_state)``.
        dB: Discretized B̄ = Δ·B, shape ``(L, d_inner, d_state)``.
        C: Output-projection selector C, shape ``(L, d_state)``.
        phi: Post-conv post-SiLU selective input Φ, shape ``(L, d_inner)``.
        gate: Gate Z = SiLU(in_proj z-branch), shape ``(L, d_inner)``.
        D: Skip parameter, shape ``(d_inner,)``.
    """

    dA: torch.Tensor
    dB: torch.Tensor
    C: torch.Tensor
    phi: torch.Tensor
    gate: torch.Tensor
    D: torch.Tensor


@torch.no_grad()
def compute_ABC(mixer: torch.nn.Module, nhs: torch.Tensor) -> LayerDecomposition:
    """Reconstruct Ā, B̄, C, Φ, and the gate Z for one layer (spec §2a).

    Mirrors the HF ``MambaMixer.slow_forward`` ordering exactly: ``in_proj`` →
    chunk into ``(x, z)`` → depthwise causal ``conv1d`` (sliced to ``L``) → SiLU (``act``)
    → ``x_proj`` → split → ``dt_proj`` + softplus → discretize. The gate is
    ``Z = act(z)`` (HF applies ``scan_output * act(gate)`` after the scan).

    Args:
        mixer: ``model.backbone.layers[ℓ].mixer`` (HF ``MambaMixer``).
        nhs: Normed layer input ``layer.norm(hidden_states[ℓ])``, shape ``(1, L, D)``.

    Returns:
        A :class:`LayerDecomposition` (all tensors float32, batch dim squeezed away).
    """
    seq_len = nhs.shape[1]
    nhs = nhs.float()

    # in_proj -> (1, L, 2*d_inner); chunk last dim into selective branch x and gate z.
    # HF transposes then chunks dim=1; chunking dim=-1 before transpose is equivalent.
    xz = F.linear(nhs, mixer.in_proj.weight.float(),
                  mixer.in_proj.bias.float() if mixer.in_proj.bias is not None else None)
    x, z = xz.chunk(2, dim=-1)                       # x, z: (1, L, d_inner)

    # Depthwise causal conv expects (B, d_inner, L); slice off the right padding, then SiLU.
    x_conv = mixer.conv1d(x.transpose(1, 2).contiguous())[..., :seq_len]  # (1, d_inner, L)
    phi = mixer.act(x_conv).transpose(1, 2)          # Φ = SiLU(conv(x)); (1, L, d_inner)

    # x_proj -> split into (Δ_pre, B, C). x_proj has no bias.
    x_dbl = F.linear(phi, mixer.x_proj.weight.float())          # (1, L, dt_rank + 2*d_state)
    dt_rank = mixer.dt_proj.in_features
    d_state = mixer.A_log.shape[1]
    dt_pre, B, C = torch.split(x_dbl, [dt_rank, d_state, d_state], dim=-1)

    # Δ = softplus(dt_proj(Δ_pre)); dt_proj carries a bias.
    delta = F.softplus(
        F.linear(dt_pre, mixer.dt_proj.weight.float(), mixer.dt_proj.bias.float())
    )                                                # (1, L, d_inner)

    A = -torch.exp(mixer.A_log.float())              # (d_inner, d_state)
    dA = torch.exp(delta.unsqueeze(-1) * A)          # Ā = exp(Δ⊙A); (1, L, d_inner, d_state)
    dB = delta.unsqueeze(-1) * B.unsqueeze(-2)       # B̄ = Δ⊙B;     (1, L, d_inner, d_state)
    gate = mixer.act(z)                              # Z = SiLU(z);  (1, L, d_inner)

    return LayerDecomposition(
        dA=dA.squeeze(0),
        dB=dB.squeeze(0),
        C=C.squeeze(0),
        phi=phi.squeeze(0),
        gate=gate.squeeze(0),
        D=mixer.D.float(),
    )


def attention_block(
    dA: torch.Tensor,
    dB: torch.Tensor,
    C: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> torch.Tensor:
    """Implicit-attention block ``att[r, q, d]`` for ``rows × cols`` pairs (spec §2b).

    Computes, per destination row ``i = rows[r]`` and source col ``j = cols[q]`` with
    ``j ≤ i``::

        att[r, q, d] = Σ_state  C[i] · exp(Σ_{k=j+1..i} log Ā_k[d]) · B̄_j[d]

    The state-decay product ``∏ Ā`` is evaluated in log space (cumulative sum of
    ``log Ā``; spec §5) so it never underflows. The state dim ``r∈[d_state]`` is
    contracted; the channel dim ``d∈[d_inner]`` is carried forward (collapsed only later
    by the ℓ₂ norm in :mod:`latim.aggregate`).

    Pairs with ``cols[q] > rows[r]`` violate causality and are zeroed.

    Args:
        dA: Ā, shape ``(L, d_inner, d_state)``.
        dB: B̄, shape ``(L, d_inner, d_state)``.
        C: shape ``(L, d_state)``.
        rows: Long tensor of destination positions ``i``, shape ``(R,)``.
        cols: Long tensor of source positions ``j``, shape ``(Q,)``.

    Returns:
        Tensor ``(R, Q, d_inner)``.
    """
    dA = dA.float()
    dB = dB.float()
    C = C.float()

    # cum[t] = Σ_{k=0..t} log Ā_k  -> ∏_{k=j+1..i} Ā_k = exp(cum[i] - cum[j]) for i > j.
    log_dA = torch.log(dA.clamp_min(1e-12))          # (L, d_inner, d_state); ≤ 0 since Ā∈(0,1]
    cum = torch.cumsum(log_dA, dim=0)                # (L, d_inner, d_state)

    cum_i = cum.index_select(0, rows)                # (R, d_inner, d_state)
    cum_j = cum.index_select(0, cols)                # (Q, d_inner, d_state)
    # cum is non-increasing (Σ log Ā, each term ≤ 0), so for causal pairs (i ≥ j) the
    # exponent is ≤ 0. Non-causal pairs (i < j) give a positive exponent that would
    # overflow to +inf and then poison the masked-out entries via inf·0 = NaN; clamp the
    # exponent to ≤ 0 first (a no-op on causal pairs) to keep the full matrix finite.
    log_a = (cum_i.unsqueeze(1) - cum_j.unsqueeze(0)).clamp_max(0.0)
    a_slice = torch.exp(log_a)                       # (R, Q, d_inner, d_state) ∈ (0, 1]

    b_j = dB.index_select(0, cols)                   # (Q, d_inner, d_state)
    c_i = C.index_select(0, rows)                    # (R, d_state)

    # att = Σ_state C_i ⊙ a_slice ⊙ B̄_j ; broadcast c_i over channels, b_j over rows.
    att = (a_slice * b_j.unsqueeze(0) * c_i[:, None, None, :]).sum(dim=-1)  # (R, Q, d_inner)

    # Zero out non-causal pairs (cols[q] > rows[r]).
    causal = (rows[:, None] >= cols[None, :])        # (R, Q) bool
    att = att * causal.unsqueeze(-1)
    return att

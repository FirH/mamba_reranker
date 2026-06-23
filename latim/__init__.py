"""LaTIM per-query token-interaction reranking on a frozen Mamba-370M.

Training-free, post-hoc decomposition of Mamba-1's latent token-to-token interactions
(Pitorro & Treviso, *LaTIM*, ACL 2025, arXiv:2502.15612) repurposed as a document
reranker. One forward pass per ``(query, document)`` pair caches the per-layer input
hidden states; the implicit query→document interaction is reconstructed offline and
scored on the ``Doc × Query`` block. Documents are ranked by ``argsort`` of one scalar —
there is **no RRF** anywhere (spec §3, §7).

Modules:
  * :mod:`latim.capture`   — single forward pass; per-layer hidden states; span indexing.
  * :mod:`latim.decompose` — ``compute_ABC`` (§2a) and the implicit-attention block (§2b).
  * :mod:`latim.contribs`  — token contributions ``T_i(x_j)`` (§2c, default conv path).
  * :mod:`latim.aggregate` — ``C_ij`` scalar (ℓ₂ / ℓ₁ / ALTI) (§2d).
  * :mod:`latim.rerank`    — Doc×Query block aggregate → per-doc scalar → argsort (§3).
  * :mod:`latim.validate`  — heatmap, null-query Kendall τ, input-order, layer sweep (§6).
"""

from latim.aggregate import cij_from_contributions
from latim.capture import Spans, capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import LayerDecomposition, attention_block, compute_ABC
from latim.rerank import (
    LatimReranker,
    block_aggregate,
    combine_layers,
    latim_layer_scores,
)
from latim.validate import full_cij_matrix, kendall_tau

__all__ = [
    "LatimReranker",
    "LayerDecomposition",
    "Spans",
    "attention_block",
    "block_aggregate",
    "capture_hidden_states",
    "cij_from_contributions",
    "combine_layers",
    "compute_ABC",
    "full_cij_matrix",
    "kendall_tau",
    "latim_layer_scores",
    "span_indices",
    "token_contributions_block",
    "tokenize_pair",
]

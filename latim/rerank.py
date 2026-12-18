"""Per-query LaTIM reranking: Doc×Query block → per-doc scalar → argsort (no RRF).

Ties together :mod:`latim.capture`, :mod:`latim.decompose`, :mod:`latim.contribs`, and
:mod:`latim.aggregate`. For each ``(query, document)`` pair: one forward pass caches the
per-layer input hidden states, then each target layer is decomposed and the implicit
interaction is scored only on the ``Doc × Query`` block ``{ C[i, j] : i ∈ Doc, j ∈ Query }``
(spec §3). The block is reduced to one scalar per document; per-layer scalars are combined
(mean over a layer pool, or a single chosen layer); documents are ranked by
``argsort(score, descending)``. **There is no RRF anywhere in this pipeline** (spec §3, §7).

Reference: Pitorro & Treviso, *LaTIM*, ACL 2025 (arXiv:2502.15612).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import torch

from latim.aggregate import cij_from_contributions
from latim.capture import Spans, capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import attention_block, compute_ABC

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

BLOCK_AGGREGATORS = ("mean", "sum", "max_mean", "topk_mean")


def block_aggregate(cij: torch.Tensor, mode: str = "mean", *, topk: int = 5) -> float:
    """Reduce a ``Doc × Query`` interaction block to one scalar (spec §3).

    Args:
        cij: ``(|Doc|, |Query|)`` interaction matrix (rows = doc tokens, cols = query
            tokens).
        mode: ``"mean"`` (default), ``"sum"``, ``"max_mean"`` (each doc token's strongest
            query link, then mean over doc tokens), or ``"topk_mean"`` (mean of the
            top-``k`` entries).
        topk: ``k`` for ``"topk_mean"``.

    Returns:
        Scalar document score (higher = more query→document interaction).

    Raises:
        ValueError: If ``mode`` is not one of :data:`BLOCK_AGGREGATORS`.
    """
    cij = cij.float()
    if cij.numel() == 0:
        return 0.0
    if mode == "mean":
        return float(cij.mean().item())
    if mode == "sum":
        return float(cij.sum().item())
    if mode == "max_mean":
        return float(cij.max(dim=1).values.mean().item())  # strongest query link per doc token
    if mode == "topk_mean":
        flat = cij.reshape(-1)
        k = min(topk, flat.numel())
        return float(flat.topk(k).values.mean().item())
    raise ValueError(f"Unknown block aggregator {mode!r}; expected one of {BLOCK_AGGREGATORS}.")


@torch.no_grad()
def latim_layer_scores(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    spans: Spans,
    layers: list[int],
    *,
    cij_method: str = "c2",
    block_mode: str = "mean",
    topk: int = 5,
    scorer: Literal["latim", "attonly"] = "latim",
) -> dict[int, float]:
    """Score one ``(query, document)`` pair on every target layer.

    One forward pass; each layer is decomposed and freed before the next (pool-then-discard,
    spec §5). Only the ``Doc × Query`` block of the interaction matrix is materialized.

    Args:
        model: ``MambaForCausalLM`` (HF).
        input_ids: ``(1, L)`` on the model device.
        spans: Query/doc spans from :func:`latim.capture.span_indices`.
        layers: Target layer indices.
        cij_method: ``C_ij`` reduction (``"c2"`` default; see :mod:`latim.aggregate`).
        block_mode: ``Doc × Query`` block aggregator (see :func:`block_aggregate`).
        topk: ``k`` for the ``"topk_mean"`` block aggregator.
        scorer: ``"latim"`` (default — full ``att → yij → cij`` contribution path, byte-identical
            to before this flag existed) or ``"attonly"`` (component ablation from
            ``docs/attn_only_spec.md``: score the raw implicit-attention block directly via
            ``cij_att = ‖att‖₂`` over ``d_inner``, **skipping** ``token_contributions_block`` —
            i.e. LaTIM minus the ``Z/Φ/W_o`` wrapping). ``"attonly"`` is intentionally **not**
            faithful to the mixer output (spec §3); ``cij_method`` is ignored for it.

    Returns:
        ``{layer_index: document_score}``.
    """
    device = input_ids.device
    rows = torch.tensor(spans.doc, dtype=torch.long, device=device)    # i ∈ Doc
    cols = torch.tensor(spans.query, dtype=torch.long, device=device)  # j ∈ Query
    if cols.numel() == 0:  # empty query span (e.g. null-query control with no tokens)
        return {ell: 0.0 for ell in layers}

    hidden_states = capture_hidden_states(model, input_ids)

    scores: dict[int, float] = {}
    for ell in layers:
        layer = model.backbone.layers[ell]
        nhs = layer.norm(hidden_states[ell].to(layer.norm.weight.dtype))
        dec = compute_ABC(layer.mixer, nhs)
        att = attention_block(dec.dA, dec.dB, dec.C, rows, cols)       # (|Doc|, |Q|, d_inner)
        if scorer == "attonly":
            # att-only ablation (docs/attn_only_spec.md §0a/§2): collapse the d_inner axis
            # of the raw att block with the same ℓ₂ that cij_from_contributions("c2") uses on
            # yij's d_model axis, skipping token_contributions_block entirely. block_aggregate
            # is reused verbatim.
            cij = torch.linalg.vector_norm(att, ord=2, dim=2)         # ‖att‖₂ ; (|Doc|, |Q|)
        else:
            # Off-diagonal Doc×Query block: no diagonal skip term (D omitted, spec §2c note).
            yij = token_contributions_block(
                att, dec.phi, dec.gate, layer.mixer.out_proj.weight, rows, cols, D=None
            )                                                         # (|Doc|, |Q|, d_model)
            cij = cij_from_contributions(yij, method=cij_method)      # (|Doc|, |Q|)
            del yij
        scores[ell] = block_aggregate(cij, block_mode, topk=topk)
        del nhs, dec, att, cij
    return scores


def combine_layers(
    layer_scores: dict[int, float], layers: list[int], mode: str = "mean"
) -> float:
    """Combine per-layer document scalars (spec §3) — plain mean or single best layer.

    Args:
        layer_scores: ``{layer_index: score}`` from :func:`latim_layer_scores`.
        layers: Layers to combine. For ``mode="single"`` this should hold exactly one
            layer (the dev-selected ``ℓ*``).
        mode: ``"mean"`` (average over the layer pool) or ``"single"`` (first/only layer).

    Returns:
        The combined document score.
    """
    if mode == "single":
        return float(layer_scores[layers[0]])
    if mode == "mean":
        vals = [layer_scores[ell] for ell in layers]
        return float(sum(vals) / len(vals)) if vals else 0.0
    raise ValueError(f"Unknown layer-combine mode {mode!r}; expected 'mean' or 'single'.")


class LatimReranker:
    """LaTIM reranker over a frozen Mamba checkpoint (training-free, argsort, no RRF)."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        layers: list[int],
        combine: str = "mean",
        cij_method: str = "c2",
        block_mode: str = "mean",
        topk: int = 5,
        scorer: Literal["latim", "attonly"] = "latim",
        separator: str = "<|endoftext|>",
        max_length: int = 512,
        document_first: bool = False,
    ) -> None:
        """Initialize the reranker.

        Args:
            model: A ``MambaForCausalLM`` (HF), used in eval/no-grad.
            tokenizer: GPT-NeoX tokenizer.
            layers: Target layer indices (e.g. ``list(range(16, 32))`` for the middle third).
            combine: ``"mean"`` over ``layers`` or ``"single"`` best layer (spec §3).
            cij_method: ``C_ij`` reduction (``"c2"`` ℓ₂ default).
            block_mode: ``Doc × Query`` block aggregator (``"mean"`` default).
            topk: ``k`` for the ``"topk_mean"`` block aggregator.
            scorer: ``"latim"`` (default, full contribution path) or ``"attonly"`` (raw
                implicit-attention ablation; see :func:`latim_layer_scores`).
            separator: Query/document separator.
            max_length: Tokenizer truncation length.
            document_first: Build ``{document} <sep> {query}`` instead (input-order ablation).
        """
        self.model = model
        self.tokenizer = tokenizer
        self.layers = list(layers)
        self.combine = combine
        self.cij_method = cij_method
        self.block_mode = block_mode
        self.topk = topk
        self.scorer = scorer
        self.separator = separator
        self.max_length = max_length
        self.document_first = document_first
        self.device = next(model.parameters()).device
        self.sep_token_id = tokenizer.eos_token_id
        model.config.use_cache = False
        model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "state-spaces/mamba-370m-hf",
        *,
        layers: list[int],
        device: str = "auto",
        dtype: str = "float32",
        **kwargs,
    ) -> LatimReranker:
        """Load a pretrained Mamba checkpoint and wrap it as a reranker."""
        from transformers import AutoTokenizer, MambaForCausalLM

        resolved = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        model = MambaForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype))
        model.config.use_cache = False
        model.to(resolved)
        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        return cls(model, tokenizer, layers=layers, **kwargs)

    @torch.no_grad()
    def score_pair(self, query: str, document: str) -> float:
        """Score one ``(query, document)`` pair (combined over the layer pool)."""
        input_ids = tokenize_pair(
            self.tokenizer,
            query,
            document,
            separator=self.separator,
            max_length=self.max_length,
            document_first=self.document_first,
        ).to(self.device)
        spans = span_indices(input_ids, self.sep_token_id)
        layer_scores = latim_layer_scores(
            self.model,
            input_ids,
            spans,
            self.layers,
            cij_method=self.cij_method,
            block_mode=self.block_mode,
            topk=self.topk,
            scorer=self.scorer,
        )
        return combine_layers(layer_scores, self.layers, self.combine)

    @torch.no_grad()
    def score_query(
        self, query: str, candidates: list[tuple[str, str]]
    ) -> dict[str, float]:
        """Score a query's candidate pool; return ``{doc_id: latim_score}`` (higher = better)."""
        return {doc_id: self.score_pair(query, text) for doc_id, text in candidates}

    @torch.no_grad()
    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        """Rerank candidates by LaTIM score, descending (argsort — **no RRF**, spec §3).

        Args:
            query: Query text.
            candidates: ``[(doc_id, document_text), ...]`` (e.g. top-100 BM25).

        Returns:
            ``[(doc_id, score), ...]`` sorted by descending score; ties broken by ``doc_id``.
        """
        scored = self.score_query(query, candidates)
        return sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))

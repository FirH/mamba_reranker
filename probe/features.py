"""Probe representation extraction (§4a) + on-disk feature cache.

The linear-probe diagnostic reads ONE representation, pinned by the spec and the review:

    h_ℓ = block_ℓ.norm(hidden_states[ℓ])[0, spans.doc, :].mean(0)        (d_model,)

i.e. the **post-norm**, **document-span mean** of layer ℓ's input hidden state, at the
**LaTIM ℓ-index convention** (spec §4a.1/§4a.2). Three load-bearing facts (do not regress):

  1. **Reuse only the capture path, never the LaTIM scorer.** ``hidden_states[ℓ]`` and the
     spans come from :mod:`latim.capture`; the post-norm is ``model.backbone.layers[ℓ].norm``
     applied exactly as ``latim.rerank.latim_layer_scores`` does (``rerank.py:110``). The
     decomposition (``compute_ABC`` → ``attention_block`` → ``token_contributions_block``) is
     irrelevant to a probe that needs the *hidden state*, not the interaction — routing
     through ``latim_layer_scores`` for "consistency" would be wasted compute (plan §0.1).

  2. **Post-norm, not raw ``hidden_states[ℓ]``.** HF appends the *pre-norm input* of block ℓ
     to ``all_hidden_states``; probing the un-normalized state would confound "no linear
     signal" (H1) with per-layer scale drift (spec §4a.1). We re-apply ``layer.norm``.

  3. **Index convention.** Probe ℓ ≡ LaTIM ℓ ≡ ``block_ℓ.norm(hidden_states[ℓ])`` — the input
     to block ℓ (= output of block ℓ−1). NOT ``hidden_states[ℓ+1]`` (spec §4a.2).

Features are extracted once and cached to disk; all CV/training reads the cache. Each npz
carries an :class:`ExtractionConfig` record so stale features are re-extracted on mismatch
rather than silently reused (plan §2 / review C4).

Spec: ``docs/spec_lienar_probe_diagnostic.md`` §4a. Plan: ``docs/linear_probe_plan.md`` §2.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from latim.capture import capture_hidden_states, span_indices, tokenize_pair

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# Pre-declared layer set (spec §4a): DL-19 LaTIM peaks. NOT a 48-layer search — declared in
# advance so a positive result cannot be a post-hoc layer cherry-pick.
EXTRACTION_LAYERS: tuple[int, ...] = (7, 16, 31, 40)


@dataclass(frozen=True)
class ExtractionConfig:
    """Identity of an extraction run — written into every cache file (review C4).

    Two cache files are interchangeable iff their configs are equal. On mismatch the driver
    re-extracts rather than reusing stale features, because the diagnostic's value is
    correctness: a silently-reused stale post-norm/pooling/layer would void the result.

    Attributes:
        layers: The extracted layer indices (LaTIM convention).
        post_norm: Always ``True`` here — the representation is ``layer.norm(hidden_states[ℓ])``
            (spec §4a.1). Recorded so a future raw-state variant cannot collide with these.
        pooling: Document-span reduction; ``"doc_mean"`` (spec §4a).
        max_length: Tokenizer right-truncation length (spec §4a, matches LaTIM).
        model_name: HF checkpoint id; post-norm weights are model-specific.
    """

    layers: tuple[int, ...]
    post_norm: bool
    pooling: str
    max_length: int
    model_name: str

    def to_json(self) -> str:
        """Serialize to a canonical JSON string for embedding in an npz."""
        d = asdict(self)
        d["layers"] = list(self.layers)
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> "ExtractionConfig":
        """Inverse of :meth:`to_json` (layers list → tuple so equality matches)."""
        d = json.loads(raw)
        d["layers"] = tuple(d["layers"])
        return cls(**d)


def default_config(
    *, max_length: int = 512, model_name: str = "state-spaces/mamba-370m-hf"
) -> ExtractionConfig:
    """The pinned extraction config: post-norm, doc-span mean, layers {7,16,31,40} (spec §4a)."""
    return ExtractionConfig(
        layers=EXTRACTION_LAYERS,
        post_norm=True,
        pooling="doc_mean",
        max_length=max_length,
        model_name=model_name,
    )


@torch.inference_mode()
def extract_pair_features(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    query: str,
    document: str,
    layers: tuple[int, ...] | list[int],
    *,
    max_length: int = 512,
    device: torch.device | str | None = None,
) -> dict[int, torch.Tensor]:
    """Extract the post-norm doc-span-mean state ``h_ℓ`` for one ``(query, document)`` pair.

    One frozen forward pass (``inference_mode``); the post-norm is applied per requested
    layer exactly as :func:`latim.rerank.latim_layer_scores` (``rerank.py:110``), then mean-
    pooled over the document span (``spans.doc``; query tokens and the separator excluded).

    Args:
        model: ``MambaForCausalLM`` (HF), frozen / eval.
        tokenizer: GPT-NeoX tokenizer shipped with the checkpoint.
        query: Query text.
        document: Document/passage text.
        layers: Target layer indices (LaTIM convention; e.g. ``(7, 16, 31, 40)``).
        max_length: Tokenizer right-truncation length (spec §4a).
        device: Where to run; defaults to the model's device.

    Returns:
        ``{ℓ: h_ℓ}`` with each ``h_ℓ`` a CPU float32 tensor of shape ``(d_model,)``.
    """
    if device is None:
        device = next(model.parameters()).device
    input_ids = tokenize_pair(
        tokenizer, query, document, max_length=max_length, document_first=False
    ).to(device)
    spans = span_indices(input_ids, tokenizer.eos_token_id)
    hidden_states = capture_hidden_states(model, input_ids)

    doc_idx = torch.tensor(spans.doc, dtype=torch.long, device=device)  # i ∈ Doc only
    feats: dict[int, torch.Tensor] = {}
    for ell in layers:
        layer = model.backbone.layers[ell]
        # Post-norm at the LaTIM index (spec §4a.1/§4a.2) — identical to rerank.py:110.
        nhs = layer.norm(hidden_states[ell].to(layer.norm.weight.dtype))   # (1, L, d_model)
        h = nhs[0].index_select(0, doc_idx).float().mean(0)                # doc-span mean
        feats[ell] = h.detach().to("cpu")
    return feats


@torch.inference_mode()
def extract_query_features(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    query: str,
    candidates: list[tuple[str, str]],
    layers: tuple[int, ...] | list[int],
    *,
    max_length: int = 512,
    device: torch.device | str | None = None,
) -> tuple[list[str], dict[int, np.ndarray]]:
    """Extract features for one query's whole candidate pool.

    Args:
        model: ``MambaForCausalLM`` (HF), frozen / eval.
        tokenizer: GPT-NeoX tokenizer.
        query: Query text.
        candidates: ``[(doc_id, document_text), ...]`` (e.g. the cached BM25 top-k).
        layers: Target layer indices (LaTIM convention).
        max_length: Tokenizer truncation length.
        device: Where to run; defaults to the model's device.

    Returns:
        ``(doc_ids, {ℓ: features})`` where ``doc_ids`` is the candidate order and each
        ``features`` is a ``(n_docs, d_model)`` float32 array aligned to ``doc_ids``.
    """
    layers = list(layers)
    doc_ids: list[str] = []
    rows: dict[int, list[np.ndarray]] = {ell: [] for ell in layers}
    for doc_id, text in candidates:
        feats = extract_pair_features(
            model, tokenizer, query, text, layers, max_length=max_length, device=device
        )
        doc_ids.append(doc_id)
        for ell in layers:
            rows[ell].append(feats[ell].numpy())
    stacked = {
        ell: (
            np.stack(rows[ell]).astype(np.float32)
            if rows[ell]
            else np.empty((0, model.config.hidden_size), dtype=np.float32)
        )
        for ell in layers
    }
    return doc_ids, stacked


# ---------------------------------------------------------------------------
# On-disk feature cache (config-keyed; review C4)
# ---------------------------------------------------------------------------


def feature_cache_path(cache_dir: Path | str, qid: str) -> Path:
    """Path of the per-query feature npz (mirrors the ``cache/trec-dl-19/{qid}.npz`` layout)."""
    return Path(cache_dir) / f"{qid}.npz"


def save_query_features(
    path: Path | str,
    doc_ids: list[str],
    features_by_layer: dict[int, np.ndarray],
    config: ExtractionConfig,
) -> None:
    """Write one query's features + the extraction config to an npz.

    Layout: ``doc_ids`` (str array), ``h_{ℓ}`` (one ``(n_docs, d_model)`` array per layer),
    and ``config_json`` (a 0-d string array) so a later run can verify the cache matches the
    current extraction config before reusing it (review C4).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "doc_ids": np.asarray(doc_ids, dtype=object),
        "config_json": np.asarray(config.to_json()),
    }
    for ell, feats in features_by_layer.items():
        arrays[f"h_{ell}"] = np.asarray(feats, dtype=np.float32)
    np.savez(path, **arrays)


def load_query_features(
    path: Path | str, config: ExtractionConfig
) -> tuple[list[str], dict[int, np.ndarray]] | None:
    """Load cached features iff the file exists and its config matches ``config``.

    Returns ``None`` when the file is absent OR its embedded config differs (stale cache;
    the caller should re-extract — review C4). Otherwise returns ``(doc_ids, {ℓ: features})``
    for the config's layers.
    """
    path = Path(path)
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    if "config_json" not in data:
        return None  # pre-C4 cache without a config record → treat as stale
    cached_config = ExtractionConfig.from_json(str(data["config_json"].item()))
    if cached_config != config:
        return None  # stale: layer set / post-norm / pooling / max_length / model changed
    doc_ids = [str(d) for d in data["doc_ids"]]
    features_by_layer = {ell: data[f"h_{ell}"].astype(np.float32) for ell in config.layers}
    return doc_ids, features_by_layer

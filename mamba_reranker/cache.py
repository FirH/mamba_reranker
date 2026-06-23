"""Per-layer pooled vector cache for the training-free Mamba reranker.

One compressed NPZ file is written per query (sharded by query_id). Each file
holds the pooled Δ / B / C vectors for every (query, doc) pair in that query's
candidate pool, keyed by doc_id.

Public API::

    build_query_cache(extractor, query_id, query, candidates, cache_dir, ...)
    save_cache(records, cache_dir)
    load_cache(cache_dir, query_id, doc_id) -> CacheRecord
    iter_cache(cache_dir, query_id) -> Iterator[CacheRecord]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mamba_reranker.extractor import MambaProjectionExtractor


@dataclass
class CacheRecord:
    """All metadata and per-layer pooled vectors for one (query, doc) pair.

    Attributes:
        query_id:     Query identifier.
        doc_id:       Document identifier.
        model_name:   HuggingFace checkpoint name.
        dt_rank:      Time-step rank read from ``model.config``.
        d_state:      SSM state size read from ``model.config``.
        n_layers:     Number of Mamba blocks captured.
        layer_indices: Absolute block indices that were hooked.
        pool_mode:    ``"mean"`` (only supported mode this session).
        input_format: Template string, e.g. ``"{query} <|endoftext|> {document}"``.
        max_length:   Tokenizer truncation length.
        doc_span_len: Number of document-span tokens that were pooled.
        pooled_delta: float32 ndarray of shape ``(n_layers, dt_rank)``.
        pooled_B:     float32 ndarray of shape ``(n_layers, d_state)``.
        pooled_C:     float32 ndarray of shape ``(n_layers, d_state)``.
    """

    query_id: str
    doc_id: str
    model_name: str
    dt_rank: int
    d_state: int
    n_layers: int
    layer_indices: list[int]
    pool_mode: str
    input_format: str
    max_length: int
    doc_span_len: int
    pooled_delta: np.ndarray  # (n_layers, dt_rank)  float32
    pooled_B: np.ndarray      # (n_layers, d_state)   float32
    pooled_C: np.ndarray      # (n_layers, d_state)   float32


# ---------------------------------------------------------------------------
# Build helpers
# ---------------------------------------------------------------------------


def build_query_cache(
    extractor: MambaProjectionExtractor,
    query_id: str,
    query: str,
    candidates: list[tuple[str, str]],
    cache_dir: str | Path,
    *,
    model_name: str = "state-spaces/mamba-370m-hf",
    pool_mode: str = "mean",
) -> list[CacheRecord]:
    """Extract and cache per-layer pooled vectors for one query's candidate pool.

    Batches candidate documents using ``extractor.batch_size`` and returns all
    :class:`CacheRecord` objects. Also writes the result to disk via
    :func:`save_cache`.

    Args:
        extractor: A configured :class:`~mamba_reranker.extractor.MambaProjectionExtractor`.
        query_id:  Query identifier used as the cache key.
        query:     Query text.
        candidates: ``[(doc_id, doc_text), ...]`` for this query.
        cache_dir: Directory to write the per-query ``.npz`` file.
        model_name: HF checkpoint name to embed in the cache metadata.
        pool_mode: ``"mean"`` (only supported mode this session).

    Returns:
        List of :class:`CacheRecord` in candidate order.
    """
    batch_size = extractor.batch_size
    records: list[CacheRecord] = []

    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        doc_ids_chunk = [doc_id for doc_id, _ in chunk]
        docs_chunk = [doc for _, doc in chunk]
        vector_results = extractor.extract_vectors_batch(query, docs_chunk, pool_mode=pool_mode)
        for doc_id, vecs in zip(doc_ids_chunk, vector_results):
            records.append(
                CacheRecord(
                    query_id=query_id,
                    doc_id=doc_id,
                    model_name=model_name,
                    dt_rank=extractor.dt_rank,
                    d_state=extractor.d_state,
                    n_layers=len(extractor.layer_indices),
                    layer_indices=list(extractor.layer_indices),
                    pool_mode=pool_mode,
                    input_format="{query} <|endoftext|> {document}",
                    max_length=extractor.max_length,
                    doc_span_len=vecs["doc_span_len"],
                    pooled_delta=vecs["pooled_delta"].astype(np.float32),
                    pooled_B=vecs["pooled_B"].astype(np.float32),
                    pooled_C=vecs["pooled_C"].astype(np.float32),
                )
            )

    save_cache(records, cache_dir)
    return records


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def save_cache(records: list[CacheRecord], cache_dir: str | Path) -> None:
    """Persist a list of same-query records as a compressed NPZ file.

    The file is written to ``<cache_dir>/<query_id>.npz``. Calling this
    function twice for the same query_id overwrites the previous file.

    Args:
        records:   Non-empty list of :class:`CacheRecord` all sharing one ``query_id``.
        cache_dir: Directory to write to (created if absent).
    """
    if not records:
        return
    query_id = records[0].query_id
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    doc_ids = np.array([r.doc_id for r in records])
    pooled_delta = np.stack([r.pooled_delta for r in records], axis=0).astype(np.float32)
    pooled_B = np.stack([r.pooled_B for r in records], axis=0).astype(np.float32)
    pooled_C = np.stack([r.pooled_C for r in records], axis=0).astype(np.float32)
    doc_span_lens = np.array([r.doc_span_len for r in records], dtype=np.int32)

    meta = {
        "query_id": query_id,
        "model_name": records[0].model_name,
        "dt_rank": records[0].dt_rank,
        "d_state": records[0].d_state,
        "n_layers": records[0].n_layers,
        "layer_indices": records[0].layer_indices,
        "pool_mode": records[0].pool_mode,
        "input_format": records[0].input_format,
        "max_length": records[0].max_length,
    }

    path = cache_dir / f"{query_id}.npz"
    np.savez_compressed(
        path,
        doc_ids=doc_ids,
        pooled_delta=pooled_delta,
        pooled_B=pooled_B,
        pooled_C=pooled_C,
        doc_span_lens=doc_span_lens,
        meta=np.array(json.dumps(meta)),
    )


def _load_npz(cache_dir: Path, query_id: str):
    path = cache_dir / f"{query_id}.npz"
    if not path.exists():
        raise KeyError(f"No cache file for query_id={query_id!r} in {cache_dir}")
    return np.load(path, allow_pickle=True)


def _record_from_npz(data, meta: dict, query_id: str, i: int) -> CacheRecord:
    return CacheRecord(
        query_id=query_id,
        doc_id=str(data["doc_ids"][i]),
        model_name=meta["model_name"],
        dt_rank=int(meta["dt_rank"]),
        d_state=int(meta["d_state"]),
        n_layers=int(meta["n_layers"]),
        layer_indices=list(meta["layer_indices"]),
        pool_mode=meta["pool_mode"],
        input_format=meta["input_format"],
        max_length=int(meta["max_length"]),
        doc_span_len=int(data["doc_span_lens"][i]),
        pooled_delta=data["pooled_delta"][i],
        pooled_B=data["pooled_B"][i],
        pooled_C=data["pooled_C"][i],
    )


def load_cache(cache_dir: str | Path, query_id: str, doc_id: str) -> CacheRecord:
    """Load a single ``(query_id, doc_id)`` record from the cache.

    Args:
        cache_dir: Directory containing the per-query ``.npz`` files.
        query_id:  Query identifier.
        doc_id:    Document identifier.

    Returns:
        The matching :class:`CacheRecord`.

    Raises:
        KeyError: If the query or doc is not found in the cache.
    """
    data = _load_npz(Path(cache_dir), query_id)
    meta = json.loads(data["meta"].item())
    doc_ids = data["doc_ids"].tolist()
    try:
        i = doc_ids.index(doc_id)
    except ValueError:
        raise KeyError(
            f"No cache entry for (query_id={query_id!r}, doc_id={doc_id!r})"
        )
    return _record_from_npz(data, meta, query_id, i)


def load_cache_arrays(cache_dir: str | Path, query_id: str) -> dict:
    """Load all cached arrays for a query as contiguous NumPy arrays.

    Faster than :func:`iter_cache` for bulk scoring because it avoids creating
    per-record Python objects and returns the raw array slabs directly.

    Args:
        cache_dir: Directory containing the per-query ``.npz`` files.
        query_id:  Query identifier.

    Returns:
        Dict with keys:
          ``"doc_ids"``:      list of str, length n_docs
          ``"layer_indices"``: list of int, length n_cached_layers
          ``"pooled_delta"``: float32 ndarray ``(n_docs, n_layers, dt_rank)``
          ``"pooled_B"``:     float32 ndarray ``(n_docs, n_layers, d_state)``
          ``"pooled_C"``:     float32 ndarray ``(n_docs, n_layers, d_state)``
    """
    data = _load_npz(Path(cache_dir), query_id)
    meta = json.loads(data["meta"].item())
    return {
        "doc_ids": [str(d) for d in data["doc_ids"]],
        "layer_indices": list(meta["layer_indices"]),
        "pooled_delta": data["pooled_delta"],
        "pooled_B": data["pooled_B"],
        "pooled_C": data["pooled_C"],
    }


def iter_cache(cache_dir: str | Path, query_id: str) -> Iterator[CacheRecord]:
    """Iterate over all cached records for a query in candidate order.

    Args:
        cache_dir: Directory containing the per-query ``.npz`` files.
        query_id:  Query identifier.

    Yields:
        :class:`CacheRecord` objects for each cached document.
    """
    data = _load_npz(Path(cache_dir), query_id)
    meta = json.loads(data["meta"].item())
    n = len(data["doc_ids"])
    for i in range(n):
        yield _record_from_npz(data, meta, query_id, i)

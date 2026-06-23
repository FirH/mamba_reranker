"""Config-driven scoring runner that reads from the per-layer vector cache.

The pipeline runs in a fixed stage order::

    per-layer reduce  ->  per-layer normalize  ->  cross-layer aggregate
                      ->  per-matrix ranking   ->  RRF fusion  ->  results

This module implements only the **baseline** path of each stage (identity
normalizer, arithmetic-mean aggregator, RRF k=60). The stage *interfaces* are
defined here so later sessions can drop in new implementations without touching
the runner loop.

Critical contract: :func:`normalize_layers` receives exactly ONE query's
candidate pool at a time. It must never see cross-query statistics.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from mamba_reranker.cache import CacheRecord, iter_cache, load_cache_arrays


# ---------------------------------------------------------------------------
# Stage interfaces
# ---------------------------------------------------------------------------

_MATRIX_TO_FIELD = {
    "delta": "pooled_delta",
    "B": "pooled_B",
    "C": "pooled_C",
}


def reduce_layer(pooled_vec: np.ndarray, matrix: str, cfg: dict) -> float:
    """Reduce a single layer's pooled vector to a per-document scalar.

    Baseline:
      ``delta`` -> arithmetic mean over the ``dt_rank`` dimension
      ``B``, ``C`` -> L2 norm of the ``d_state``-dim vector

    Args:
        pooled_vec: 1-D float32 array of shape ``(dt_rank,)`` or ``(d_state,)``.
        matrix: ``"delta"``, ``"B"``, or ``"C"``.
        cfg: Runner config dict; inspects ``cfg["reduce"][matrix]``.

    Returns:
        A single float relevance scalar.
    """
    fn = cfg.get("reduce", {}).get(matrix)
    if fn is None:
        fn = "mean" if matrix == "delta" else "l2norm"
    if fn == "mean":
        return float(np.mean(pooled_vec))
    if fn == "l2norm":
        return float(np.linalg.norm(pooled_vec))
    raise ValueError(f"Unknown reduce function {fn!r} for matrix {matrix!r}")


def normalize_layers(
    per_layer_scores: np.ndarray,
    cfg: dict,
    *,
    matrix: str = "",
) -> np.ndarray:
    """Normalize per-layer scores across the candidate pool for ONE query.

    Input shape: ``(n_docs, n_layers)``. Output: same shape.

    IMPORTANT: this function sees exactly one query's pool — never a
    cross-query matrix. The caller must loop queries on the outside.

    Args:
        per_layer_scores: Float32 array of shape ``(n_docs, n_layers)``.
        cfg: Runner config dict; inspects ``cfg["normalize"]``.
        matrix: Name of the matrix being normalized (``"delta"``, ``"B"``, or
            ``"C"``).  Required by ``"log"`` and ``"zscore_perquery"`` to decide
            whether to apply a log pre-transform (controlled by
            ``cfg["log_matrices"]``, default ``["B", "C"]``).

    Returns:
        Normalized array of the same shape.
    """
    fn = cfg.get("normalize", "identity")
    if fn == "identity":
        return per_layer_scores
    if fn == "log":
        return _normalize_log(per_layer_scores, cfg, matrix)
    if fn == "rank_perquery":
        return _normalize_rank(per_layer_scores)
    if fn == "zscore_perquery":
        return _normalize_zscore(per_layer_scores, cfg, matrix)
    raise ValueError(f"Unknown normalize function {fn!r}")


def _normalize_log(scores: np.ndarray, cfg: dict, matrix: str) -> np.ndarray:
    """Log-transform: ``s' = log(s + ε)`` with ε = 1e-6 * per-layer median.

    Only applied to matrices listed in ``cfg["log_matrices"]`` (default B, C).
    Delta is left unchanged unless explicitly added to that list.
    """
    log_matrices = cfg.get("log_matrices", ["B", "C"])
    if matrix and matrix not in log_matrices:
        return scores
    # ε per layer relative to scale; floor so ε is never zero
    eps = np.maximum(1e-6 * np.median(scores, axis=0, keepdims=True), 1e-12)
    return np.log(scores + eps).astype(np.float32)


def _normalize_rank(scores: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1] per layer: rank_i = position / (n_docs - 1).

    Ties are broken by position (stable argsort). Distribution-free and
    outlier-immune.
    """
    n_docs, n_layers = scores.shape
    ranked = np.empty_like(scores, dtype=np.float32)
    scale = float(n_docs - 1) if n_docs > 1 else 1.0
    for j in range(n_layers):
        order = np.argsort(scores[:, j], kind="stable")
        ranked[order, j] = np.arange(n_docs, dtype=np.float32) / scale
    return ranked


def _normalize_zscore(scores: np.ndarray, cfg: dict, matrix: str) -> np.ndarray:
    """Z-score per layer, optionally preceded by a log transform.

    For matrices in ``cfg["log_matrices"]`` (default B, C), a log transform is
    applied first to improve symmetry before standardisation.  Layers whose
    standard deviation is below ``cfg["zscore_tau"]`` (default 1e-8) are zeroed
    out — a near-constant layer carries no ranking signal.
    """
    import logging

    log_matrices = cfg.get("log_matrices", ["B", "C"])
    tau = float(cfg.get("zscore_tau", 1e-8))

    if matrix in log_matrices:
        eps = np.maximum(1e-6 * np.median(scores, axis=0, keepdims=True), 1e-12)
        s = np.log(scores + eps).astype(np.float32)
    else:
        s = scores.astype(np.float32)

    mu = s.mean(axis=0, keepdims=True)
    sigma = s.std(axis=0, keepdims=True, ddof=1)

    dropped = np.where(sigma[0] < tau)[0]
    if dropped.size:
        logging.getLogger(__name__).debug(
            "zscore_perquery: dropped %d near-zero-variance layers %s for matrix=%r",
            dropped.size, dropped.tolist(), matrix,
        )

    result = np.divide(s - mu, sigma, out=np.zeros_like(s), where=sigma >= tau)
    return result


def _aggregate_array(norm: np.ndarray, cfg: dict) -> np.ndarray:
    """Aggregate ``(n_docs, n_layers)`` -> ``(n_docs,)`` using the configured function.

    Supports: arithmetic_mean, trimmed_mean_<alpha>, geometric_mean,
    depth_weighted_linear, depth_weighted_softmax_<tau>, winsorized_<pcut>.
    Alpha/pcut are fractions of each tail; tau is the softmax temperature.
    """
    fn = cfg.get("aggregate", "arithmetic_mean")
    n_docs, n_layers = norm.shape

    if fn == "arithmetic_mean":
        return norm.mean(axis=1)

    if fn.startswith("trimmed_mean_"):
        alpha = float(fn[len("trimmed_mean_"):])
        n_cut = int(np.floor(alpha * n_layers))
        if n_cut == 0:
            return norm.mean(axis=1)
        return np.sort(norm, axis=1)[:, n_cut : n_layers - n_cut].mean(axis=1)

    if fn == "geometric_mean":
        eps = float(cfg.get("aggregate_eps", 1e-8))
        return np.exp(np.log(norm + eps).mean(axis=1))

    if fn == "depth_weighted_linear":
        weights = np.arange(1, n_layers + 1, dtype=np.float64)
        weights /= weights.sum()
        return (norm * weights).sum(axis=1)

    if fn.startswith("depth_weighted_softmax_"):
        tau = float(fn[len("depth_weighted_softmax_"):])
        ell = np.arange(n_layers, dtype=np.float64)
        logits = ell / tau
        weights = np.exp(logits - logits.max())
        weights /= weights.sum()
        return (norm * weights).sum(axis=1)

    if fn.startswith("winsorized_"):
        pcut = float(fn[len("winsorized_"):])
        lo = np.percentile(norm, pcut * 100, axis=1, keepdims=True)
        hi = np.percentile(norm, (1.0 - pcut) * 100, axis=1, keepdims=True)
        return np.clip(norm, lo, hi).mean(axis=1)

    raise ValueError(f"Unknown aggregate function {fn!r}")


def aggregate_layers(per_layer_scores: np.ndarray, cfg: dict) -> float:
    """Aggregate per-layer scores for one document to a single scalar.

    Delegates to :func:`_aggregate_array` for consistency with the vectorized path.

    Args:
        per_layer_scores: 1-D float32 array of shape ``(n_layers,)``.
        cfg: Runner config dict; inspects ``cfg["aggregate"]``.

    Returns:
        Aggregated float score.
    """
    return float(_aggregate_array(per_layer_scores[np.newaxis, :], cfg)[0])


def rank_documents(scores: dict[str, float], cfg: dict) -> dict[str, int]:
    """Rank documents by score descending; ties broken by ascending ``doc_id``.

    Args:
        scores: ``{doc_id: score}`` mapping.
        cfg: Runner config dict (currently unused; reserved for future options).

    Returns:
        ``{doc_id: 1-based rank}`` mapping.
    """
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return {doc_id: rank for rank, (doc_id, _) in enumerate(ordered, start=1)}


def rrf_fuse(rankings: dict[str, dict[str, int]], cfg: dict) -> dict[str, float]:
    """Fuse per-matrix rankings using the RRF formula.

    ``RRF_score(d) = Σ_matrix 1 / (k + rank_matrix(d))``

    Args:
        rankings: ``{matrix_name: {doc_id: rank}}`` with 1-based ranks.
        cfg: Runner config dict; inspects ``cfg["rrf_k"]`` (default 60).

    Returns:
        ``{doc_id: rrf_score}`` mapping.
    """
    k = cfg.get("rrf_k", 60)
    scores: dict[str, float] = defaultdict(float)
    for doc_ranks in rankings.values():
        for doc_id, rank in doc_ranks.items():
            scores[doc_id] += 1.0 / (k + rank)
    return dict(scores)


# ---------------------------------------------------------------------------
# Config hashing
# ---------------------------------------------------------------------------


def hash_config(config: dict) -> str:
    """Return a 16-hex-char stable hash of a config dict.

    Uses SHA-256 over the JSON-serialised, key-sorted config so the same
    logical configuration always produces the same hash regardless of key
    insertion order.
    """
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return ""


class ScoringRunner:
    """Config-driven scoring pipeline that reads from the per-layer vector cache.

    The runner never loads the model. It reads cached pooled vectors, applies
    the configured reduce / normalize / aggregate / rank / RRF stages, and
    returns per-query run dicts compatible with :class:`~mamba_reranker.evaluator.Evaluator`.

    Args:
        config:    Runner config dict (see :mod:`mamba_reranker.runner` module docstring).
        cache_dir: Path to the directory containing per-query ``.npz`` files.
    """

    def __init__(self, config: dict[str, Any], cache_dir: str | Path) -> None:
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.config_hash = hash_config(config)

    def _layer_positions(self, cached_layer_indices: list[int]) -> list[int]:
        """Resolve config ``"layers"`` to positions into the cached arrays."""
        layers_cfg = self.config.get("layers", "all")
        if layers_cfg == "all":
            return list(range(len(cached_layer_indices)))
        if isinstance(layers_cfg, list):
            idx_map = {li: pos for pos, li in enumerate(cached_layer_indices)}
            return [idx_map[li] for li in layers_cfg if li in idx_map]
        raise ValueError(f"Unknown layers config: {layers_cfg!r}")

    def score_query(self, query_id: str) -> dict[str, float]:
        """Score all cached documents for one query; return ``{doc_id: rrf_score}``.

        Uses the vectorized NumPy path. Raises :exc:`KeyError` if no cache exists.
        """
        return self._score_query_vectorized(query_id)

    def _score_query_vectorized(self, query_id: str) -> dict[str, float]:
        """Vectorized scoring path — operates on full (n_docs, n_layers, dim) slabs."""
        matrices = self.config.get("matrices", ["delta", "C"])
        arrays = load_cache_arrays(self.cache_dir, query_id)
        if not arrays["doc_ids"]:
            return {}

        doc_ids = arrays["doc_ids"]
        layer_pos = self._layer_positions(arrays["layer_indices"])

        per_matrix_rankings: dict[str, dict[str, int]] = {}

        for matrix in matrices:
            field = _MATRIX_TO_FIELD[matrix]
            arr = arrays[field][:, layer_pos, :]  # (n_docs, n_sel_layers, dim)

            fn = self.config.get("reduce", {}).get(matrix)
            if fn is None:
                fn = "mean" if matrix == "delta" else "l2norm"
            if fn == "mean":
                raw = arr.mean(axis=-1).astype(np.float32)       # (n_docs, n_sel_layers)
            elif fn == "l2norm":
                raw = np.linalg.norm(arr, axis=-1).astype(np.float32)
            else:
                raise ValueError(f"Unknown reduce function {fn!r} for matrix {matrix!r}")

            norm = normalize_layers(raw, self.config, matrix=matrix)  # (n_docs, n_sel_layers)

            doc_scores = _aggregate_array(norm, self.config)          # (n_docs,)

            order = np.lexsort((np.array(doc_ids), -doc_scores))
            ranks = np.empty(len(doc_ids), dtype=np.int32)
            ranks[order] = np.arange(1, len(doc_ids) + 1)
            per_matrix_rankings[matrix] = {doc_ids[i]: int(ranks[i]) for i in range(len(doc_ids))}

        return rrf_fuse(per_matrix_rankings, self.config)

    def _score_query_loop(self, query_id: str) -> dict[str, float]:
        """Original loop-based path kept as a test oracle. Do not use in production."""
        matrices = self.config.get("matrices", ["delta", "C"])
        records = list(iter_cache(self.cache_dir, query_id))
        if not records:
            return {}

        layer_pos = self._layer_positions(records[0].layer_indices)
        doc_ids = [r.doc_id for r in records]
        n_docs = len(records)
        n_layers = len(layer_pos)

        per_matrix_rankings: dict[str, dict[str, int]] = {}

        for matrix in matrices:
            field = _MATRIX_TO_FIELD[matrix]

            raw = np.zeros((n_docs, n_layers), dtype=np.float32)
            for doc_i, record in enumerate(records):
                vec = getattr(record, field)
                for out_j, lp in enumerate(layer_pos):
                    raw[doc_i, out_j] = reduce_layer(vec[lp], matrix, self.config)

            norm = normalize_layers(raw, self.config, matrix=matrix)

            doc_scores = {
                doc_ids[i]: aggregate_layers(norm[i], self.config)
                for i in range(n_docs)
            }

            per_matrix_rankings[matrix] = rank_documents(doc_scores, self.config)

        return rrf_fuse(per_matrix_rankings, self.config)

    def run(
        self,
        query_ids: list[str],
    ) -> dict[str, dict[str, float]]:
        """Score every query in ``query_ids``; return a TREC-style run dict.

        Args:
            query_ids: Ordered list of query identifiers to score.

        Returns:
            ``{query_id: {doc_id: rrf_score}}``
        """
        from tqdm import tqdm

        run: dict[str, dict[str, float]] = {}
        for qid in tqdm(query_ids, desc="Scoring from cache", unit="q"):
            run[qid] = self.score_query(qid)
        return run

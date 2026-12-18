"""Evaluate all normalizer × matrix × layer configs on MS MARCO dev 2k.

Single-pass: loads each query's .npz cache file once and computes all
configs in memory. Outputs MRR@10 + MRR@100 for every config.

Configs evaluated:
  normalizers : log, rank_perquery, zscore_perquery  (identity already done)
  matrix_combos: delta_only, B_only, C_only, delta_B, delta_C, B_C, full
  layer_sets  : [16,24,32]  (3-layer),  list(range(48))  (48-layer)

Also recomputes rank_perquery 48-layer with MRR@100 (previously only MRR@10 stored).

Saves: results/msmarco_normalizer_results.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets
import pytrec_eval

from mamba_reranker.cache import load_cache_arrays

CACHE_DIR   = Path("cache/msmarco-dev")
RESULTS_DIR = Path("results")
DATASET_ID  = "msmarco-passage/dev/small"
OUT_FILE    = RESULTS_DIR / "msmarco_normalizer_results.json"

RRF_K = 60
REDUCE = {"delta": "mean", "B": "l2norm", "C": "l2norm"}

ABLATIONS = {
    "delta_only": ["delta"],
    "B_only":     ["B"],
    "C_only":     ["C"],
    "delta_B":    ["delta", "B"],
    "delta_C":    ["delta", "C"],
    "B_C":        ["B", "C"],
    "full":       ["delta", "B", "C"],
}

LAYER_SETS = {
    "3layer":  [16, 24, 32],
    "48layer": list(range(48)),
}

NORMALIZERS = ["log", "rank_perquery", "zscore_perquery"]

_MATRIX_TO_FIELD = {"delta": "pooled_delta", "B": "pooled_B", "C": "pooled_C"}

LOG_MATRICES = ["B", "C"]


# ---------------------------------------------------------------------------
# Normalizer functions (vectorized, shape: n_docs × n_layers)
# ---------------------------------------------------------------------------

def _reduce(arr: np.ndarray, matrix: str) -> np.ndarray:
    fn = REDUCE[matrix]
    if fn == "mean":
        return arr.mean(axis=-1).astype(np.float32)
    return np.linalg.norm(arr, axis=-1).astype(np.float32)


def _apply_norm(raw: np.ndarray, normalizer: str, matrix: str) -> np.ndarray:
    if normalizer == "log":
        if matrix not in LOG_MATRICES:
            return raw
        eps = np.maximum(1e-6 * np.median(raw, axis=0, keepdims=True), 1e-12)
        return np.log(raw + eps).astype(np.float32)

    if normalizer == "rank_perquery":
        n_docs, n_layers = raw.shape
        ranked = np.empty_like(raw, dtype=np.float32)
        scale = float(n_docs - 1) if n_docs > 1 else 1.0
        for j in range(n_layers):
            order = np.argsort(raw[:, j], kind="stable")
            ranked[order, j] = np.arange(n_docs, dtype=np.float32) / scale
        return ranked

    if normalizer == "zscore_perquery":
        tau = 1e-8
        if matrix in LOG_MATRICES:
            eps = np.maximum(1e-6 * np.median(raw, axis=0, keepdims=True), 1e-12)
            s = np.log(raw + eps).astype(np.float32)
        else:
            s = raw.astype(np.float32)
        mu = s.mean(axis=0, keepdims=True)
        sigma = s.std(axis=0, keepdims=True, ddof=1)
        result = np.divide(s - mu, sigma, out=np.zeros_like(s), where=sigma >= tau)
        return result

    raise ValueError(f"Unknown normalizer: {normalizer!r}")


def _rrf_from_raw(arrays: dict, matrices: list[str], layer_positions: list[int],
                  normalizer: str) -> dict[str, float]:
    """Compute Mamba RRF scores for one query, one config."""
    doc_ids = arrays["doc_ids"]
    n_docs = len(doc_ids)
    k = RRF_K

    per_matrix_rankings: dict[str, dict[str, int]] = {}
    for matrix in matrices:
        arr = arrays[_MATRIX_TO_FIELD[matrix]][:, layer_positions, :]
        raw = _reduce(arr, matrix)
        norm = _apply_norm(raw, normalizer, matrix)
        # aggregate (arithmetic mean across selected layers)
        agg = norm.mean(axis=1)
        order = np.lexsort((np.array(doc_ids), -agg))
        ranks = np.empty(n_docs, dtype=np.int32)
        ranks[order] = np.arange(1, n_docs + 1)
        per_matrix_rankings[matrix] = {doc_ids[i]: int(ranks[i]) for i in range(n_docs)}

    # RRF fusion across matrices
    scores: dict[str, float] = defaultdict(float)
    for doc_ranks in per_matrix_rankings.values():
        for doc_id, rank in doc_ranks.items():
            scores[doc_id] += 1.0 / (k + rank)
    return dict(scores)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _mrr(run: dict[str, dict[str, float]],
         qrels: dict[str, dict[str, int]],
         cutoff: int) -> dict[str, float]:
    binary = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: -kv[1])[:cutoff])
        for q, docs in run.items() if q in binary
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MS MARCO dev dataset...")
    ds = ir_datasets.load(DATASET_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)

    query_ids = sorted(qid for qid in qrels if (CACHE_DIR / f"{qid}.npz").exists())
    print(f"  {len(query_ids)} cached queries\n")

    # Build all (normalizer, abl, layer_label) config keys
    configs: list[tuple[str, str, str]] = []
    for norm in NORMALIZERS:
        for abl in ABLATIONS:
            for layer_label in LAYER_SETS:
                configs.append((norm, abl, layer_label))

    print(f"Configs to evaluate: {len(configs)}")
    print("Single-pass through cache (loading each .npz once)...\n")

    # Accumulate per-config run dicts
    runs: dict[tuple, dict[str, dict[str, float]]] = {cfg: {} for cfg in configs}

    from tqdm import tqdm
    for qid in tqdm(query_ids, unit="q", desc="Scoring"):
        try:
            arrays = load_cache_arrays(CACHE_DIR, qid)
        except Exception:
            continue
        if not arrays["doc_ids"]:
            continue

        cached_layer_indices: list[int] = arrays["layer_indices"]
        idx_map = {li: pos for pos, li in enumerate(cached_layer_indices)}

        for norm, abl, layer_label in configs:
            matrices = ABLATIONS[abl]
            layers = LAYER_SETS[layer_label]
            layer_positions = [idx_map[li] for li in layers if li in idx_map]
            if not layer_positions:
                continue
            scores = _rrf_from_raw(arrays, matrices, layer_positions, norm)
            runs[(norm, abl, layer_label)][qid] = scores

    print("\nEvaluating MRR@10 and MRR@100...")
    results: list[dict] = []
    for norm, abl, layer_label in configs:
        run = runs[(norm, abl, layer_label)]
        if not run:
            continue
        mrr10  = np.mean(list(_mrr(run, qrels, 10).values()))
        mrr100 = np.mean(list(_mrr(run, qrels, 100).values()))
        row = {
            "normalizer":    norm,
            "ablation":      abl,
            "layer_label":   layer_label,
            "n_queries":     len(run),
            "MRR@10":        round(float(mrr10),  4),
            "MRR@100":       round(float(mrr100), 4),
        }
        results.append(row)
        print(f"  {norm:20s} {abl:12s} {layer_label:10s}  MRR@10={mrr10:.4f}  MRR@100={mrr100:.4f}")

    with open(OUT_FILE, "w") as f:
        json.dump({"dataset": DATASET_ID, "n_queries": len(query_ids),
                   "rrf_k": RRF_K, "rows": results}, f, indent=2)
    print(f"\nSaved → {OUT_FILE}")


if __name__ == "__main__":
    main()

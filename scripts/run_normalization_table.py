"""Compute normalizer comparison metrics from the existing feature cache.

Runs all 4 normalizers × {3-layer, 48-layer} on:
  - TREC DL-19:      NDCG@10, NDCG@100  (full ablation only)
  - MS MARCO dev:    MRR@100            (full ablation only)

Writes results/normalization_table.json and prints the markdown table.
No model inference — reads only from cache/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import ir_datasets
import numpy as np
import pytrec_eval

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mamba_reranker.runner import ScoringRunner

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

NORMALIZERS   = ["identity", "log", "rank_perquery", "zscore_perquery"]
LAYER_CONFIGS = {
    "3-layer":  [16, 24, 32],
    "48-layer": list(range(48)),
}
REDUCE     = {"delta": "mean", "B": "l2norm", "C": "l2norm"}
MATRICES   = ["delta", "B", "C"]  # "full" ablation

DL19_CACHE    = Path("cache/trec-dl-19")
MSMARCO_CACHE = Path("cache/msmarco-dev")
RESULTS_FILE  = Path("results/normalization_table.json")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    ds = ir_datasets.load(dataset_id)
    qrels: dict[str, dict[str, int]] = {}
    for qr in ds.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)
    return qrels


def _cached_query_ids(cache_dir: Path, qrels: dict) -> list[str]:
    return sorted(qid for qid in qrels if (cache_dir / f"{qid}.npz").exists())


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _ndcg(run: dict, qrels: dict, cutoff: int) -> float:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{cutoff}"})
    vals = [m[f"ndcg_cut_{cutoff}"] for m in ev.evaluate(run).values()]
    return float(np.mean(vals)) if vals else 0.0


def _mrr(run: dict, qrels: dict, cutoff: int) -> float:
    binary = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: -kv[1])[:cutoff])
        for q, docs in run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    vals = [m["recip_rank"] for m in ev.evaluate(truncated).values()]
    return float(np.mean(vals)) if vals else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading DL-19 qrels …")
    dl19_qrels = _load_qrels("msmarco-passage/trec-dl-2019/judged")
    dl19_qids  = _cached_query_ids(DL19_CACHE, dl19_qrels)
    print(f"  {len(dl19_qids)} cached DL-19 queries")

    print("Loading MS MARCO dev qrels …")
    ms_qrels = _load_qrels("msmarco-passage/dev/small")
    ms_qids  = _cached_query_ids(MSMARCO_CACHE, ms_qrels)
    print(f"  {len(ms_qids)} cached MS MARCO queries")

    results: dict[str, dict[str, dict[str, float]]] = {}

    for norm in NORMALIZERS:
        results[norm] = {}
        for layer_label, layers in LAYER_CONFIGS.items():
            print(f"\n--- normalizer={norm}  layers={layer_label} ---")
            cfg = {
                "matrices":     MATRICES,
                "reduce":       REDUCE,
                "normalize":    norm,
                "log_matrices": ["B", "C"],
                "aggregate":    "arithmetic_mean",
                "layers":       layers,
                "rrf_k":        60,
            }

            # DL-19
            dl19_runner = ScoringRunner(dict(cfg), DL19_CACHE)
            dl19_run    = dl19_runner.run(dl19_qids)
            ndcg10  = _ndcg(dl19_run, dl19_qrels, 10)
            ndcg100 = _ndcg(dl19_run, dl19_qrels, 100)
            print(f"  DL-19   NDCG@10={ndcg10:.4f}  NDCG@100={ndcg100:.4f}")

            # MS MARCO
            ms_runner = ScoringRunner(dict(cfg), MSMARCO_CACHE)
            ms_run    = ms_runner.run(ms_qids)
            mrr100 = _mrr(ms_run, ms_qrels, 100)
            print(f"  MSMARCO MRR@100={mrr100:.4f}")

            results[norm][layer_label] = {
                "DL19_NDCG@10":  ndcg10,
                "DL19_NDCG@100": ndcg100,
                "MS_MRR@100":    mrr100,
            }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {RESULTS_FILE}")

    # Print markdown table
    print("\n## Normalizer Comparison — Full Ablation (Δ, B, C)\n")
    header = "| Normalizer | Layers | DL-19 NDCG@10 | DL-19 NDCG@100 | MSMARCO MRR@100 |"
    sep    = "|---|---|---|---|---|"
    print(header)
    print(sep)
    for norm in NORMALIZERS:
        for layer_label in LAYER_CONFIGS:
            m = results[norm][layer_label]
            print(f"| {norm} | {layer_label} | {m['DL19_NDCG@10']:.4f} | {m['DL19_NDCG@100']:.4f} | {m['MS_MRR@100']:.4f} |")


if __name__ == "__main__":
    main()

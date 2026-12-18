"""Recompute the BM25 reference on the 100-query MS MARCO dev/small subsample.

The LaTIM sweep and the linear probe both evaluate on the first 100 cache files
(sorted by name) in ``cache/msmarco-dev/``.  Two BM25 references have been reported
for that subsample (0.1997 vs 0.2242 MRR@100), so this scores BM25 two ways:

  cache  — ranking as stored in the cache ``doc_ids`` (how the LaTIM baseline was built)
  fresh  — Anserini prebuilt ``msmarco-v1-passage`` index, k1=0.9 b=0.4, top-1000

NDCG@10 uses the graded qrels via ``Evaluator``. MRR@K uses binary qrels (rel >= 1) and the rank order of each run, computed both
directly and with ``mamba_reranker.evaluator.Evaluator`` as a cross-check.

Usage::
    python scripts/recompute_bm25_msmarco100.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from mamba_reranker.evaluator import Evaluator

CACHE_DIR  = Path("cache/msmarco-dev")
DATASET_ID = "msmarco-passage/dev/small"
N_QUERIES  = 100
TOP_K      = 1000
OUT_FILE   = Path("results/bm25_msmarco100_recompute.json")


def mrr_at_k(ranked: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int) -> float:
    rr = []
    for qid, docs in ranked.items():
        rel = {d for d, r in qrels.get(qid, {}).items() if r >= 1}
        rr.append(next((1.0 / (i + 1) for i, d in enumerate(docs[:k]) if d in rel), 0.0))
    return float(np.mean(rr))


def to_run(ranked: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    # Rank-based scores so pytrec_eval's score sort reproduces the run's rank order.
    return {q: {d: float(len(docs) - r) for r, d in enumerate(docs)} for q, docs in ranked.items()}


def main() -> None:
    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)[:N_QUERIES]
    qids = [p.stem for p in cache_files]
    missing = [q for q in qids if q not in qrels]
    print(f"{len(qids)} queries ({qids[0]} … {qids[-1]}); without qrels: {len(missing)}")

    cache_ranked = {
        p.stem: [str(d) for d in np.load(p, allow_pickle=True)["doc_ids"]][:TOP_K]
        for p in cache_files
    }

    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")
    searcher.set_bm25(k1=0.9, b=0.4)
    fresh_ranked = {q: [h.docid for h in searcher.search(queries[q], k=TOP_K)] for q in qids}

    evaluator = Evaluator(mrr_cutoffs=(10, 100), ndcg_cutoffs=(10,))
    results: dict = {"dataset": DATASET_ID, "n_queries": len(qids), "qids": qids, "runs": {}}
    for name, ranked in [("cache", cache_ranked), ("fresh_anserini_k1_0.9_b0.4", fresh_ranked)]:
        agg = evaluator.evaluate({q: qrels[q] for q in qids}, to_run(ranked))
        row = {
            "MRR@10":  round(mrr_at_k(ranked, qrels, 10), 4),
            "MRR@100": round(mrr_at_k(ranked, qrels, 100), 4),
            "MRR@10 (Evaluator)":  round(agg["MRR@10"], 4),
            "MRR@100 (Evaluator)": round(agg["MRR@100"], 4),
            "NDCG@10": round(agg["NDCG@10"], 4),
        }
        results["runs"][name] = row
        print(f"  {name:<30} " + "  ".join(f"{k}={v:.4f}" for k, v in row.items()))

    # How closely does the cached ranking match a fresh Anserini run?
    same_top10 = np.mean([cache_ranked[q][:10] == fresh_ranked[q][:10] for q in qids])
    overlap = np.mean([len(set(cache_ranked[q]) & set(fresh_ranked[q])) / TOP_K for q in qids])
    results["agreement"] = {"identical_top10_frac": float(same_top10), "top1000_overlap": float(overlap)}
    print(f"  identical top-10: {same_top10:.2%}   top-1000 overlap: {overlap:.2%}")

    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()

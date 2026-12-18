"""Reconstruct the 0.2136 / 0.2242 "Anserini BM25" reference from docs/linear_probe_layers_7_33.md.

Hypothesis: that number re-sorts each query's *cached* 1000-doc pool by Anserini BM25
score, rather than running BM25 over the full collection.  Scored on the same
100-query subsample as ``recompute_bm25_msmarco100.py`` (first 100 cache files).

Variants:
  pool_resort            — cached pool ordered by Anserini BM25 (k1=0.9, b=0.4)
  pool_resort_evaluator  — same, raw BM25 scores through mamba_reranker.evaluator
                           (pytrec_eval tie-breaking instead of Anserini's)
  fresh_haspos           — fresh top-1000 BM25, only queries with a positive in the pool
  pool_resort_haspos     — pool re-sort, only queries with a positive in the pool

Usage::
    JAVA_HOME=/usr/lib/jvm/java-21-openjdk-amd64 python scripts/bm25_pool_resort_msmarco100.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

if "JAVA_HOME" not in os.environ:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from mamba_reranker.evaluator import Evaluator

CACHE_DIR  = Path("cache/msmarco-dev")
DATASET_ID = "msmarco-passage/dev/small"
N_QUERIES  = 100
DEEP_K     = 100_000   # deep enough that every pool doc with a term match gets a BM25 score
OUT_FILE   = Path("results/bm25_pool_resort_msmarco100.json")


def mrr_at_k(ranked: dict[str, list[str]], qrels: dict, k: int, qids: list[str]) -> float:
    return float(np.mean([
        next((1.0 / (i + 1) for i, d in enumerate(ranked[q][:k]) if qrels[q].get(d, 0) >= 1), 0.0)
        for q in qids
    ]))


def main() -> None:
    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)[:N_QUERIES]
    qids = [p.stem for p in cache_files]
    pool = {p.stem: {str(d) for d in np.load(p, allow_pickle=True)["doc_ids"]} for p in cache_files}

    from pyserini.search.lucene import LuceneSearcher

    searcher = LuceneSearcher.from_prebuilt_index("msmarco-v1-passage")
    searcher.set_bm25(k1=0.9, b=0.4)

    fresh, pool_ranked, pool_run = {}, {}, {}
    for q in qids:
        hits = searcher.search(queries[q], k=DEEP_K)
        fresh[q] = [h.docid for h in hits[:1000]]
        pool_ranked[q] = [h.docid for h in hits if h.docid in pool[q]]
        pool_run[q] = {h.docid: float(h.score) for h in hits if h.docid in pool[q]}

    haspos = [q for q in qids if any(qrels[q].get(d, 0) >= 1 for d in pool[q])]
    agg = Evaluator(mrr_cutoffs=(10, 100), ndcg_cutoffs=(10,)).evaluate(
        {q: qrels[q] for q in qids}, pool_run)

    rows = {
        "pool_resort":           (mrr_at_k(pool_ranked, qrels, 10, qids), mrr_at_k(pool_ranked, qrels, 100, qids)),
        "pool_resort_evaluator": (agg["MRR@10"], agg["MRR@100"]),
        "fresh_haspos":          (mrr_at_k(fresh, qrels, 10, haspos), mrr_at_k(fresh, qrels, 100, haspos)),
        "pool_resort_haspos":    (mrr_at_k(pool_ranked, qrels, 10, haspos), mrr_at_k(pool_ranked, qrels, 100, haspos)),
    }
    print(f"{len(qids)} queries; {len(haspos)} have a relevant doc in the cached pool")
    for name, (m10, m100) in rows.items():
        print(f"  {name:<24} MRR@10={m10:.4f}  MRR@100={m100:.4f}")

    OUT_FILE.write_text(json.dumps({
        "dataset": DATASET_ID, "n_queries": len(qids), "n_with_positive_in_pool": len(haspos),
        "runs": {k: {"MRR@10": round(a, 4), "MRR@100": round(b, 4)} for k, (a, b) in rows.items()},
    }, indent=2))
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()

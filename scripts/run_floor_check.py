"""Floor check: BM25-on-pool MRR@10 + pool recall for MS MARCO dev and DL-19.

Determines which of three worlds the project is in:
  A — ceiling artifact (low pool recall)
  B — join/eval bug  (healthy recall but BM25 also ≈ 0.01)
  C — genuinely weak signal (healthy BM25 ≈ 0.18, healthy recall, reranker just weak)

BM25 scores are computed from doc text using rank_bm25 on each query's candidate
pool. The ir_datasets scoreddocs are sorted by doc_id (not BM25 rank), so we
cannot reuse their ordering — we must compute scores from text directly.

Usage::

    python scripts/run_floor_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets
import pytrec_eval

from mamba_reranker.cache import load_cache_arrays
from mamba_reranker.evaluator import Evaluator

RESULTS_DIR = Path("results")

DATASETS = {
    "msmarco-dev-2k": {
        "dataset_id": "msmarco-passage/dev/small",
        "cache_dir":  Path("cache/msmarco-dev"),
    },
    "trec-dl-19": {
        "dataset_id": "msmarco-passage/trec-dl-2019/judged",
        "cache_dir":  Path("cache/trec-dl-19"),
    },
}


def _per_query_mrr10(
    trec_run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    binary_qrels = {
        qid: {did: int(rel >= 1) for did, rel in docs.items()}
        for qid, docs in qrels.items()
    }
    truncated = {
        qid: dict(sorted(docs.items(), key=lambda x: (-x[1], x[0]))[:10])
        for qid, docs in trec_run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
    raw = ev.evaluate(truncated)
    return {qid: v["recip_rank"] for qid, v in raw.items()}


def _per_query_ndcg10(
    trec_run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    raw = ev.evaluate(trec_run)
    return {qid: v["ndcg_cut_10"] for qid, v in raw.items()}


def run_dataset_check(label: str, dataset_id: str, cache_dir: Path) -> dict:
    print(f"\n{'='*70}")
    print(f"Dataset: {label}  ({dataset_id})")
    print(f"Cache:   {cache_dir}")

    ds = ir_datasets.load(dataset_id)

    # Load qrels
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    print(f"  qrels queries: {len(qrels)}")

    # Find cached queries
    cached_qids = sorted(qid for qid in qrels if (cache_dir / f"{qid}.npz").exists())
    print(f"  cached queries: {len(cached_qids)}")
    if not cached_qids:
        print("  ERROR: no cached queries found — aborting this dataset.")
        return {}

    # Verify type consistency: sample qid/docid from cache vs qrels
    sample_qid = cached_qids[0]
    sample_arrays = load_cache_arrays(cache_dir, sample_qid)
    sample_pool_doc = sample_arrays["doc_ids"][0] if sample_arrays["doc_ids"] else None
    sample_qrel_doc = next(iter(qrels[sample_qid]))
    print(f"  type check — qid: {type(sample_qid).__name__!r}={sample_qid!r}")
    print(f"  type check — pool doc_id: {type(sample_pool_doc).__name__!r}={sample_pool_doc!r}")
    print(f"  type check — qrel doc_id: {type(sample_qrel_doc).__name__!r}={sample_qrel_doc!r}")

    # Load queries
    queries_text = {q.query_id: q.text for q in ds.queries_iter()}

    # Load doc texts via docstore for the cached pool docs
    print(f"  Loading doc texts and computing BM25 scores (rank_bm25)...")
    from rank_bm25 import BM25Okapi

    docstore = ds.docs_store()

    bm25_run: dict[str, dict[str, float]] = {}
    pool_recalls: list[float] = []
    zero_recall_count = 0
    pool_size_sum = 0

    for i, qid in enumerate(cached_qids):
        if i % 200 == 0:
            print(f"    {i}/{len(cached_qids)} queries processed...")
        arrays = load_cache_arrays(cache_dir, qid)
        pool_doc_ids = list(arrays["doc_ids"])
        pool_size_sum += len(pool_doc_ids)

        # Pool recall
        relevant = set(qrels.get(qid, {}).keys())
        pool_set = set(pool_doc_ids)
        recall = len(relevant & pool_set) / len(relevant) if relevant else 0.0
        pool_recalls.append(recall)
        if recall == 0.0:
            zero_recall_count += 1

        # Load doc texts
        doc_texts = []
        valid_ids = []
        for doc_id in pool_doc_ids:
            try:
                doc_texts.append(docstore.get(doc_id).text.lower().split())
                valid_ids.append(doc_id)
            except KeyError:
                continue

        if not doc_texts:
            continue

        # Compute BM25 scores
        bm25 = BM25Okapi(doc_texts)
        query_tokens = queries_text.get(qid, "").lower().split()
        scores = bm25.get_scores(query_tokens)
        bm25_run[qid] = {doc_id: float(score) for doc_id, score in zip(valid_ids, scores)}

    print(f"  avg pool size: {pool_size_sum / len(cached_qids):.0f} docs")

    # Evaluate BM25 on pool
    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))
    agg = evaluator.evaluate(qrels, bm25_run)
    pq_mrr  = _per_query_mrr10(bm25_run, qrels)
    pq_ndcg = _per_query_ndcg10(bm25_run, qrels)

    bm25_mrr10  = agg.get("MRR@10", 0.0)
    bm25_ndcg10 = agg.get("NDCG@10", 0.0)
    recall_median = float(np.median(pool_recalls))
    recall_mean   = float(np.mean(pool_recalls))
    zero_recall_frac = zero_recall_count / len(cached_qids)

    print(f"\n  BM25-on-pool  MRR@10 = {bm25_mrr10:.4f}   NDCG@10 = {bm25_ndcg10:.4f}")
    print(f"  Pool recall   median = {recall_median:.3f}   mean = {recall_mean:.3f}")
    print(f"  Zero-recall queries  = {zero_recall_count}/{len(cached_qids)} ({zero_recall_frac:.1%})")

    # Pool health: either most queries have their relevant doc in the pool (recall_median >= 0.70)
    # OR every query has at least one relevant doc in pool (zero_recall_frac == 0.0).
    # The second condition covers deep multi-relevance datasets (e.g. TREC DL-19) where
    # pool recall median is legitimately low because qrels contain many unjudged docs.
    pool_healthy = (recall_median >= 0.70 and zero_recall_frac <= 0.30) or (zero_recall_frac == 0.0)

    if bm25_mrr10 >= 0.10:
        if pool_healthy:
            world = "C"
            world_desc = "healthy BM25 + healthy recall → weak signal (reranker genuinely poor)"
        else:
            world = "A"
            world_desc = "healthy BM25 but low recall → possibly incorrect pool sample, check query selection"
    elif pool_healthy:
        world = "B"
        world_desc = "BM25 also ≈ 0 despite healthy recall → JOIN/EVAL BUG — stop and fix"
    else:
        world = "A"
        world_desc = "low BM25 + low recall → ceiling artifact (relevant docs missing from pool)"

    print(f"\n  >> WORLD {world}: {world_desc}")

    return {
        "dataset":             label,
        "n_queries":           len(cached_qids),
        "bm25_MRR@10":         bm25_mrr10,
        "bm25_NDCG@10":        bm25_ndcg10,
        "pool_recall_median":  recall_median,
        "pool_recall_mean":    recall_mean,
        "zero_recall_count":   zero_recall_count,
        "zero_recall_frac":    zero_recall_frac,
        "world":               world,
        "world_desc":          world_desc,
        "type_check": {
            "qid_type":          type(sample_qid).__name__,
            "pool_doc_id_type":  type(sample_pool_doc).__name__,
            "qrel_doc_id_type":  type(sample_qrel_doc).__name__,
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for label, cfg in DATASETS.items():
        results[label] = run_dataset_check(label, cfg["dataset_id"], cfg["cache_dir"])

    # Cross-check summary
    print("\n" + "=" * 70)
    print("CROSS-DATASET SUMMARY")
    print("=" * 70)
    for label, r in results.items():
        if not r:
            continue
        print(f"\n  {label}:")
        print(f"    BM25 MRR@10={r['bm25_MRR@10']:.4f}  NDCG@10={r['bm25_NDCG@10']:.4f}")
        print(f"    pool recall median={r['pool_recall_median']:.3f}  zero-recall={r['zero_recall_frac']:.1%}")
        print(f"    WORLD {r['world']}: {r['world_desc']}")

    # Overall verdict
    worlds = {r["world"] for r in results.values() if r}
    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    if "B" in worlds:
        print("\n  CRITICAL — World B detected. JOIN/EVAL BUG present.")
        print("  Stop. Identify the doc_id/query_id type mismatch and fix the join.")
        print("  Re-run session 3 after fix. Do not proceed to session 4.")
    elif worlds == {"A"}:
        print("\n  World A — ceiling artifact. Relevant docs missing from pool.")
        print("  Fix: rebuild MS MARCO pool with judged docs injected, re-run session 3 confirmation.")
    elif "A" in worlds and "C" in worlds:
        ms = results.get("msmarco-dev-2k", {})
        dl = results.get("trec-dl-19", {})
        print(f"\n  Mixed: MS MARCO = World {ms.get('world','?')}, DL-19 = World {dl.get('world','?')}")
        for lbl, r in results.items():
            if r.get("world") == "A":
                print(f"  World A dataset: {lbl} — check pool construction or query selection.")
    elif worlds == {"C"}:
        print("\n  World C — genuinely weak signal. Pool and eval are healthy.")
        print("  Reframe: session 3's +44.9% is relative within a characterization study.")
        print("  Absolute MRR@10=0.0113 must always appear beside BM25 reference in thesis.")
        print("  Proceed to session 4 (aggregator variants + layer selection) with this framing.")
    else:
        print(f"\n  Worlds: {worlds}. Review per-dataset details above.")

    out_path = RESULTS_DIR / "floor_check.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

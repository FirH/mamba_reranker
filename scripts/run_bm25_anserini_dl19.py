"""BM25 retrieval on TREC DL-19 using Pyserini's prebuilt MS MARCO passage index.

Provides the proper Anserini BM25 baseline (NDCG@10 ≈ 0.506, literature) that the
LaTIM and cross-encoder scripts reference. The prebuilt index (~3 GB) is downloaded
automatically on first run to ~/.cache/pyserini/.

BM25 params: k1=0.9, b=0.4 (standard Anserini MS MARCO passage defaults).

Usage::
    python scripts/run_bm25_anserini_dl19.py
    python scripts/run_bm25_anserini_dl19.py --top-k 100
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Pyserini needs JAVA_HOME pointing at a JDK with libjvm.so; the JRE at this path
# satisfies jnius even without javac on PATH.
if "JAVA_HOME" not in os.environ:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
RESULTS_FILE = Path("results/bm25_anserini_dl19.json")

PREBUILT_INDEX = "msmarco-v1-passage"
BM25_K1 = 0.9
BM25_B = 0.4


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def per_query_ndcg(run: dict, qrels: dict, cutoff: int) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{cutoff}"})
    return {qid: m[f"ndcg_cut_{cutoff}"] for qid, m in ev.evaluate(run).items()}


def per_query_mrr10(run: dict, qrels: dict) -> dict[str, float]:
    binary = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))[:10])
        for q, docs in run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


def mean(d: dict[str, float]) -> float:
    vals = list(d.values())
    return sum(vals) / len(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top-k", type=int, default=1000,
                   help="Documents retrieved per query (default 1000).")
    p.add_argument("--k1", type=float, default=BM25_K1)
    p.add_argument("--b", type=float, default=BM25_B)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        print("pyserini is not installed.\nRun:  pip install pyserini", file=sys.stderr)
        sys.exit(1)

    # ---- Load dataset ----
    print("Loading ir_datasets …")
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    judged_qids = sorted(qrels.keys() & queries.keys())
    print(f"  {len(judged_qids)} judged queries with qrels.")

    # ---- Load Pyserini searcher ----
    print(f"Loading prebuilt index '{PREBUILT_INDEX}' (downloads ~3 GB on first run) …")
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT_INDEX)
    searcher.set_bm25(args.k1, args.b)
    print(f"  BM25 k1={args.k1}, b={args.b}")

    # ---- Retrieve ----
    run: dict[str, dict[str, float]] = {}
    for qid in judged_qids:
        hits = searcher.search(queries[qid], k=args.top_k)
        run[qid] = {hit.docid: hit.score for hit in hits}
        print(f"  qid={qid}  hits={len(hits)}", flush=True)

    # ---- Evaluate ----
    scored_qids = sorted(set(run) & set(qrels))
    qrels_eval = {q: qrels[q] for q in scored_qids}
    run_eval = {q: run[q] for q in scored_qids}

    ndcg10_pq  = per_query_ndcg(run_eval, qrels_eval, 10)
    ndcg100_pq = per_query_ndcg(run_eval, qrels_eval, 100)
    mrr_pq = per_query_mrr10(run_eval, qrels_eval)
    N = len(scored_qids)

    print(f"\n{'='*60}")
    print(f"  Anserini BM25 — TREC DL-19 (N={N})")
    print(f"  Index: {PREBUILT_INDEX}  k1={args.k1}  b={args.b}")
    print(f"{'='*60}")
    print(f"\n  {'System':<38}  {'NDCG@10':>9}  {'NDCG@100':>9}  {'MRR@10':>9}")
    print(f"  {'-'*60}")
    print(f"  {'BM25 (Anserini, this run)':<38}  "
          f"{mean(ndcg10_pq):>9.4f}  {mean(ndcg100_pq):>9.4f}  {mean(mrr_pq):>9.4f}")
    print(f"\n  For comparison:")
    print(f"  {'LaTIM best (layer 7)':<38}  {'0.0882':>9}  {'':>9}  {'0.2554':>9}")
    print(f"  {'Cross-encoder MiniLM-L6':<38}  {'0.7358':>9}  {'':>9}  {'0.9826':>9}")
    print(f"{'='*60}\n")

    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "system": "bm25_anserini",
        "index": PREBUILT_INDEX,
        "params": {"k1": args.k1, "b": args.b, "top_k": args.top_k},
        "scores": {
            "NDCG@10":  mean(ndcg10_pq),
            "NDCG@100": mean(ndcg100_pq),
            "MRR@10":   mean(mrr_pq),
        },
        "per_query": {
            "ndcg10":  ndcg10_pq,
            "ndcg100": ndcg100_pq,
            "mrr10":   mrr_pq,
        },
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()

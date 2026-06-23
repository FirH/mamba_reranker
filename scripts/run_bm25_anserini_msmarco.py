"""BM25 retrieval on MS MARCO dev (2000 queries) using Pyserini's prebuilt MS MARCO passage index.

Evaluates MRR@100 to match the evaluation protocol used in the 48-layer experiments.
BM25 params: k1=0.9, b=0.4 (standard Anserini MS MARCO passage defaults).

Usage::
    python scripts/run_bm25_anserini_msmarco.py
    python scripts/run_bm25_anserini_msmarco.py --top-k 100
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

if "JAVA_HOME" not in os.environ:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval

DATASET_ID = "msmarco-passage/dev/small"
RESULTS_FILE = Path("results/bm25_anserini_msmarco.json")

PREBUILT_INDEX = "msmarco-v1-passage"
BM25_K1 = 0.9
BM25_B = 0.4
N_QUERIES = 2000
SEED = 42


def mean(d: dict[str, float]) -> float:
    vals = list(d.values())
    return sum(vals) / len(vals) if vals else 0.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--top-k", type=int, default=1000,
                   help="Documents retrieved per query (default 1000).")
    p.add_argument("--k1", type=float, default=BM25_K1)
    p.add_argument("--b", type=float, default=BM25_B)
    p.add_argument("--n-queries", type=int, default=N_QUERIES,
                   help="Number of queries to sample (default 2000).")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from pyserini.search.lucene import LuceneSearcher
    except ImportError:
        print("pyserini is not installed.\nRun:  pip install pyserini", file=sys.stderr)
        sys.exit(1)

    print("Loading ir_datasets …")
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    judged_qids = sorted(qrels.keys() & queries.keys())
    print(f"  {len(judged_qids)} queries with qrels available.")

    random.seed(args.seed)
    sampled_qids = random.sample(judged_qids, min(args.n_queries, len(judged_qids)))
    sampled_qids = sorted(sampled_qids)
    print(f"  Sampled {len(sampled_qids)} queries (seed={args.seed}).")

    print(f"Loading prebuilt index '{PREBUILT_INDEX}' (downloads ~3 GB on first run) …")
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT_INDEX)
    searcher.set_bm25(args.k1, args.b)
    print(f"  BM25 k1={args.k1}, b={args.b}")

    run: dict[str, dict[str, float]] = {}
    for i, qid in enumerate(sampled_qids):
        hits = searcher.search(queries[qid], k=args.top_k)
        run[qid] = {hit.docid: hit.score for hit in hits}
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(sampled_qids)} queries done …", flush=True)

    scored_qids = sorted(set(run) & set(qrels))
    qrels_eval = {q: qrels[q] for q in scored_qids}
    run_eval = {q: run[q] for q in scored_qids}

    def truncate_run(r: dict[str, dict[str, float]], cutoff: int) -> dict[str, dict[str, float]]:
        return {
            q: dict(sorted(docs.items(), key=lambda kv: -kv[1])[:cutoff])
            for q, docs in r.items()
        }

    binary_qrels = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels_eval.items()}
    ev100 = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
    ev10  = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
    mrr100_pq = {qid: m["recip_rank"] for qid, m in ev100.evaluate(truncate_run(run_eval, 100)).items()}
    mrr10_pq  = {qid: m["recip_rank"] for qid, m in ev10.evaluate(truncate_run(run_eval, 10)).items()}

    N = len(scored_qids)
    print(f"\n{'='*60}")
    print(f"  Anserini BM25 — MS MARCO Dev (N={N})")
    print(f"  Index: {PREBUILT_INDEX}  k1={args.k1}  b={args.b}")
    print(f"{'='*60}")
    print(f"\n  {'System':<38}  {'MRR@10':>9}  {'MRR@100':>9}")
    print(f"  {'-'*60}")
    print(f"  {'BM25 (Anserini, this run)':<38}  "
          f"{mean(mrr10_pq):>9.4f}  {mean(mrr100_pq):>9.4f}")
    print(f"{'='*60}\n")

    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "seed": args.seed,
        "system": "bm25_anserini",
        "index": PREBUILT_INDEX,
        "params": {"k1": args.k1, "b": args.b, "top_k": args.top_k},
        "scores": {
            "MRR@10": mean(mrr10_pq),
            "MRR@100": mean(mrr100_pq),
        },
        "per_query": {
            "mrr10": mrr10_pq,
            "mrr100": mrr100_pq,
        },
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()

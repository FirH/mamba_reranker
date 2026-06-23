"""Cross-encoder reranking on TREC DL-19 for comparison against LaTIM / Mamba baselines.

Uses the same BM25 candidate pool (cache/trec-dl-19/*.npz, top-1000 per query) as the
LaTIM pipeline, so NDCG@10 / MRR@10 numbers are directly comparable.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (MS-MARCO trained, ~22M params).
Install dep:   pip install sentence-transformers

Usage::
    python scripts/run_crossencoder_dl19.py
    python scripts/run_crossencoder_dl19.py --model cross-encoder/ms-marco-MiniLM-L-2-v2
    python scripts/run_crossencoder_dl19.py --batch-size 64 --device cuda
    python scripts/run_crossencoder_dl19.py --limit 10   # quick smoke test
    python scripts/run_crossencoder_dl19.py --reset      # ignore checkpoint, restart
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
CACHE_DIR = Path("cache/trec-dl-19")
RESULTS_FILE = Path("results/crossencoder_dl19.json")
CHECKPOINT_FILE = Path("results/crossencoder_dl19_checkpoint.json")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ---------------------------------------------------------------------------
# Metric helpers (same as run_latim_dl19.py)
# ---------------------------------------------------------------------------


def per_query_ndcg10(run: dict, qrels: dict) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {qid: m["ndcg_cut_10"] for qid, m in ev.evaluate(run).items()}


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
# Checkpoint I/O
# ---------------------------------------------------------------------------


def load_checkpoint() -> dict[str, dict[str, float]]:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_checkpoint(scores: dict[str, dict[str, float]]) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as fh:
        json.dump(scores, fh)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="HuggingFace cross-encoder model id.")
    p.add_argument("--batch-size", type=int, default=32,
                   help="Pairs per forward pass (default 32).")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="cpu",
                   help='Inference device: "cpu", "cuda", "cuda:0", etc.')
    p.add_argument("--limit", type=int, default=None,
                   help="Cap number of queries (debug/smoke).")
    p.add_argument("--reset", action="store_true",
                   help="Ignore checkpoint and restart from scratch.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("sentence-transformers is not installed.\n"
              "Run:  pip install sentence-transformers", file=sys.stderr)
        sys.exit(1)

    # ---- Load dataset ----
    print("Loading ir_datasets …")
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    # BM25 reference run (doc-id-order baseline, same as LaTIM script)
    bm25_run: dict[str, dict[str, float]] = {}
    bm25_by_query: dict[str, list[tuple[int, str]]] = {}
    for pos, sd in enumerate(dataset.scoreddocs_iter()):
        bm25_by_query.setdefault(sd.query_id, []).append((pos, sd.doc_id))
    for qid, items in bm25_by_query.items():
        ordered = sorted(items, key=lambda x: x[0])
        bm25_run[qid] = {d: float(len(ordered) - r) for r, (_, d) in enumerate(ordered)}

    print("Opening docstore …")
    docstore = dataset.docs_store()

    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not cache_files:
        raise FileNotFoundError(
            f"No cache files in {CACHE_DIR}. Build the DL-19 candidate cache first."
        )
    if args.limit is not None:
        cache_files = cache_files[: args.limit]

    # ---- Load model ----
    print(f"Loading cross-encoder: {args.model} …")
    model = CrossEncoder(args.model, max_length=args.max_length, device=args.device)

    # ---- Scoring loop with checkpointing ----
    # scores: {qid: {doc_id: float}}
    scores: dict[str, dict[str, float]] = {} if args.reset else load_checkpoint()
    if scores:
        print(f"Resuming: {len(scores)} queries already scored.")

    for cache_path in cache_files:
        qid = cache_path.stem
        if qid in scores:
            continue
        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue

        cache_data = np.load(cache_path, allow_pickle=True)
        candidates: list[tuple[str, str]] = []
        for doc_id in (str(d) for d in cache_data["doc_ids"]):
            try:
                candidates.append((doc_id, docstore.get(doc_id).text))
            except KeyError:
                pass
        if not candidates:
            print(f"  [SKIP] {qid}: no docs fetched.")
            continue

        print(f"  Scoring qid={qid} ({len(candidates)} docs) …", flush=True)
        pairs = [(query_text, doc_text) for _, doc_text in candidates]
        raw_scores = model.predict(pairs, batch_size=args.batch_size, show_progress_bar=False)
        scores[qid] = {doc_id: float(s) for (doc_id, _), s in zip(candidates, raw_scores)}
        save_checkpoint(scores)

    # ---- Evaluate ----
    scored_qids = sorted(set(scores) & set(qrels) & set(bm25_run))
    if not scored_qids:
        print("No scored queries to evaluate.")
        return

    qrels_eval = {q: qrels[q] for q in scored_qids}
    bm25_eval = {q: bm25_run[q] for q in scored_qids}
    ce_run = {q: scores[q] for q in scored_qids}

    bm25_ndcg_pq = per_query_ndcg10(bm25_eval, qrels_eval)
    ce_ndcg_pq = per_query_ndcg10(ce_run, qrels_eval)
    bm25_mrr_pq = per_query_mrr10(bm25_eval, qrels_eval)
    ce_mrr_pq = per_query_mrr10(ce_run, qrels_eval)

    N = len(scored_qids)
    print(f"\n{'='*60}")
    print(f"  Cross-encoder reranking — TREC DL-19 (N={N})")
    print(f"  Model: {args.model}")
    print(f"{'='*60}")
    print(f"\n  {'System':<38}  {'NDCG@10':>9}  {'MRR@10':>9}")
    print(f"  {'-'*60}")
    print(f"  {'BM25 (doc-id-order ref)':<38}  "
          f"{mean(bm25_ndcg_pq):>9.4f}  {mean(bm25_mrr_pq):>9.4f}")
    print(f"  {'Cross-encoder':<38}  "
          f"{mean(ce_ndcg_pq):>9.4f}  {mean(ce_mrr_pq):>9.4f}")
    print(f"\n  Literature BM25 reference (Anserini): NDCG@10 ≈ 0.506")
    print(f"  LaTIM best (layer 7):                 NDCG@10 = 0.0882")
    print(f"{'='*60}\n")

    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "system": "cross-encoder",
        "model": args.model,
        "scores": {
            "BM25_docid_order": {
                "NDCG@10": mean(bm25_ndcg_pq),
                "MRR@10": mean(bm25_mrr_pq),
            },
            "cross_encoder": {
                "NDCG@10": mean(ce_ndcg_pq),
                "MRR@10": mean(ce_mrr_pq),
            },
        },
        "per_query": {
            "ndcg10": ce_ndcg_pq,
            "mrr10": ce_mrr_pq,
        },
        "literature_references": {
            "BM25_anserini_NDCG10": 0.506,
            "LaTIM_best_layer7_NDCG10": 0.0882,
        },
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()

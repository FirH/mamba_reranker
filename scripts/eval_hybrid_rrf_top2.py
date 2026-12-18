"""Hybrid RRF (Anserini BM25 + Mamba) for the two best rank_perquery configs.

Configs:
  M1 — rank_perquery, Δ only,   all 48 layers
  M2 — rank_perquery, Δ + B,    all 48 layers

Arms per config:
  A0 — BM25-only (Anserini, k1=0.9, b=0.4)
  A1 — Mamba-only (from cache, no GPU)
  A2 — Hybrid RRF(BM25, Mamba), k=60

Metrics:
  DL-19:    NDCG@10
  MS MARCO: MRR@10, MRR@100

Saves: results/hybrid_rrf_top2.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import ir_datasets
import numpy as np
import pytrec_eval
from tqdm import tqdm

if "JAVA_HOME" not in os.environ:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mamba_reranker.runner import ScoringRunner

RESULTS_DIR    = Path("results")
MSMARCO_CACHE  = Path("cache/msmarco-dev")
DL19_CACHE     = Path("cache/trec-dl-19")
MSMARCO_ID     = "msmarco-passage/dev/small"
DL19_ID        = "msmarco-passage/trec-dl-2019/judged"
PREBUILT_INDEX = "msmarco-v1-passage"
BM25_K1, BM25_B = 0.9, 0.4
TOP_K = 1000
RRF_K = 60

MAMBA_CONFIGS = {
    "M1_rank_delta_48":   {"matrices": ["delta"],          "reduce": {"delta": "mean", "B": "l2norm", "C": "l2norm"}, "normalize": "rank_perquery", "aggregate": "arithmetic_mean", "layers": "all", "rrf_k": 60},
    "M2_rank_deltaB_48":  {"matrices": ["delta", "B"],     "reduce": {"delta": "mean", "B": "l2norm", "C": "l2norm"}, "normalize": "rank_perquery", "aggregate": "arithmetic_mean", "layers": "all", "rrf_k": 60},
}


def _load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    ds = ir_datasets.load(dataset_id)
    qrels: dict[str, dict[str, int]] = {}
    for q in ds.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = int(q.relevance)
    return qrels


def _load_queries(dataset_id: str) -> dict[str, str]:
    ds = ir_datasets.load(dataset_id)
    return {q.query_id: q.text for q in ds.queries_iter()}


def _cached_qids(cache_dir: Path, qrels: dict) -> list[str]:
    return sorted(p.stem for p in cache_dir.glob("*.npz") if p.stem in qrels)


def _mean(d: dict) -> float:
    v = list(d.values())
    return float(np.mean(v)) if v else 0.0


def _ndcg(run: dict, qrels: dict, cutoff: int) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{cutoff}"})
    return {qid: m[f"ndcg_cut_{cutoff}"] for qid, m in ev.evaluate(run).items()}


def _mrr(run: dict, qrels: dict, cutoff: int) -> dict[str, float]:
    binary = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: -kv[1])[:cutoff])
        for q, docs in run.items() if q in binary
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


def build_bm25_run(searcher, queries: dict[str, str], qids: list[str]) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc="  BM25 (Anserini)", unit="q", leave=False):
        hits = searcher.search(queries[qid], k=TOP_K)
        run[qid] = {hit.docid: float(hit.score) for hit in hits}
    return run


def build_mamba_run(cfg_name: str, cfg: dict, cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    runner = ScoringRunner(dict(cfg), cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc=f"  Mamba {cfg_name}", unit="q", leave=False):
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


def rrf_fuse(bm25_run: dict, mamba_run: dict, qids: list[str], k: int = RRF_K) -> dict[str, dict[str, float]]:
    fused: dict[str, dict[str, float]] = {}
    for qid in qids:
        bm25_scores  = bm25_run.get(qid, {})
        mamba_scores = mamba_run.get(qid, {})
        all_docs = set(bm25_scores) | set(mamba_scores)
        bm25_rank = {
            doc: rank for rank, (doc, _) in
            enumerate(sorted(bm25_scores.items(), key=lambda x: -x[1]), 1)
        }
        mamba_rank = {
            doc: rank for rank, (doc, _) in
            enumerate(sorted(mamba_scores.items(), key=lambda x: -x[1]), 1)
        }
        fused[qid] = {
            doc: (1 / (k + bm25_rank[doc])  if doc in bm25_rank  else 0.0) +
                 (1 / (k + mamba_rank[doc]) if doc in mamba_rank else 0.0)
            for doc in all_docs
        }
    return fused


def eval_config(cfg_name: str, cfg: dict, bm25_ms: dict, bm25_dl19: dict,
                ms_qids: list, dl19_qids: list, ms_qrels: dict, dl19_qrels: dict) -> dict:
    print(f"\n  [{cfg_name}]")

    # Mamba arms
    mamba_ms   = build_mamba_run(cfg_name, cfg, MSMARCO_CACHE, ms_qids)
    mamba_dl19 = build_mamba_run(cfg_name, cfg, DL19_CACHE,    dl19_qids)

    # Hybrid RRF
    hybrid_ms   = rrf_fuse(bm25_ms,   mamba_ms,   ms_qids,   RRF_K)
    hybrid_dl19 = rrf_fuse(bm25_dl19, mamba_dl19, dl19_qids, RRF_K)

    return {
        "mamba_only": {
            "ms_mrr10":    _mean(_mrr(mamba_ms,   ms_qrels,   10)),
            "ms_mrr100":   _mean(_mrr(mamba_ms,   ms_qrels,   100)),
            "dl19_ndcg10": _mean(_ndcg(mamba_dl19, dl19_qrels, 10)),
        },
        "hybrid_rrf": {
            "ms_mrr10":    _mean(_mrr(hybrid_ms,   ms_qrels,   10)),
            "ms_mrr100":   _mean(_mrr(hybrid_ms,   ms_qrels,   100)),
            "dl19_ndcg10": _mean(_ndcg(hybrid_dl19, dl19_qrels, 10)),
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Anserini index ...")
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT_INDEX)
    searcher.set_bm25(BM25_K1, BM25_B)

    print("Loading datasets ...")
    ms_qrels    = _load_qrels(MSMARCO_ID)
    dl19_qrels  = _load_qrels(DL19_ID)
    ms_queries  = _load_queries(MSMARCO_ID)
    dl19_queries = _load_queries(DL19_ID)
    ms_qids     = _cached_qids(MSMARCO_CACHE, ms_qrels)
    dl19_qids   = _cached_qids(DL19_CACHE,    dl19_qrels)
    print(f"  MS MARCO: {len(ms_qids)} queries | DL-19: {len(dl19_qids)} queries")

    # BM25 runs (once, shared across configs)
    print("\nBuilding BM25 runs ...")
    bm25_ms   = build_bm25_run(searcher, ms_queries,    ms_qids)
    bm25_dl19 = build_bm25_run(searcher, dl19_queries,  dl19_qids)

    bm25_results = {
        "ms_mrr10":    _mean(_mrr(bm25_ms,   ms_qrels,   10)),
        "ms_mrr100":   _mean(_mrr(bm25_ms,   ms_qrels,   100)),
        "dl19_ndcg10": _mean(_ndcg(bm25_dl19, dl19_qrels, 10)),
    }
    print(f"  BM25: MS MRR@10={bm25_results['ms_mrr10']:.4f}  "
          f"MRR@100={bm25_results['ms_mrr100']:.4f}  "
          f"DL19 NDCG@10={bm25_results['dl19_ndcg10']:.4f}")

    # Per-config evaluation
    config_results = {}
    for cfg_name, cfg in MAMBA_CONFIGS.items():
        config_results[cfg_name] = eval_config(
            cfg_name, cfg, bm25_ms, bm25_dl19,
            ms_qids, dl19_qids, ms_qrels, dl19_qrels,
        )

    # Print summary table
    print(f"\n{'='*76}")
    print(f"  {'System':<36} {'MS MRR@10':>10} {'MS MRR@100':>11} {'DL19 NDCG@10':>13}")
    print(f"  {'-'*74}")

    def row(label, r):
        print(f"  {label:<36} {r['ms_mrr10']:>10.4f} {r['ms_mrr100']:>11.4f} {r['dl19_ndcg10']:>13.4f}")

    row("Anserini BM25 (reference)", bm25_results)
    print(f"  {'-'*74}")
    for cfg_name, res in config_results.items():
        label = cfg_name.replace("_", " ")
        row(f"{label} — Mamba only", res["mamba_only"])
        row(f"{label} — Hybrid RRF", res["hybrid_rrf"])
        print(f"  {'-'*74}")

    # Save
    out = {
        "bm25_params": {"index": PREBUILT_INDEX, "k1": BM25_K1, "b": BM25_B, "rrf_k": RRF_K},
        "bm25": bm25_results,
        "configs": config_results,
    }
    out_path = RESULTS_DIR / "hybrid_rrf_top2.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

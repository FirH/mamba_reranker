"""Kendall tau comparison: best RRF hybrid ranking vs LaTIM layer-7 / layer-33 rankings.

Best RRF setting = M1_rank_delta_48 hybrid_rrf (BM25 Anserini k1=0.9,b=0.4 +
Mamba delta-only, rank_perquery, 48-layer, RRF k=60) — highest hybrid_rrf
score in results/hybrid_rrf_top2.json on both DL-19 NDCG@10 and MS MARCO MRR@10.

For each dataset (DL-19: 43 queries from results/latim_dl19_checkpoint.json,
MS MARCO: 100 queries from results/latim_msmarco_checkpoint.json), we:
  1. Rebuild the RRF-fused ranking for that query set.
  2. Extract the LaTIM layer-7 and layer-33 rankings from the checkpoint's
     per-layer decomposition scores (already computed, no GPU needed).
  3. Compute per-query Kendall tau between RRF ranking and each LaTIM layer
     ranking, restricted to the doc set shared by both rankings.

Saves results/rrf_vs_latim_tau.json and a markdown table at
results/rrf_vs_latim_tau.md.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau

if "JAVA_HOME" not in os.environ:
    os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-21-openjdk-amd64"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mamba_reranker.runner import ScoringRunner

RESULTS_DIR = Path("results")
DL19_CACHE = Path("cache/trec-dl-19")
MSMARCO_CACHE = Path("cache/msmarco-dev")
DL19_ID = "msmarco-passage/trec-dl-2019/judged"
MSMARCO_ID = "msmarco-passage/dev/small"
PREBUILT_INDEX = "msmarco-v1-passage"
BM25_K1, BM25_B = 0.9, 0.4
RRF_K = 60
TOP_K = 1000
LAYERS_TO_COMPARE = [7, 33]

M1_CFG = {
    "matrices": ["delta"],
    "reduce": {"delta": "mean", "B": "l2norm", "C": "l2norm"},
    "normalize": "rank_perquery",
    "aggregate": "arithmetic_mean",
    "layers": "all",
    "rrf_k": RRF_K,
}


def build_bm25_run(searcher, queries: dict[str, str], qids: list[str]) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for qid in qids:
        hits = searcher.search(queries[qid], k=TOP_K)
        run[qid] = {hit.docid: float(hit.score) for hit in hits}
    return run


def build_mamba_run(cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    runner = ScoringRunner(dict(M1_CFG), cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in qids:
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


def rrf_fuse(bm25_run: dict, mamba_run: dict, qids: list[str], k: int = RRF_K) -> dict[str, dict[str, float]]:
    fused: dict[str, dict[str, float]] = {}
    for qid in qids:
        bm25_scores = bm25_run.get(qid, {})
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
            doc: (1 / (k + bm25_rank[doc]) if doc in bm25_rank else 0.0) +
                 (1 / (k + mamba_rank[doc]) if doc in mamba_rank else 0.0)
            for doc in all_docs
        }
    return fused


def latim_layer_run(latim_real: dict, qids: list[str], layer: int) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    layer_key = str(layer)
    for qid in qids:
        docs = latim_real.get(qid, {})
        run[qid] = {doc_id: scores[layer_key] for doc_id, scores in docs.items() if layer_key in scores}
    return run


def per_query_tau(rrf_run: dict, latim_run: dict, qids: list[str]) -> dict[str, float]:
    taus: dict[str, float] = {}
    for qid in qids:
        rrf_docs = rrf_run.get(qid, {})
        latim_docs = latim_run.get(qid, {})
        common = sorted(set(rrf_docs) & set(latim_docs))
        if len(common) < 2:
            continue
        rrf_vec = [rrf_docs[d] for d in common]
        latim_vec = [latim_docs[d] for d in common]
        tau, _ = kendalltau(rrf_vec, latim_vec)
        if tau == tau:  # not NaN
            taus[qid] = float(tau)
    return taus


def summarize(taus: dict[str, float]) -> dict[str, float]:
    vals = list(taus.values())
    return {
        "n_queries": len(vals),
        "mean_tau": float(np.mean(vals)) if vals else float("nan"),
        "median_tau": float(np.median(vals)) if vals else float("nan"),
        "std_tau": float(np.std(vals)) if vals else float("nan"),
    }


def main() -> None:
    print("Loading Anserini index ...")
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT_INDEX)
    searcher.set_bm25(BM25_K1, BM25_B)

    import ir_datasets

    print("Loading LaTIM checkpoints ...")
    dl19_latim = json.load(open(RESULTS_DIR / "latim_dl19_checkpoint.json"))["real"]
    ms_latim = json.load(open(RESULTS_DIR / "latim_msmarco_checkpoint.json"))["real"]

    dl19_qids = sorted(dl19_latim.keys())
    ms_qids = sorted(ms_latim.keys())
    print(f"  DL-19: {len(dl19_qids)} queries | MS MARCO: {len(ms_qids)} queries")

    dl19_queries = {q.query_id: q.text for q in ir_datasets.load(DL19_ID).queries_iter()}
    ms_queries = {q.query_id: q.text for q in ir_datasets.load(MSMARCO_ID).queries_iter()}

    print("Building BM25 runs ...")
    bm25_dl19 = build_bm25_run(searcher, dl19_queries, dl19_qids)
    bm25_ms = build_bm25_run(searcher, ms_queries, ms_qids)

    print("Building Mamba (M1_rank_delta_48) runs from cache ...")
    mamba_dl19 = build_mamba_run(DL19_CACHE, dl19_qids)
    mamba_ms = build_mamba_run(MSMARCO_CACHE, ms_qids)

    print("Fusing RRF ...")
    rrf_dl19 = rrf_fuse(bm25_dl19, mamba_dl19, dl19_qids)
    rrf_ms = rrf_fuse(bm25_ms, mamba_ms, ms_qids)

    out: dict = {
        "rrf_setting": "M1_rank_delta_48 (BM25 Anserini + Mamba delta-only, "
                        "rank_perquery, 48-layer, RRF k=60) — best hybrid_rrf "
                        "config in results/hybrid_rrf_top2.json",
        "datasets": {},
    }

    for dataset_name, qids, rrf_run, latim_real in [
        ("DL-19", dl19_qids, rrf_dl19, dl19_latim),
        ("MS MARCO dev", ms_qids, rrf_ms, ms_latim),
    ]:
        out["datasets"][dataset_name] = {}
        for layer in LAYERS_TO_COMPARE:
            latim_run = latim_layer_run(latim_real, qids, layer)
            taus = per_query_tau(rrf_run, latim_run, qids)
            summary = summarize(taus)
            out["datasets"][dataset_name][f"layer_{layer}"] = {
                "summary": summary,
                "per_query_tau": taus,
            }
            print(f"  [{dataset_name}] RRF vs LaTIM layer {layer}: "
                  f"mean_tau={summary['mean_tau']:.4f} median_tau={summary['median_tau']:.4f} "
                  f"(n={summary['n_queries']})")

    out_path = RESULTS_DIR / "rrf_vs_latim_tau.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

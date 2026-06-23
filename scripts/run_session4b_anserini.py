"""Session 4b (Anserini) — Hybrid BM25 ⊕ Mamba RRF fusion.

Replaces the rank_bm25 on-pool approach with Pyserini's prebuilt MS MARCO
passage index (global IDF, consistent with baselines.md).

Arms:
  A0 — BM25-only (Anserini)
  A1 — Mamba last_8 + identity + delta_only (cache)
  A2 — RRF(BM25, Mamba) k=60
  A3 — k-sweep: k in {10, 20, 40, 60, 80, 100}

Metrics:
  DL-19:    NDCG@10, NDCG@100
  MS MARCO: MRR@10,  MRR@100

Saves: results/hybrid_rrf_anserini.json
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

RESULTS_DIR   = Path("results")
MSMARCO_CACHE = Path("cache/msmarco-dev")
DL19_CACHE    = Path("cache/trec-dl-19")
MSMARCO_ID    = "msmarco-passage/dev/small"
DL19_ID       = "msmarco-passage/trec-dl-2019/judged"
PREBUILT_INDEX = "msmarco-v1-passage"
BM25_K1, BM25_B = 0.9, 0.4
TOP_K = 1000

# Anserini baseline references (from baselines.md)
BM25_REF = {
    "ms_mrr10":    0.1889,
    "ms_mrr100":   0.1997,
    "dl19_ndcg10": 0.5058,
    "dl19_ndcg100":0.5018,
}

# Session 4a best-generalising Mamba config
LAST8_CFG = {
    "matrices":  ["delta"],
    "reduce":    {"delta": "mean"},
    "normalize": "identity",
    "aggregate": "arithmetic_mean",
    "layers":    list(range(40, 48)),
    "rrf_k":     60,
}

K_SWEEP = [10, 20, 40, 60, 80, 100]


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    ds = ir_datasets.load(dataset_id)
    qrels: dict[str, dict[str, int]] = {}
    for q in ds.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = int(q.relevance)
    return qrels


def _cached_qids(cache_dir: Path, qrels: dict) -> list[str]:
    return sorted(p.stem for p in cache_dir.glob("*.npz") if p.stem in qrels)


def _load_queries(dataset_id: str) -> dict[str, str]:
    ds = ir_datasets.load(dataset_id)
    return {q.query_id: q.text for q in ds.queries_iter()}


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# BM25 arm (Anserini)
# ---------------------------------------------------------------------------

def build_bm25_run(
    searcher,
    queries: dict[str, str],
    qids: list[str],
    top_k: int = TOP_K,
) -> dict[str, dict[str, float]]:
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc="  BM25 (Anserini)", unit="q", leave=False):
        hits = searcher.search(queries[qid], k=top_k)
        run[qid] = {hit.docid: hit.score for hit in hits}
    return run


# ---------------------------------------------------------------------------
# Mamba arm (cache)
# ---------------------------------------------------------------------------

def build_mamba_run(cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    runner = ScoringRunner(dict(LAST8_CFG), cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc="  Mamba (cache)", unit="q", leave=False):
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def rrf_fuse(
    bm25_run: dict[str, dict[str, float]],
    mamba_run: dict[str, dict[str, float]],
    qids: list[str],
    k: int,
) -> dict[str, dict[str, float]]:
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


# ---------------------------------------------------------------------------
# Randomization test
# ---------------------------------------------------------------------------

def paired_rand_test(a: np.ndarray, b: np.ndarray,
                     n_perms: int = 10_000, seed: int = 42) -> float:
    rng  = np.random.default_rng(seed)
    diff = a - b
    obs  = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perms, len(diff)))
    return float(((signs * diff).mean(axis=1) >= obs).mean())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("SESSION 4b (Anserini) — Hybrid BM25 ⊕ Mamba RRF fusion")
    print("=" * 68)

    # Load searcher
    print(f"\nLoading Anserini index '{PREBUILT_INDEX}' ...")
    from pyserini.search.lucene import LuceneSearcher
    searcher = LuceneSearcher.from_prebuilt_index(PREBUILT_INDEX)
    searcher.set_bm25(BM25_K1, BM25_B)
    print(f"  k1={BM25_K1}, b={BM25_B}")

    # Load datasets
    print("\nLoading qrels and queries ...")
    ms_qrels    = _load_qrels(MSMARCO_ID)
    dl19_qrels  = _load_qrels(DL19_ID)
    ms_queries  = _load_queries(MSMARCO_ID)
    dl19_queries = _load_queries(DL19_ID)
    ms_qids     = _cached_qids(MSMARCO_CACHE, ms_qrels)
    dl19_qids   = _cached_qids(DL19_CACHE,    dl19_qrels)
    print(f"  MS MARCO: {len(ms_qids)} queries | DL-19: {len(dl19_qids)} queries")

    # BM25 runs
    print("\nBuilding BM25 runs (Anserini) ...")
    ms_bm25   = build_bm25_run(searcher, ms_queries,   ms_qids)
    dl19_bm25 = build_bm25_run(searcher, dl19_queries, dl19_qids)

    # Mamba runs
    print("\nBuilding Mamba runs (cache) ...")
    ms_mamba   = build_mamba_run(MSMARCO_CACHE, ms_qids)
    dl19_mamba = build_mamba_run(DL19_CACHE,    dl19_qids)

    # --------------- A0: BM25-only ---------------
    print("\nEvaluating A0 (BM25-only) ...")
    a0_ms_mrr10   = _mrr(ms_bm25,   ms_qrels,   10)
    a0_ms_mrr100  = _mrr(ms_bm25,   ms_qrels,   100)
    a0_dl19_ndcg10  = _ndcg(dl19_bm25, dl19_qrels, 10)
    a0_dl19_ndcg100 = _ndcg(dl19_bm25, dl19_qrels, 100)

    # --------------- A1: Mamba-only ---------------
    print("Evaluating A1 (Mamba-only) ...")
    a1_ms_mrr10   = _mrr(ms_mamba,   ms_qrels,  10)
    a1_ms_mrr100  = _mrr(ms_mamba,   ms_qrels,  100)
    a1_dl19_ndcg10  = _ndcg(dl19_mamba, dl19_qrels, 10)
    a1_dl19_ndcg100 = _ndcg(dl19_mamba, dl19_qrels, 100)

    # --------------- A2: RRF k=60 ---------------
    print("Evaluating A2 (RRF k=60) ...")
    a2_ms_run   = rrf_fuse(ms_bm25,   ms_mamba,   ms_qids,   k=60)
    a2_dl19_run = rrf_fuse(dl19_bm25, dl19_mamba, dl19_qids, k=60)
    a2_ms_mrr10   = _mrr(a2_ms_run,   ms_qrels,   10)
    a2_ms_mrr100  = _mrr(a2_ms_run,   ms_qrels,   100)
    a2_dl19_ndcg10  = _ndcg(a2_dl19_run, dl19_qrels, 10)
    a2_dl19_ndcg100 = _ndcg(a2_dl19_run, dl19_qrels, 100)

    # Randomization tests (primary metrics: MRR@100 / NDCG@10)
    p_ms   = paired_rand_test(
        np.array([a2_ms_mrr100.get(q, 0.0)    for q in ms_qids]),
        np.array([a0_ms_mrr100.get(q, 0.0)    for q in ms_qids]),
    )
    p_dl19 = paired_rand_test(
        np.array([a2_dl19_ndcg10.get(q, 0.0)  for q in dl19_qids]),
        np.array([a0_dl19_ndcg10.get(q, 0.0)  for q in dl19_qids]),
    )

    # --------------- A3: k-sweep ---------------
    print("Computing A3 (k-sweep) ...")
    k_sweep_results = []
    for k in K_SWEEP:
        ms_k   = rrf_fuse(ms_bm25,   ms_mamba,   ms_qids,   k=k)
        dl19_k = rrf_fuse(dl19_bm25, dl19_mamba, dl19_qids, k=k)
        k_sweep_results.append({
            "k":             k,
            "ms_mrr10":      _mean(_mrr(ms_k,   ms_qrels,   10)),
            "ms_mrr100":     _mean(_mrr(ms_k,   ms_qrels,   100)),
            "dl19_ndcg10":   _mean(_ndcg(dl19_k, dl19_qrels, 10)),
            "dl19_ndcg100":  _mean(_ndcg(dl19_k, dl19_qrels, 100)),
        })

    # --------------- Print summary ---------------
    print(f"\n{'='*68}")
    print(f"{'Arm':<28} {'MS MRR@10':>10} {'MS MRR@100':>11} {'DL19 NDCG@10':>13} {'DL19 NDCG@100':>14}")
    print(f"  {'-'*68}")

    def _row(label, ms10, ms100, dl10, dl100):
        print(f"  {label:<26} {ms10:>10.4f} {ms100:>11.4f} {dl10:>13.4f} {dl100:>14.4f}")

    _row("BM25 Anserini (ref)",   BM25_REF["ms_mrr10"], BM25_REF["ms_mrr100"],
                                  BM25_REF["dl19_ndcg10"], BM25_REF["dl19_ndcg100"])
    _row("A0 BM25-only",          _mean(a0_ms_mrr10),   _mean(a0_ms_mrr100),
                                  _mean(a0_dl19_ndcg10), _mean(a0_dl19_ndcg100))
    _row("A1 Mamba last_8+id",    _mean(a1_ms_mrr10),   _mean(a1_ms_mrr100),
                                  _mean(a1_dl19_ndcg10), _mean(a1_dl19_ndcg100))
    _row("A2 RRF k=60",           _mean(a2_ms_mrr10),   _mean(a2_ms_mrr100),
                                  _mean(a2_dl19_ndcg10), _mean(a2_dl19_ndcg100))
    print(f"\n  p(A2>A0) — MS MRR@100={p_ms:.3f}  DL-19 NDCG@10={p_dl19:.3f}")

    print(f"\n  k-sweep:")
    print(f"  {'k':>4}  {'MS MRR@10':>10} {'MS MRR@100':>11} {'DL19 NDCG@10':>13} {'DL19 NDCG@100':>14}")
    for r in k_sweep_results:
        marker = "  <--" if r["k"] == 60 else ""
        print(f"  {r['k']:>4}  {r['ms_mrr10']:>10.4f} {r['ms_mrr100']:>11.4f} "
              f"{r['dl19_ndcg10']:>13.4f} {r['dl19_ndcg100']:>14.4f}{marker}")

    # --------------- Save ---------------
    out = {
        "bm25_ref":   BM25_REF,
        "bm25_params": {"index": PREBUILT_INDEX, "k1": BM25_K1, "b": BM25_B},
        "mamba_cfg":  LAST8_CFG,
        "arms": {
            "A0_bm25": {
                "ms_mrr10":      _mean(a0_ms_mrr10),
                "ms_mrr100":     _mean(a0_ms_mrr100),
                "dl19_ndcg10":   _mean(a0_dl19_ndcg10),
                "dl19_ndcg100":  _mean(a0_dl19_ndcg100),
            },
            "A1_mamba": {
                "ms_mrr10":      _mean(a1_ms_mrr10),
                "ms_mrr100":     _mean(a1_ms_mrr100),
                "dl19_ndcg10":   _mean(a1_dl19_ndcg10),
                "dl19_ndcg100":  _mean(a1_dl19_ndcg100),
            },
            "A2_rrf_k60": {
                "ms_mrr10":      _mean(a2_ms_mrr10),
                "ms_mrr100":     _mean(a2_ms_mrr100),
                "dl19_ndcg10":   _mean(a2_dl19_ndcg10),
                "dl19_ndcg100":  _mean(a2_dl19_ndcg100),
                "p_ms_mrr100_vs_A0":    p_ms,
                "p_dl19_ndcg10_vs_A0":  p_dl19,
            },
        },
        "k_sweep": k_sweep_results,
    }
    out_path = RESULTS_DIR / "hybrid_rrf_anserini.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()

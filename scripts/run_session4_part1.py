"""Session 4 Part 1 — null-query ablation.

Scores the MS MARCO dev-2k pool under:
  - real queries          (cache/msmarco-dev/)
  - null query "N/A"     (cache/msmarco-dev-nullquery-na/)
  - null query "."       (cache/msmarco-dev-nullquery-dot/)

For each of the two best session-3 configs:
  - delta_only + rank_perquery + 48-layer  (MRR@10=0.0113, session 3 best)
  - delta_C   + rank_perquery + 48-layer  (MRR@10=0.0097, session 3 second)

Computes:
  - Per-query Kendall tau between real and null document orderings
  - Null-query MRR@10 / NDCG@10 against real qrels
  - Calibrated (real_rrf_score - null_rrf_score) MRR@10

Decision rule:
  - median tau > 0.7 AND null MRR > 70% of real MRR  => DOCUMENT_SIDE_BIAS
  - median tau < 0.4 AND null MRR < 50% of real MRR  => QUERY_CONDITIONAL
  - otherwise => MIXED (intermediate)

Saves results/nullquery_ablation.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytrec_eval
from scipy.stats import kendalltau
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from mamba_reranker.runner import ScoringRunner
from mamba_reranker.evaluator import Evaluator

RESULTS_DIR = Path("results")
REAL_CACHE = Path("cache/msmarco-dev")
NULL_CACHES = {
    "na":  Path("cache/msmarco-dev-nullquery-na"),
    "dot": Path("cache/msmarco-dev-nullquery-dot"),
}
DATASET_ID = "msmarco-passage/dev/small"

CONFIGS = {
    "delta_only": {
        "matrices":  ["delta"],
        "reduce":    {"delta": "mean"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
    "delta_C": {
        "matrices":  ["delta", "C"],
        "reduce":    {"delta": "mean", "C": "l2norm"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
    "delta_B": {
        "matrices":  ["delta", "B"],
        "reduce":    {"delta": "mean", "B": "l2norm"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
    "B_only": {
        "matrices":  ["B"],
        "reduce":    {"B": "l2norm"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
    "B_C": {
        "matrices":  ["B", "C"],
        "reduce":    {"B": "l2norm", "C": "l2norm"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
    "C_only": {
        "matrices":  ["C"],
        "reduce":    {"C": "l2norm"},
        "normalize": "rank_perquery",
        "aggregate": "arithmetic_mean",
        "layers":    "all",
        "rrf_k":     60,
    },
}

BM25_MRR10_REFERENCE = 0.1074  # from floor check, required beside every reranker number


def _mrr10_per_query(run: dict, qrels: dict) -> dict[str, float]:
    binary = {
        qid: {did: int(rel >= 1) for did, rel in docs.items()}
        for qid, docs in qrels.items()
    }
    truncated = {
        qid: dict(sorted(docs.items(), key=lambda x: (-x[1], x[0]))[:10])
        for qid, docs in run.items()
        if qid in binary
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    raw = ev.evaluate(truncated)
    return {qid: v["recip_rank"] for qid, v in raw.items()}


def _ndcg10_per_query(run: dict, qrels: dict) -> dict[str, float]:
    filtered = {qid: docs for qid, docs in run.items() if qid in qrels}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    raw = ev.evaluate(filtered)
    return {qid: v["ndcg_cut_10"] for qid, v in raw.items()}


def _mean(d: dict) -> float:
    vals = list(d.values())
    return float(np.mean(vals)) if vals else 0.0


def score_all(cfg: dict, cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    runner = ScoringRunner(cfg, cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc=f"  scoring {cache_dir.name}", unit="q", leave=False):
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


def compute_tau_stats(
    real_run: dict, null_run: dict, qids: list[str]
) -> dict[str, float]:
    taus: list[float] = []
    for qid in qids:
        r = real_run.get(qid, {})
        n = null_run.get(qid, {})
        common = sorted(set(r) & set(n))
        if len(common) < 2:
            continue
        rv = np.array([r[d] for d in common])
        nv = np.array([n[d] for d in common])
        tau_val, _ = kendalltau(rv, nv)
        if not np.isnan(tau_val):
            taus.append(float(tau_val))
    arr = np.array(taus)
    return {
        "median": float(np.median(arr)),
        "mean":   float(np.mean(arr)),
        "p25":    float(np.percentile(arr, 25)),
        "p75":    float(np.percentile(arr, 75)),
        "n":      len(arr),
    }


def calibrate_run(
    real_run: dict, null_run: dict, qids: list[str]
) -> dict[str, dict[str, float]]:
    """Subtract null RRF score from real RRF score; docs missing from either are dropped."""
    calib: dict[str, dict[str, float]] = {}
    for qid in qids:
        r = real_run.get(qid, {})
        n = null_run.get(qid, {})
        common = set(r) & set(n)
        if not common:
            continue
        calib[qid] = {d: r[d] - n[d] for d in common}
    return calib


def branch_verdict(median_tau: float, null_mrr10: float, real_mrr10: float) -> str:
    if real_mrr10 == 0.0:
        return "UNDEFINED"
    null_frac = null_mrr10 / real_mrr10
    if median_tau > 0.7 and null_frac > 0.70:
        return "DOCUMENT_SIDE_BIAS"
    elif median_tau < 0.4 and null_frac < 0.50:
        return "QUERY_CONDITIONAL"
    else:
        return "MIXED"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load qrels
    ds = ir_datasets.load(DATASET_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)

    # Determine which queries have all three caches
    real_qids = {p.stem for p in REAL_CACHE.glob("*.npz")}
    na_qids   = {p.stem for p in NULL_CACHES["na"].glob("*.npz")}  if NULL_CACHES["na"].exists()  else set()
    dot_qids  = {p.stem for p in NULL_CACHES["dot"].glob("*.npz")} if NULL_CACHES["dot"].exists() else set()

    available = real_qids & na_qids & dot_qids & set(qrels)
    if not available:
        print("ERROR: no queries have all three caches. Run build_nullquery_cache.py first.")
        sys.exit(1)

    qids = sorted(available)
    print(f"Queries with all caches: {len(qids)}")
    print(f"  (real={len(real_qids)}, null-NA={len(na_qids)}, null-dot={len(dot_qids)})")
    print(f"\nBM25-on-pool reference: MRR@10={BM25_MRR10_REFERENCE:.4f}")

    results: dict = {}

    for config_name, cfg in CONFIGS.items():
        print(f"\n{'='*64}")
        print(f"Config: {config_name}")
        print(f"{'='*64}")

        print("Scoring real queries...")
        real_run = score_all(cfg, REAL_CACHE, qids)

        print("Scoring null-NA queries...")
        null_na_run = score_all(cfg, NULL_CACHES["na"], qids)

        print("Scoring null-dot queries...")
        null_dot_run = score_all(cfg, NULL_CACHES["dot"], qids)

        # Metrics
        real_mrr   = _mrr10_per_query(real_run,     qrels)
        na_mrr     = _mrr10_per_query(null_na_run,  qrels)
        dot_mrr    = _mrr10_per_query(null_dot_run, qrels)
        real_ndcg  = _ndcg10_per_query(real_run,     qrels)
        na_ndcg    = _ndcg10_per_query(null_na_run,  qrels)
        dot_ndcg   = _ndcg10_per_query(null_dot_run, qrels)

        # Calibrated scores
        calib_na  = calibrate_run(real_run, null_na_run,  qids)
        calib_dot = calibrate_run(real_run, null_dot_run, qids)
        calib_na_mrr  = _mrr10_per_query(calib_na,  qrels)
        calib_dot_mrr = _mrr10_per_query(calib_dot, qrels)

        # Kendall tau
        tau_na  = compute_tau_stats(real_run, null_na_run,  qids)
        tau_dot = compute_tau_stats(real_run, null_dot_run, qids)

        real_MRR10       = _mean(real_mrr)
        na_MRR10         = _mean(na_mrr)
        dot_MRR10        = _mean(dot_mrr)
        real_NDCG10      = _mean(real_ndcg)
        na_NDCG10        = _mean(na_ndcg)
        dot_NDCG10       = _mean(dot_ndcg)
        calib_na_MRR10   = _mean(calib_na_mrr)
        calib_dot_MRR10  = _mean(calib_dot_mrr)

        verdict = branch_verdict(tau_na["median"], na_MRR10, real_MRR10)

        print(f"\n  Metric          Real     Null-NA  Null-dot  Calib-NA  Calib-dot")
        print(f"  MRR@10        {real_MRR10:.4f}   {na_MRR10:.4f}   {dot_MRR10:.4f}    {calib_na_MRR10:.4f}    {calib_dot_MRR10:.4f}")
        print(f"  NDCG@10       {real_NDCG10:.4f}   {na_NDCG10:.4f}   {dot_NDCG10:.4f}")
        print(f"  BM25 ref      {BM25_MRR10_REFERENCE:.4f}")
        print(f"\n  tau(real,NA):  median={tau_na['median']:.3f}  mean={tau_na['mean']:.3f}"
              f"  [p25={tau_na['p25']:.3f}, p75={tau_na['p75']:.3f}]  n={tau_na['n']}")
        print(f"  tau(real,dot): median={tau_dot['median']:.3f}  mean={tau_dot['mean']:.3f}"
              f"  [p25={tau_dot['p25']:.3f}, p75={tau_dot['p75']:.3f}]  n={tau_dot['n']}")
        print(f"\n  >> VERDICT: {verdict}")
        if verdict == "DOCUMENT_SIDE_BIAS":
            print("     Null rankings ≈ real rankings. Signal is mostly document-side bias.")
            print("     Thesis framing: characterization of document-side bias in Mamba selectivity.")
            print("     Part 3 aggregator work is DROPPED.")
        elif verdict == "QUERY_CONDITIONAL":
            print("     Null rankings differ substantially. Genuine query-conditional signal present.")
            print("     Thesis framing: weak but real query-conditional signal.")
            print("     Part 3 aggregator work PROCEEDS.")
        else:
            print("     Intermediate result. Both tau and null MRR are ambiguous.")
            print("     Report effect direction and distributions; do not assert either framing.")

        results[config_name] = {
            "n_queries":          len(qids),
            "bm25_MRR@10_ref":   BM25_MRR10_REFERENCE,
            "real_MRR@10":       real_MRR10,
            "real_NDCG@10":      real_NDCG10,
            "null_na_MRR@10":    na_MRR10,
            "null_na_NDCG@10":   na_NDCG10,
            "null_dot_MRR@10":   dot_MRR10,
            "null_dot_NDCG@10":  dot_NDCG10,
            "calib_na_MRR@10":   calib_na_MRR10,
            "calib_dot_MRR@10":  calib_dot_MRR10,
            "null_na_frac_of_real":  na_MRR10 / real_MRR10 if real_MRR10 > 0 else None,
            "null_dot_frac_of_real": dot_MRR10 / real_MRR10 if real_MRR10 > 0 else None,
            "tau_na":  tau_na,
            "tau_dot": tau_dot,
            "verdict": verdict,
        }

    out_path = RESULTS_DIR / "nullquery_ablation.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nSaved → {out_path}")

    # Cross-config summary
    verdicts = {name: r["verdict"] for name, r in results.items()}
    print("\n" + "="*64)
    print("CROSS-CONFIG VERDICT SUMMARY")
    print("="*64)
    for name, v in verdicts.items():
        na_frac  = results[name].get("null_na_frac_of_real", 0)
        tau_med  = results[name]["tau_na"]["median"]
        print(f"  {name:<12}  verdict={v:<24}  tau_na_median={tau_med:.3f}  null_frac={na_frac:.2f}")

    all_verdicts = set(verdicts.values())
    if all_verdicts == {"DOCUMENT_SIDE_BIAS"}:
        print("\n  BOTH configs: DOCUMENT_SIDE_BIAS — skip Part 3, reframe thesis.")
    elif all_verdicts == {"QUERY_CONDITIONAL"}:
        print("\n  BOTH configs: QUERY_CONDITIONAL — proceed to Part 3.")
    else:
        print("\n  MIXED verdicts — report per config; do not assert a single thesis framing yet.")


if __name__ == "__main__":
    main()

"""Session 4b — Hybrid BM25 ⊕ Mamba RRF fusion (GPU-free, cache-only).

INHERITED CAVEAT: Null-query ablation still pending (GPU-bound). The Mamba
arm's validity as a query-conditional signal is unresolved. Any hybrid gain
is suspect; any hybrid loss is expected. This is a diagnostic baseline and
floor-establishing experiment, NOT a method expected to beat BM25.

BM25 rank source: rank_bm25 computed on-the-fly over each query's cached pool
doc texts (same approach as floor-check v2 that yielded MRR@10=0.1074).
The ir_datasets scoreddocs are stored in doc_id order, not BM25 rank order,
so cache position cannot be used as a BM25 rank proxy.

Mamba arm: last_8 + identity + arithmetic_mean, delta_only
(Session 4a Finding 2: MS MRR@10=0.0111, DL-19 NDCG@10=0.0816).

Arms:
  A0 — BM25-only (reference, must reproduce floor-check BM25-on-pool)
  A1 — Mamba last_8+identity (must reproduce Session 4a result)
  A2 — RRF(BM25, Mamba) k=60
  A3 — k-sweep: k in {10, 20, 40, 60, 80, 100}
  A4 — weighted RRF w_Mamba in {0.25, 0.5} (only if A2 >= A0 on >= 1 dataset)

Saves: results/hybrid_rrf.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytrec_eval
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from mamba_reranker.cache import load_cache_arrays
from mamba_reranker.runner import ScoringRunner

RESULTS_DIR   = Path("results")
MSMARCO_CACHE = Path("cache/msmarco-dev")
DL19_CACHE    = Path("cache/trec-dl-19")
MSMARCO_ID    = "msmarco-passage/dev/small"
DL19_ID       = "msmarco-passage/trec-dl-2019/judged"

BM25_FLOOR_REF = {"msmarco": 0.1074, "dl19": 0.2646}

# Session 4a best-generalising config (Finding 2)
LAST8_CFG = {
    "matrices":  ["delta"],
    "reduce":    {"delta": "mean"},
    "normalize": "identity",
    "aggregate": "arithmetic_mean",
    "layers":    list(range(40, 48)),
    "rrf_k":     60,
}
LAST8_MS_REF   = 0.0111   # Session 4a assertion target
LAST8_DL19_REF = 0.0816

K_SWEEP = [10, 20, 40, 60, 80, 100]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    ds = ir_datasets.load(dataset_id)
    qrels: dict[str, dict[str, int]] = {}
    for q in ds.qrels_iter():
        qrels.setdefault(q.query_id, {})[q.doc_id] = int(q.relevance)
    return qrels


def _cached_qids(cache_dir: Path, qrels: dict) -> list[str]:
    return sorted(p.stem for p in cache_dir.glob("*.npz") if p.stem in qrels)


def _mrr10_per_query(run: dict, qrels: dict) -> dict[str, float]:
    binary = {qid: {d: int(r >= 1) for d, r in docs.items()}
              for qid, docs in qrels.items()}
    truncated = {
        qid: dict(sorted(docs.items(), key=lambda x: (-x[1], x[0]))[:10])
        for qid, docs in run.items() if qid in binary
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: v["recip_rank"] for qid, v in ev.evaluate(truncated).items()}


def _ndcg10_per_query(run: dict, qrels: dict) -> dict[str, float]:
    filtered = {qid: docs for qid, docs in run.items() if qid in qrels}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {qid: v["ndcg_cut_10"] for qid, v in ev.evaluate(filtered).items()}


def _mean(d: dict) -> float:
    v = list(d.values())
    return float(np.mean(v)) if v else 0.0


def paired_rand_test(a: np.ndarray, b: np.ndarray,
                     n_perms: int = 10_000, seed: int = 42) -> float:
    """One-sided p: P(mean(A-B) >= observed | H0)."""
    rng = np.random.default_rng(seed)
    diff = a - b
    obs = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perms, len(diff)))
    return float(((signs * diff).mean(axis=1) >= obs).mean())


# ---------------------------------------------------------------------------
# BM25 and Mamba runs
# ---------------------------------------------------------------------------


def build_bm25_run(
    cache_dir: Path, qids: list[str], dataset_id: str
) -> dict[str, dict[str, float]]:
    """Compute BM25 scores from doc text using rank_bm25 on each query's pool.

    The ir_datasets scoreddocs for msmarco-passage are stored sorted by doc_id
    globally (not by BM25 rank), so cache position cannot be used as BM25 rank.
    This mirrors the floor-check v2 approach that gave MRR@10=0.1074 / NDCG@10=0.2646.
    """
    from rank_bm25 import BM25Okapi

    ds = ir_datasets.load(dataset_id)
    queries_text = {q.query_id: q.text for q in ds.queries_iter()}
    docstore = ds.docs_store()

    run: dict[str, dict[str, float]] = {}
    for i, qid in enumerate(tqdm(qids, desc="  BM25 scoring", unit="q", leave=False)):
        arrays = load_cache_arrays(cache_dir, qid)
        pool_doc_ids = arrays["doc_ids"]

        doc_texts, valid_ids = [], []
        for doc_id in pool_doc_ids:
            try:
                doc_texts.append(docstore.get(doc_id).text.lower().split())
                valid_ids.append(doc_id)
            except KeyError:
                continue
        if not doc_texts:
            continue

        bm25 = BM25Okapi(doc_texts)
        qtoks = queries_text.get(qid, "").lower().split()
        scores = bm25.get_scores(qtoks)
        run[qid] = {doc_id: float(s) for doc_id, s in zip(valid_ids, scores)}
    return run


def build_mamba_run(cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    """Score documents with last_8 + identity + arithmetic_mean, delta_only."""
    runner = ScoringRunner(LAST8_CFG, cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in tqdm(qids, desc="  Mamba scoring", unit="q", leave=False):
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


def rrf_fuse_runs(
    bm25_run: dict[str, dict[str, float]],
    mamba_run: dict[str, dict[str, float]],
    qids: list[str],
    k: int,
    w_bm25: float = 1.0,
    w_mamba: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Fuse BM25 and Mamba via weighted RRF per query.

    BM25 rank from bm25_run score ordering (descending).
    Mamba rank from mamba_run score ordering (descending).
    All ranking per-query over that query's pool — no cross-query stats.
    """
    fused: dict[str, dict[str, float]] = {}
    for qid in qids:
        bm25_scores = bm25_run.get(qid, {})
        mamba_scores = mamba_run.get(qid, {})
        all_docs = set(bm25_scores) | set(mamba_scores)

        bm25_rank = {
            doc_id: rank
            for rank, (doc_id, _) in enumerate(
                sorted(bm25_scores.items(), key=lambda x: -x[1]), start=1
            )
        }
        mamba_rank = {
            doc_id: rank
            for rank, (doc_id, _) in enumerate(
                sorted(mamba_scores.items(), key=lambda x: -x[1]), start=1
            )
        }

        rrf: dict[str, float] = {}
        for doc_id in all_docs:
            score = 0.0
            if doc_id in bm25_rank:
                score += w_bm25 / (k + bm25_rank[doc_id])
            if doc_id in mamba_rank:
                score += w_mamba / (k + mamba_rank[doc_id])
            rrf[doc_id] = score
        fused[qid] = rrf
    return fused


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def assert_pool_alignment(bm25_run: dict, mamba_run: dict, label: str) -> None:
    mismatches = 0
    for qid in mamba_run:
        if qid not in bm25_run:
            mismatches += 1
            continue
        extra = set(mamba_run[qid]) - set(bm25_run[qid])
        if extra:
            print(f"  WARNING [{label}] qid={qid}: {len(extra)} Mamba docs missing from BM25 run")
            mismatches += 1
    if mismatches:
        raise AssertionError(
            f"[{label}] Pool alignment failed: {mismatches} queries with doc_id mismatches. "
            "The Mamba cache and BM25 run must be built from the same pool."
        )


def check_sanity(metric: float, reference: float, label: str,
                 tol: float = 0.02) -> None:
    diff = abs(metric - reference)
    if diff > tol:
        print(f"  WARNING {label}: got {metric:.4f}, reference {reference:.4f} "
              f"(|diff|={diff:.4f} > tol={tol}). "
              f"May reflect different BM25 implementations.")
    else:
        print(f"  OK {label}: {metric:.4f} (ref {reference:.4f}, |diff|={diff:.4f})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("SESSION 4b — Hybrid BM25 ⊕ Mamba RRF fusion (GPU-free)")
    print("=" * 68)
    print("CAVEAT: Mamba signal validity unresolved (null-query pending).")
    print(f"BM25 floor refs: MS MARCO MRR@10={BM25_FLOOR_REF['msmarco']:.4f}  "
          f"DL-19 NDCG@10={BM25_FLOOR_REF['dl19']:.4f}")

    # --- Load qrels and qids ---
    print("\nLoading qrels...")
    ms_qrels   = _load_qrels(MSMARCO_ID)
    dl19_qrels = _load_qrels(DL19_ID)
    ms_qids    = _cached_qids(MSMARCO_CACHE, ms_qrels)
    dl19_qids  = _cached_qids(DL19_CACHE, dl19_qrels)
    print(f"  MS MARCO: {len(ms_qids)} queries | DL-19: {len(dl19_qids)} queries")

    # --- Build BM25 runs using rank_bm25 on doc texts (mirrors floor-check v2) ---
    print("\nBuilding BM25 runs via rank_bm25 on pool doc texts...")
    ms_bm25   = build_bm25_run(MSMARCO_CACHE, ms_qids,   MSMARCO_ID)
    dl19_bm25 = build_bm25_run(DL19_CACHE,    dl19_qids, DL19_ID)

    # --- Build Mamba runs ---
    print("\nBuilding Mamba (last_8 + identity) runs...")
    ms_mamba   = build_mamba_run(MSMARCO_CACHE, ms_qids)
    dl19_mamba = build_mamba_run(DL19_CACHE,    dl19_qids)

    # --- Alignment assertions ---
    print("\nChecking pool alignment...")
    assert_pool_alignment(ms_bm25,   ms_mamba,   "MS MARCO")
    assert_pool_alignment(dl19_bm25, dl19_mamba, "DL-19")
    print("  Pool alignment OK.")

    # --- A0: BM25-only ---
    a0_ms_pq   = _mrr10_per_query(ms_bm25,   ms_qrels)
    a0_dl19_pq = _ndcg10_per_query(dl19_bm25, dl19_qrels)
    a0_ms   = _mean(a0_ms_pq)
    a0_dl19 = _mean(a0_dl19_pq)

    # --- A1: Mamba last_8+id ---
    a1_ms_pq   = _mrr10_per_query(ms_mamba,   ms_qrels)
    a1_dl19_pq = _ndcg10_per_query(dl19_mamba, dl19_qrels)
    a1_ms   = _mean(a1_ms_pq)
    a1_dl19 = _mean(a1_dl19_pq)

    # Sanity checks
    print("\nSanity checks:")
    check_sanity(a0_ms,   BM25_FLOOR_REF["msmarco"], "A0 MS  MRR@10")
    check_sanity(a0_dl19, BM25_FLOOR_REF["dl19"],    "A0 DL19 NDCG@10")
    check_sanity(a1_ms,   LAST8_MS_REF,              "A1 MS  MRR@10")
    check_sanity(a1_dl19, LAST8_DL19_REF,            "A1 DL19 NDCG@10")

    # --- A2: RRF k=60 ---
    print("\nComputing A2: RRF(BM25, Mamba) k=60...")
    a2_ms_run   = rrf_fuse_runs(ms_bm25,   ms_mamba,   ms_qids,   k=60)
    a2_dl19_run = rrf_fuse_runs(dl19_bm25, dl19_mamba, dl19_qids, k=60)
    a2_ms_pq    = _mrr10_per_query(a2_ms_run,   ms_qrels)
    a2_dl19_pq  = _ndcg10_per_query(a2_dl19_run, dl19_qrels)
    a2_ms   = _mean(a2_ms_pq)
    a2_dl19 = _mean(a2_dl19_pq)

    # Randomization tests A2 vs A0
    ms_arr    = np.array([a2_ms_pq.get(q, 0.0)   for q in ms_qids])
    ms_a0_arr = np.array([a0_ms_pq.get(q, 0.0)   for q in ms_qids])
    dl19_arr    = np.array([a2_dl19_pq.get(q, 0.0)  for q in dl19_qids])
    dl19_a0_arr = np.array([a0_dl19_pq.get(q, 0.0)  for q in dl19_qids])
    p_ms   = paired_rand_test(ms_arr,   ms_a0_arr)
    p_dl19 = paired_rand_test(dl19_arr, dl19_a0_arr)

    ms_gain   = a2_ms   - a0_ms
    dl19_gain = a2_dl19 - a0_dl19
    gen_gap   = ms_gain - dl19_gain

    # --- A3: k-sweep ---
    print("\nComputing A3: k-sweep...")
    k_sweep_results = []
    for k in K_SWEEP:
        ms_run_k   = rrf_fuse_runs(ms_bm25,   ms_mamba,   ms_qids,   k=k)
        dl19_run_k = rrf_fuse_runs(dl19_bm25, dl19_mamba, dl19_qids, k=k)
        k_ms   = _mean(_mrr10_per_query(ms_run_k,   ms_qrels))
        k_dl19 = _mean(_ndcg10_per_query(dl19_run_k, dl19_qrels))
        k_sweep_results.append({"k": k, "ms_mrr10": k_ms, "dl19_ndcg10": k_dl19})

    # --- Print summary table ---
    print(f"\n{'Arm':<30} {'MS MRR@10':>10} {'DL-19 NDCG@10':>14} {'p(A2>A0)':>10}")
    print(f"  BM25 floor ref (pool){'':>9} {BM25_FLOOR_REF['msmarco']:>10.4f} {BM25_FLOOR_REF['dl19']:>14.4f}")
    print(f"  A0 BM25-only         {'':>9} {a0_ms:>10.4f} {a0_dl19:>14.4f}")
    print(f"  A1 Mamba last_8+id   {'':>9} {a1_ms:>10.4f} {a1_dl19:>14.4f}")
    print(f"  A2 RRF k=60          {'':>9} {a2_ms:>10.4f} {a2_dl19:>14.4f} {p_ms:>8.3f}/{p_dl19:.3f}")
    print(f"  Gain A2-A0           {'':>9} {ms_gain:>+10.4f} {dl19_gain:>+14.4f}  gen_gap={gen_gap:+.4f}")
    print(f"\n  k-sweep (MS MRR@10 | DL-19 NDCG@10):")
    for r in k_sweep_results:
        marker = " <-- A2" if r["k"] == 60 else ""
        print(f"    k={r['k']:3d}:  {r['ms_mrr10']:.4f} | {r['dl19_ndcg10']:.4f}{marker}")

    # --- A4: Weighted RRF (conditional) ---
    weighted_rrf = None
    a2_nondegrading = (a2_ms >= a0_ms) or (a2_dl19 >= a0_dl19)
    if a2_nondegrading:
        print("\nA2 non-degrading on ≥1 dataset — running weighted RRF (A4)...")
        weighted_rrf = []
        for w_m in [0.25, 0.5]:
            ms_w_run   = rrf_fuse_runs(ms_bm25,   ms_mamba,   ms_qids,   k=60, w_mamba=w_m)
            dl19_w_run = rrf_fuse_runs(dl19_bm25, dl19_mamba, dl19_qids, k=60, w_mamba=w_m)
            wms   = _mean(_mrr10_per_query(ms_w_run,   ms_qrels))
            wdl19 = _mean(_ndcg10_per_query(dl19_w_run, dl19_qrels))
            print(f"    w_Mamba={w_m:.2f}: MS {wms:.4f} | DL-19 {wdl19:.4f}")
            weighted_rrf.append({"w_bm25": 1.0, "w_mamba": w_m,
                                  "k": 60, "ms_mrr10": wms, "dl19_ndcg10": wdl19})
    else:
        print("\nA2 degrades on both datasets — weighted RRF skipped (§3.1 gate not met).")

    # --- Verdict ---
    print("\n" + "="*68)
    print("VERDICT")
    print("="*68)
    if a2_ms > a0_ms and a2_dl19 > a0_dl19:
        print("  A2 > A0 on BOTH datasets (marginal lift). Consistent with weak real signal.")
    elif a2_ms > a0_ms or a2_dl19 > a0_dl19:
        print("  A2 > A0 on ONE dataset only. Possible noise or dataset-specific effect.")
    else:
        print("  A2 ≤ A0 on BOTH datasets (BM25-dominant; Mamba neutral-to-harmful).")
        print("  Consistent with document-side bias hypothesis, but not conclusive.")
        print("  Null-query ablation (pending GPU) is the definitive test.")

    # --- Save JSON ---
    out = {
        "inherited_caveat": (
            "Null-query ablation pending. Mamba arm signal validity unresolved. "
            "Hybrid framing: diagnostic baseline, NOT expected to beat BM25."
        ),
        "bm25_floor_ref":  BM25_FLOOR_REF,
        "arms": {
            "A0_bm25": {
                "ms_mrr10":    a0_ms,
                "dl19_ndcg10": a0_dl19,
                "note": "BM25 via rank_bm25 on pool doc texts (mirrors floor-check v2)",
            },
            "A1_mamba_last8_id": {
                "ms_mrr10":    a1_ms,
                "dl19_ndcg10": a1_dl19,
                "session4a_ref": {"ms": LAST8_MS_REF, "dl19": LAST8_DL19_REF},
            },
            "A2_rrf_k60": {
                "ms_mrr10":         a2_ms,
                "dl19_ndcg10":      a2_dl19,
                "ms_gain_vs_A0":    ms_gain,
                "dl19_gain_vs_A0":  dl19_gain,
                "generalization_gap": gen_gap,
                "p_raw_ms_vs_A0":   p_ms,
                "p_raw_dl19_vs_A0": p_dl19,
            },
        },
        "k_sweep": k_sweep_results,
        "weighted_rrf": weighted_rrf,
    }
    out_path = RESULTS_DIR / "hybrid_rrf.json"
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved → {out_path}")
    print("\nQUEUE NOTE: Null-query ablation pending GPU. Must run before Chapter 6.")


if __name__ == "__main__":
    main()

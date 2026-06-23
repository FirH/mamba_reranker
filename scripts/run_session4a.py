"""Session 4a — Aggregator variants and structured layer selection (cache-only, GPU-free).

MANDATORY FRAMING (per session_4a_aggregation_selector.md):
  Signal-validity ablation pending (GPU-bound). These results characterize relative
  aggregation behaviour over cached selectivity parameters and do NOT yet establish
  query-conditional relevance signal. Interpretation is contingent on the null-query
  ablation.

BM25-on-pool references (floor check):
  MS MARCO dev-2k: MRR@10=0.1074, NDCG@10=0.1337
  TREC DL-19:      MRR@10=0.5532, NDCG@10=0.2646

Outlier layers (session-3 skew diagnostic, |median_skew| > 1.0):
  delta: {27,28,30,31,32,33,34}
  B:     {0,30,32}
  C:     {14,24,31,34}

Part 1: Aggregator variants (identity normalizer; compare to identity-pruned and rank baselines)
Part 2: Structured layer selection (select on MS MARCO dev-2k, confirm on DL-19)
Part 3: 2x2 interaction (best_agg x best_layer_subset) — only if Parts 1+2 yield candidates

Saves:
  results/aggregator_variants.json
  results/layer_selection.json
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

from mamba_reranker.runner import ScoringRunner

RESULTS_DIR = Path("results")
MSMARCO_CACHE = Path("cache/msmarco-dev")
DL19_CACHE    = Path("cache/trec-dl-19")

MSMARCO_DATASET = "msmarco-passage/dev/small"
DL19_DATASET    = "msmarco-passage/trec-dl-2019/judged"

BM25_REF = {
    "msmarco": {"MRR@10": 0.1074, "NDCG@10": 0.1337},
    "dl19":    {"MRR@10": 0.5532, "NDCG@10": 0.2646},
}

# Outlier layers from session-3 skew diagnostic
OUTLIERS = {
    "delta": {27, 28, 30, 31, 32, 33, 34},
    "B":     {0, 30, 32},
    "C":     {14, 24, 31, 34},
}

# Outlier unions per matrix combo (for identity-pruned reference)
OUTLIER_UNION = {
    "delta_only": OUTLIERS["delta"],
    "delta_C":    OUTLIERS["delta"] | OUTLIERS["C"],
    "full":       OUTLIERS["delta"] | OUTLIERS["B"] | OUTLIERS["C"],
}

ALL_LAYERS = list(range(48))

# ---------------------------------------------------------------------------
# Matrix combos
# ---------------------------------------------------------------------------

COMBOS = {
    "delta_only": {
        "matrices": ["delta"],
        "reduce":   {"delta": "mean"},
    },
    "delta_C": {
        "matrices": ["delta", "C"],
        "reduce":   {"delta": "mean", "C": "l2norm"},
    },
    "full": {
        "matrices": ["delta", "B", "C"],
        "reduce":   {"delta": "mean", "B": "l2norm", "C": "l2norm"},
    },
}

# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------


def _load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    ds = ir_datasets.load(dataset_id)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    return qrels


def _cached_qids(cache_dir: Path, qrels: dict) -> list[str]:
    return sorted(p.stem for p in cache_dir.glob("*.npz") if p.stem in qrels)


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


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_run(cfg: dict, cache_dir: Path, qids: list[str]) -> dict[str, dict[str, float]]:
    runner = ScoringRunner(cfg, cache_dir)
    run: dict[str, dict[str, float]] = {}
    for qid in qids:
        try:
            run[qid] = runner.score_query(qid)
        except KeyError:
            pass
    return run


# ---------------------------------------------------------------------------
# Randomization test + Holm correction
# ---------------------------------------------------------------------------


def paired_rand_test(
    a_scores: np.ndarray,
    b_scores: np.ndarray,
    n_perms: int = 10_000,
    seed: int = 42,
) -> float:
    """One-sided p-value: P(mean(A-B) >= observed | H0 of no difference)."""
    rng = np.random.default_rng(seed)
    diff = a_scores - b_scores
    observed = diff.mean()
    signs = rng.choice([-1.0, 1.0], size=(n_perms, len(diff)))
    perm_means = (signs * diff).mean(axis=1)
    return float((perm_means >= observed).mean())


def holm_correct(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = np.argsort(p_values)
    corrected = [0.0] * n
    for rank, idx in enumerate(order):
        corrected[idx] = min(1.0, p_values[idx] * (n - rank))
    # enforce monotonicity
    max_so_far = 0.0
    for idx in order:
        max_so_far = max(max_so_far, corrected[idx])
        corrected[idx] = max_so_far
    return corrected


# ---------------------------------------------------------------------------
# Part 1: Aggregator variants
# ---------------------------------------------------------------------------


def build_agg_configs(combo_name: str, combo_base: dict) -> dict[str, dict]:
    """Return all Part-1 configs for one combo."""
    pruned_layers = [i for i in ALL_LAYERS if i not in OUTLIER_UNION[combo_name]]

    def _cfg(normalizer, aggregator, layers="all"):
        return {
            **combo_base,
            "normalize": normalizer,
            "aggregate": aggregator,
            "layers":    layers,
            "rrf_k":     60,
        }

    return {
        # Reference points
        "id_arith":            _cfg("identity",     "arithmetic_mean"),
        "id_pruned":           _cfg("identity",     "arithmetic_mean", pruned_layers),
        "rank_arith":          _cfg("rank_perquery","arithmetic_mean"),
        # New aggregators (identity normalizer, all 48 layers)
        "id_trimmed_005":      _cfg("identity",     "trimmed_mean_0.05"),
        "id_trimmed_010":      _cfg("identity",     "trimmed_mean_0.10"),
        "id_trimmed_020":      _cfg("identity",     "trimmed_mean_0.20"),
        "id_geomean":          _cfg("identity",     "geometric_mean"),
        "id_depthlin":         _cfg("identity",     "depth_weighted_linear"),
        "id_depthsoftmax8":    _cfg("identity",     "depth_weighted_softmax_8.0"),
        "id_winsor_005":       _cfg("identity",     "winsorized_0.05"),
        "id_winsor_010":       _cfg("identity",     "winsorized_0.10"),
    }


NEW_AGGS = [
    "id_trimmed_005", "id_trimmed_010", "id_trimmed_020",
    "id_geomean", "id_depthlin", "id_depthsoftmax8",
    "id_winsor_005", "id_winsor_010",
]


def run_part1(ms_qids, ms_qrels, dl19_qids, dl19_qrels) -> dict:
    print("\n" + "="*70)
    print("PART 1 — Aggregator variants")
    print("="*70)
    print("Framing: characterization of aggregation behaviour only.")
    print(f"BM25 ref  MS MARCO MRR@10={BM25_REF['msmarco']['MRR@10']:.4f} | "
          f"DL-19 NDCG@10={BM25_REF['dl19']['NDCG@10']:.4f}")

    results = {}

    for combo_name, combo_base in COMBOS.items():
        print(f"\n--- Combo: {combo_name} ---")
        configs = build_agg_configs(combo_name, combo_base)

        # Score on MS MARCO dev-2k
        pq_scores: dict[str, dict[str, float]] = {}
        for cfg_name, cfg in tqdm(configs.items(), desc=f"  scoring {combo_name}", leave=False):
            run = score_run(cfg, MSMARCO_CACHE, ms_qids)
            pq_scores[cfg_name] = _mrr10_per_query(run, ms_qrels)

        # Aggregate metrics
        agg_mrr = {k: _mean(v) for k, v in pq_scores.items()}

        # Per-query arrays for randomization tests (reference = id_pruned)
        ref_arr = np.array([pq_scores["id_pruned"].get(q, 0.0) for q in ms_qids])

        raw_pvals = []
        for cfg_name in NEW_AGGS:
            arr = np.array([pq_scores[cfg_name].get(q, 0.0) for q in ms_qids])
            p = paired_rand_test(arr, ref_arr)
            raw_pvals.append(p)

        p_holm = holm_correct(raw_pvals)

        # DL-19 confirmation (NDCG@10 only — graded relevance)
        dl19_ndcg: dict[str, float] = {}
        ref_cfgs = ["id_arith", "id_pruned", "rank_arith"]
        for cfg_name in ref_cfgs + NEW_AGGS:
            run = score_run(configs[cfg_name], DL19_CACHE, dl19_qids)
            dl19_ndcg[cfg_name] = _mean(_ndcg10_per_query(run, dl19_qrels))

        # Print table
        print(f"\n  {'Config':<22} {'MS MRR@10':>10} {'DL19 NDCG@10':>13} {'p_raw':>8} {'p_Holm':>8}")
        for cfg_name in ref_cfgs:
            mrr = agg_mrr[cfg_name]
            ndcg = dl19_ndcg[cfg_name]
            print(f"  {cfg_name:<22} {mrr:>10.4f} {ndcg:>13.4f}   {'—':>8} {'—':>8}")
        for i, cfg_name in enumerate(NEW_AGGS):
            mrr  = agg_mrr[cfg_name]
            ndcg = dl19_ndcg[cfg_name]
            marker = " *" if p_holm[i] < 0.05 else ""
            print(f"  {cfg_name:<22} {mrr:>10.4f} {ndcg:>13.4f}  {raw_pvals[i]:>8.3f} {p_holm[i]:>8.3f}{marker}")

        results[combo_name] = {
            "ms_mrr10":  agg_mrr,
            "dl19_ndcg10": dl19_ndcg,
            "rand_tests_vs_id_pruned": {
                cfg: {"p_raw": float(raw_pvals[i]), "p_holm": float(p_holm[i])}
                for i, cfg in enumerate(NEW_AGGS)
            },
        }

    return results


# ---------------------------------------------------------------------------
# Part 2: Structured layer selection
# ---------------------------------------------------------------------------


def build_layer_subsets() -> dict[str, list[int]]:
    delta_outliers = sorted(OUTLIERS["delta"])
    full_outliers  = sorted(OUTLIERS["delta"] | OUTLIERS["B"] | OUTLIERS["C"])
    delta_c_outliers = sorted(OUTLIERS["delta"] | OUTLIERS["C"])

    return {
        "all_48":              ALL_LAYERS,
        "lower_third":         list(range(0, 16)),
        "middle_third":        list(range(16, 32)),
        "upper_third":         list(range(32, 48)),
        "lower_half":          list(range(0, 24)),
        "upper_half":          list(range(24, 48)),
        "outlier_excised_delta": [i for i in ALL_LAYERS if i not in OUTLIERS["delta"]],
        "outlier_excised_dc":    [i for i in ALL_LAYERS if i not in (OUTLIERS["delta"] | OUTLIERS["C"])],
        "outlier_excised_full":  [i for i in ALL_LAYERS if i not in (OUTLIERS["delta"] | OUTLIERS["B"] | OUTLIERS["C"])],
        "stride_2":            list(range(0, 48, 2)),
        "stride_4":            list(range(0, 48, 4)),
        "last_8":              list(range(40, 48)),
        "last_16":             list(range(32, 48)),
        "last_24":             list(range(24, 48)),
    }


def run_part2(ms_qids, ms_qrels, dl19_qids, dl19_qrels) -> dict:
    print("\n" + "="*70)
    print("PART 2 — Structured layer selection")
    print("="*70)
    print("Overfitting guard: select on MS MARCO dev-2k, confirm on DL-19.")
    print("Baseline: delta_only + identity + arithmetic_mean.")

    subsets = build_layer_subsets()

    # Use delta_only for layer-selection characterization (cleanest signal)
    base_combo = COMBOS["delta_only"]

    results: dict[str, dict] = {}

    print(f"\n  {'Subset':<28} {'#layers':>7} {'MS MRR@10':>10} {'DL19 NDCG@10':>13} {'gap':>8}")

    # Reference: all-48 under identity and rank (already computed but re-run for consistency)
    ref_id_all = _mean(_mrr10_per_query(
        score_run({**base_combo, "normalize": "identity", "aggregate": "arithmetic_mean",
                   "layers": "all", "rrf_k": 60}, MSMARCO_CACHE, ms_qids), ms_qrels))
    ref_rank_all = _mean(_mrr10_per_query(
        score_run({**base_combo, "normalize": "rank_perquery", "aggregate": "arithmetic_mean",
                   "layers": "all", "rrf_k": 60}, MSMARCO_CACHE, ms_qids), ms_qrels))
    ref_id_dl19 = _mean(_ndcg10_per_query(
        score_run({**base_combo, "normalize": "identity", "aggregate": "arithmetic_mean",
                   "layers": "all", "rrf_k": 60}, DL19_CACHE, dl19_qids), dl19_qrels))
    ref_rank_dl19 = _mean(_ndcg10_per_query(
        score_run({**base_combo, "normalize": "rank_perquery", "aggregate": "arithmetic_mean",
                   "layers": "all", "rrf_k": 60}, DL19_CACHE, dl19_qids), dl19_qrels))

    print(f"\n  References:")
    print(f"  {'id+arith+all48':<28} {'48':>7} {ref_id_all:>10.4f} {ref_id_dl19:>13.4f}  {'—':>8}  (BM25: {BM25_REF['msmarco']['MRR@10']:.4f} / {BM25_REF['dl19']['NDCG@10']:.4f})")
    print(f"  {'rank+arith+all48':<28} {'48':>7} {ref_rank_all:>10.4f} {ref_rank_dl19:>13.4f}  {'—':>8}")
    print()

    for subset_name, layers in subsets.items():
        if subset_name == "all_48":
            continue  # already printed as reference
        cfg = {
            **base_combo,
            "normalize": "identity",
            "aggregate": "arithmetic_mean",
            "layers":    layers,
            "rrf_k":     60,
        }
        ms_run  = score_run(cfg, MSMARCO_CACHE, ms_qids)
        dl19_run = score_run(cfg, DL19_CACHE, dl19_qids)
        ms_mrr10   = _mean(_mrr10_per_query(ms_run, ms_qrels))
        dl19_ndcg10 = _mean(_ndcg10_per_query(dl19_run, dl19_qrels))
        # generalization gap: (selection_ms - ref_id_ms) vs (confirm_dl19 - ref_id_dl19)
        ms_gain   = ms_mrr10 - ref_id_all
        dl19_gain = dl19_ndcg10 - ref_id_dl19
        gap = ms_gain - dl19_gain  # positive = better on selection than confirmation

        print(f"  {subset_name:<28} {len(layers):>7} {ms_mrr10:>10.4f} {dl19_ndcg10:>13.4f} {gap:>+8.4f}")

        results[subset_name] = {
            "n_layers":          len(layers),
            "layers":            layers,
            "ms_mrr10":          ms_mrr10,
            "dl19_ndcg10":       dl19_ndcg10,
            "ms_gain_vs_id_all": ms_gain,
            "dl19_gain_vs_id_all": dl19_gain,
            "generalization_gap": gap,
        }

    results["_references"] = {
        "id_arith_all48":  {"ms_mrr10": ref_id_all,   "dl19_ndcg10": ref_id_dl19},
        "rank_arith_all48": {"ms_mrr10": ref_rank_all, "dl19_ndcg10": ref_rank_dl19},
        "bm25_ref":        BM25_REF,
    }
    return results


# ---------------------------------------------------------------------------
# Part 3: 2×2 interaction (conditional)
# ---------------------------------------------------------------------------


def run_part3(
    ms_qids, ms_qrels, dl19_qids, dl19_qrels,
    best_agg: str,
    best_layers: list[int],
    best_layers_name: str,
) -> dict | None:
    print("\n" + "="*70)
    print(f"PART 3 — 2×2 interaction: {{arith, {best_agg}}} × {{all-48, {best_layers_name}}}")
    print("="*70)

    # Use delta_only (cleanest signal from Part 1+2)
    base = COMBOS["delta_only"]
    agg_str = best_agg.replace("id_", "")  # e.g. "trimmed_mean_0.10"

    configs_2x2 = {
        "arith_all48":      {**base, "normalize": "identity", "aggregate": "arithmetic_mean",
                             "layers": "all",         "rrf_k": 60},
        f"arith_{best_layers_name}": {**base, "normalize": "identity", "aggregate": "arithmetic_mean",
                             "layers": best_layers,   "rrf_k": 60},
        f"{agg_str}_all48": {**base, "normalize": "identity", "aggregate": agg_str,
                             "layers": "all",         "rrf_k": 60},
        f"{agg_str}_{best_layers_name}": {**base, "normalize": "identity", "aggregate": agg_str,
                             "layers": best_layers,   "rrf_k": 60},
    }

    results = {}
    print(f"\n  {'Config':<38} {'MS MRR@10':>10} {'DL19 NDCG@10':>13}")
    for cfg_name, cfg in configs_2x2.items():
        ms_run   = score_run(cfg, MSMARCO_CACHE, ms_qids)
        dl19_run = score_run(cfg, DL19_CACHE, dl19_qids)
        ms_mrr   = _mean(_mrr10_per_query(ms_run, ms_qrels))
        dl19_ndcg = _mean(_ndcg10_per_query(dl19_run, dl19_qrels))
        print(f"  {cfg_name:<38} {ms_mrr:>10.4f} {dl19_ndcg:>13.4f}")
        results[cfg_name] = {"ms_mrr10": ms_mrr, "dl19_ndcg10": dl19_ndcg}

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("SESSION 4a — Aggregator & Layer Selection (cache-only, GPU-free)")
    print("=" * 70)
    print("MANDATORY CAVEAT: Signal-validity ablation pending (GPU-bound).")
    print("  Results characterize aggregation behaviour only.")
    print("  No result here establishes query-conditional relevance signal.")
    print()

    # Load qrels and qids for both datasets
    print("Loading qrels...")
    ms_qrels   = _load_qrels(MSMARCO_DATASET)
    dl19_qrels = _load_qrels(DL19_DATASET)

    ms_qids   = _cached_qids(MSMARCO_CACHE, ms_qrels)
    dl19_qids = _cached_qids(DL19_CACHE, dl19_qrels)
    print(f"  MS MARCO dev-2k: {len(ms_qids)} queries")
    print(f"  TREC DL-19:      {len(dl19_qids)} queries")

    # Part 1
    part1 = run_part1(ms_qids, ms_qrels, dl19_qids, dl19_qrels)
    out1 = RESULTS_DIR / "aggregator_variants.json"
    with open(out1, "w") as fh:
        json.dump({"bm25_ref": BM25_REF, "results": part1}, fh, indent=2)
    print(f"\nSaved → {out1}")

    # Part 2
    part2 = run_part2(ms_qids, ms_qrels, dl19_qids, dl19_qrels)
    out2 = RESULTS_DIR / "layer_selection.json"
    with open(out2, "w") as fh:
        json.dump({"bm25_ref": BM25_REF, "results": part2}, fh, indent=2)
    print(f"Saved → {out2}")

    # Part 3: only if both Part 1 and Part 2 yield a clear candidate
    # Identify best agg from Part 1 (delta_only, highest MS MRR@10 among NEW_AGGS, p_holm < 0.05)
    best_agg_name: str | None = None
    best_agg_mrr = -1.0
    for cfg_name in NEW_AGGS:
        ph = part1["delta_only"]["rand_tests_vs_id_pruned"][cfg_name]["p_holm"]
        mrr = part1["delta_only"]["ms_mrr10"][cfg_name]
        if ph < 0.05 and mrr > best_agg_mrr:
            best_agg_mrr = mrr
            best_agg_name = cfg_name

    # Identify best layer subset from Part 2 (highest MS MRR@10, positive gain on both datasets)
    best_layer_name: str | None = None
    best_layer_mrr = part2["_references"]["id_arith_all48"]["ms_mrr10"]
    best_layer_layers: list[int] | None = None
    for sname, sdata in part2.items():
        if sname.startswith("_"):
            continue
        if sdata["ms_mrr10"] > best_layer_mrr and sdata["dl19_gain_vs_id_all"] >= 0:
            best_layer_mrr = sdata["ms_mrr10"]
            best_layer_name = sname
            best_layer_layers = sdata["layers"]

    if best_agg_name and best_layer_name and best_layer_layers:
        print(f"\nPart 3 triggered: best_agg={best_agg_name}, best_layers={best_layer_name}")
        part3 = run_part3(
            ms_qids, ms_qrels, dl19_qids, dl19_qrels,
            best_agg=best_agg_name,
            best_layers=best_layer_layers,
            best_layers_name=best_layer_name,
        )
        out3 = RESULTS_DIR / "interaction_2x2.json"
        with open(out3, "w") as fh:
            json.dump({"bm25_ref": BM25_REF, "best_agg": best_agg_name,
                       "best_layers": best_layer_name, "results": part3}, fh, indent=2)
        print(f"Saved → {out3}")
    else:
        reasons = []
        if not best_agg_name:
            reasons.append("no aggregator beats id_pruned at p_holm<0.05")
        if not best_layer_name:
            reasons.append("no layer subset beats all-48 on both datasets")
        print(f"\nPart 3 skipped: {'; '.join(reasons)}")

    print("\n" + "="*70)
    print("QUEUE NOTE: Null-query + resample ablations are pending GPU availability.")
    print("  Must run before Chapter 6. Gate: session4_signal_validity_spec.md Part 1.")
    print("="*70)


if __name__ == "__main__":
    main()

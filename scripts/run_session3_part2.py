"""Session 3 Part 2: outlier-layer mechanism test.

Hypothesis: rank_perquery's advantage over identity at 48 layers is due to
outlier neutralization — a small number of high-skew layers dominate the
arithmetic mean, and rank's bounded [0,1] range is the only normalizer that
fully removes their leverage.

Test: for each target matrix combo, compare three points:
  (low)  identity + all 48 layers
  (test) identity + 48 layers MINUS outlier layers  ("identity-pruned")
  (high) rank_perquery + all 48 layers

Outlier layers identified from results/skew_diagnostic.json at |median_skew| > 1.0.
For each combo, outlier set = union of per-matrix outlier sets.

If identity-pruned ≈ rank → mechanism is outlier neutralization.
If identity-pruned << rank → rank does something beyond layer dropping.

Runs on the MS MARCO dev cache (2000-query subsample, primary dataset).
Appends rows to results/runs.jsonl; saves verdict to results/session3_part2.json.

Usage::

    python scripts/run_session3_part2.py
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets
import pytrec_eval

from mamba_reranker.evaluator import Evaluator
from mamba_reranker.runner import ScoringRunner, hash_config

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

CACHE_DIR   = Path("cache/msmarco-dev")
RESULTS_DIR = Path("results")
DATASET_ID  = "msmarco-passage/dev/small"
SKEW_PATH   = RESULTS_DIR / "skew_diagnostic.json"

OUTLIER_THRESHOLD = 1.0

REDUCE = {"delta": "mean", "B": "l2norm", "C": "l2norm"}

# Matrix combos to test: use combos where rank clearly beats identity (from Part 1)
TEST_COMBOS = {
    "delta_only": ["delta"],
    "delta_C":    ["delta", "C"],
    "full":       ["delta", "B", "C"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_outlier_layers(threshold: float) -> dict[str, list[int]]:
    with open(SKEW_PATH) as f:
        diag = json.load(f)
    per_layer = diag["per_layer"]
    outliers: dict[str, list[int]] = {}
    for matrix in ["delta", "B", "C"]:
        outliers[matrix] = sorted(
            int(layer)
            for layer, v in per_layer[matrix].items()
            if abs(v["median_skew"]) > threshold
        )
    return outliers


def _pruned_layers(matrices: list[str], outlier_map: dict[str, list[int]]) -> list[int]:
    """48-layer set with the union of outlier layers for these matrices removed."""
    drop = set()
    for m in matrices:
        drop.update(outlier_map.get(m, []))
    return sorted(set(range(48)) - drop)


def _load_dataset():
    ds = ir_datasets.load(DATASET_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    query_ids = sorted(qid for qid in qrels if (CACHE_DIR / f"{qid}.npz").exists())
    return query_ids, qrels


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


def _run_config(cfg: dict, query_ids: list[str], qrels: dict, evaluator: Evaluator) -> dict:
    label      = cfg.pop("_label", "")
    abl_name   = cfg.pop("_ablation", "")
    normalizer = cfg["normalize"]
    layer_set  = cfg.pop("_layer_set_label", "")

    runner   = ScoringRunner(cfg, CACHE_DIR)
    trec_run = runner.run(query_ids)

    agg    = evaluator.evaluate(qrels, trec_run)
    pq_mrr = _per_query_mrr10(trec_run, qrels)

    return {
        "config_id":        cfg["config_id"],
        "config_hash":      hash_config(cfg),
        "dataset":          "msmarco-dev-2k",
        "metric_MRR@10":    agg.get("MRR@10", 0.0),
        "metric_NDCG@10":   agg.get("NDCG@10", 0.0),
        "per_query_MRR@10": pq_mrr,
        "n_queries":        len(query_ids),
        "timestamp":        datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "session":          "3-part2",
        "point_label":      label,
        "layer_set":        layer_set,
        "normalizer":       normalizer,
        "ablation":         abl_name,
    }


def _paired_randomization_test(a: np.ndarray, b: np.ndarray, seed: int = 42, n_perm: int = 10_000) -> float:
    diff = a - b
    obs  = np.abs(diff.mean())
    rng  = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(diff)))
    return float(((diff * signs).mean(axis=1).__abs__() >= obs).mean())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = RESULTS_DIR / "runs.jsonl"

    print("Loading outlier layers from skew diagnostic...")
    outlier_map = _load_outlier_layers(OUTLIER_THRESHOLD)
    for m, layers in outlier_map.items():
        print(f"  {m} outliers (|skew|>{OUTLIER_THRESHOLD}): {layers}")

    print("\nLoading MS MARCO dev dataset...")
    query_ids, qrels = _load_dataset()
    print(f"  {len(query_ids)} cached queries")

    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))

    # results[combo_name][point_label] = row
    results: dict[str, dict[str, dict]] = {}

    total_runs = len(TEST_COMBOS) * 3
    done = 0

    for combo_name, matrices in TEST_COMBOS.items():
        results[combo_name] = {}
        pruned = _pruned_layers(matrices, outlier_map)
        dropped = sorted(set(range(48)) - set(pruned))
        print(f"\n{'='*70}")
        print(f"Combo: {combo_name}  matrices={matrices}")
        print(f"  Outlier layers dropped: {dropped}  ({len(dropped)} layers)")
        print(f"  Pruned layer count: {len(pruned)}/48")

        point_configs = [
            ("identity_all48",   "identity",      list(range(48)),  "48layer-all"),
            ("identity_pruned",  "identity",      pruned,           f"48layer-minus{len(dropped)}outliers"),
            ("rank_all48",       "rank_perquery", list(range(48)),  "48layer-all"),
        ]

        for point_label, normalizer, layers, layer_set_label in point_configs:
            cfg = {
                "config_id":         f"s3p2_{combo_name}_{point_label}",
                "_label":            point_label,
                "_ablation":         combo_name,
                "_layer_set_label":  layer_set_label,
                "matrices":          matrices,
                "reduce":            REDUCE,
                "normalize":         normalizer,
                "log_matrices":      ["B", "C"],
                "aggregate":         "arithmetic_mean",
                "layers":            layers,
                "rrf_k":             60,
            }
            row = _run_config(cfg, query_ids, qrels, evaluator)
            results[combo_name][point_label] = row

            with open(runs_path, "a") as f:
                save_row = {k: v for k, v in row.items() if not k.startswith("_")}
                f.write(json.dumps(save_row) + "\n")

            done += 1
            print(
                f"  [{point_label:<20}]  MRR@10={row['metric_MRR@10']:.4f}"
                f"  NDCG@10={row['metric_NDCG@10']:.4f}  ({done}/{total_runs})"
            )

    # -----------------------------------------------------------------------
    # Three-point comparison and verdict
    # -----------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("THREE-POINT COMPARISON (MRR@10)")
    print("=" * 70)
    print(f"  {'combo':<14} {'id-all48':>10} {'id-pruned':>10} {'rank-all48':>11}  gap_closed  verdict")
    print("  " + "-" * 70)

    verdicts: dict[str, dict] = {}

    for combo_name in TEST_COMBOS:
        r = results[combo_name]
        low  = r["identity_all48"]["metric_MRR@10"]
        test = r["identity_pruned"]["metric_MRR@10"]
        high = r["rank_all48"]["metric_MRR@10"]
        span = high - low
        gap_closed = (test - low) / span if span > 0 else 0.0

        # Significance: is identity-pruned significantly better than identity-all?
        id_all_arr = np.array([r["identity_all48"]["per_query_MRR@10"].get(q, 0.0) for q in query_ids])
        id_pru_arr = np.array([r["identity_pruned"]["per_query_MRR@10"].get(q, 0.0) for q in query_ids])
        rk_all_arr = np.array([r["rank_all48"]["per_query_MRR@10"].get(q, 0.0) for q in query_ids])

        p_pruned_vs_all  = _paired_randomization_test(id_pru_arr, id_all_arr)
        p_rank_vs_pruned = _paired_randomization_test(rk_all_arr, id_pru_arr)

        if gap_closed >= 0.75:
            verdict = "CONFIRMED (outlier-neutral.)"
        elif gap_closed >= 0.40:
            verdict = "PARTIAL (mixed mechanism)"
        else:
            verdict = "NOT CONFIRMED (rank-specific)"

        print(
            f"  {combo_name:<14}  {low:>9.4f}  {test:>9.4f}  {high:>10.4f}"
            f"  {gap_closed:>9.1%}   {verdict}"
        )
        print(
            f"  {'':14}  p(pruned>all)={p_pruned_vs_all:.4f}  "
            f"p(rank>pruned)={p_rank_vs_pruned:.4f}"
        )

        verdicts[combo_name] = {
            "identity_all48":   low,
            "identity_pruned":  test,
            "rank_all48":       high,
            "gap_closed":       gap_closed,
            "p_pruned_vs_all":  p_pruned_vs_all,
            "p_rank_vs_pruned": p_rank_vs_pruned,
            "verdict":          verdict,
            "layers_dropped":   sorted(set(range(48)) - set(_pruned_layers(TEST_COMBOS[combo_name], outlier_map))),
        }

    # Overall mechanism verdict
    confirmed = sum(1 for v in verdicts.values() if "CONFIRMED" in v["verdict"])
    partial   = sum(1 for v in verdicts.values() if "PARTIAL"   in v["verdict"])
    print(f"\n  Overall: {confirmed}/3 confirmed, {partial}/3 partial")
    if confirmed >= 2:
        mech = "outlier-neutralization"
        mech_stmt = (
            "rank_perquery's gain is primarily outlier neutralization: "
            "a small number of high-skew layers dominate arithmetic mean; "
            "rank's bounded [0,1] range removes their leverage."
        )
    elif confirmed + partial >= 2:
        mech = "mixed"
        mech_stmt = (
            "Partial support for outlier-neutralization hypothesis. "
            "Rank also provides benefit beyond what layer dropping achieves."
        )
    else:
        mech = "rank-specific"
        mech_stmt = (
            "Outlier-neutralization alone does not explain rank's advantage. "
            "The mechanism is rank-specific and not reducible to layer dropping."
        )

    print(f"\n  Mechanism: {mech}")
    print(f"  Statement: {mech_stmt}")

    # Save
    out = {
        "dataset":    "msmarco-dev-2k",
        "n_queries":  len(query_ids),
        "threshold":  OUTLIER_THRESHOLD,
        "outlier_layers": outlier_map,
        "combos":     verdicts,
        "mechanism":  mech,
        "statement":  mech_stmt,
    }
    out_path = RESULTS_DIR / "session3_part2.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\nSaved → {out_path}")
    print(f"Appended {total_runs} rows → {runs_path}")


if __name__ == "__main__":
    main()

"""Session 2 Part 3: normalization experiment.

Runs the full 7-row ablation table under 4 normalizers × 2 layer sets = 8 tables.
Appends every config run to results/runs.jsonl (with per-query NDCG@10).
Computes C1/C2 contrasts with paired randomization tests and Holm correction.
Saves analysis to results/session2_contrasts.json and prints a summary.

Usage::

    python scripts/run_session2_experiment.py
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

CACHE_DIR = Path("cache/trec-dl-19")
RESULTS_DIR = Path("results")
DATASET_ID = "msmarco-passage/trec-dl-2019/judged"

LAYER_SETS = {
    "3layer": [16, 24, 32],
    "48layer": list(range(48)),
}

NORMALIZERS = ["identity", "log", "rank_perquery", "zscore_perquery"]

ABLATIONS = {
    "delta_only": ["delta"],
    "B_only":     ["B"],
    "C_only":     ["C"],
    "delta_B":    ["delta", "B"],
    "delta_C":    ["delta", "C"],
    "B_C":        ["B", "C"],
    "full":       ["delta", "B", "C"],
}

REDUCE = {"delta": "mean", "B": "l2norm", "C": "l2norm"}
N_PERM = 10_000
SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_dataset():
    ds = ir_datasets.load(DATASET_ID)
    qrels = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    query_ids = sorted(qid for qid in qrels if (CACHE_DIR / f"{qid}.npz").exists())
    return query_ids, qrels


def _run_config(cfg: dict, query_ids: list[str], qrels: dict, evaluator: Evaluator) -> dict:
    layer_label = cfg.pop("_layer_label", "")
    abl_name    = cfg.pop("_ablation", "")
    runner = ScoringRunner(cfg, CACHE_DIR)
    trec_run = runner.run(query_ids)
    metrics = evaluator.evaluate(qrels, trec_run)
    # Single pytrec_eval pass for per-query NDCG@10
    pq_evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    pq_raw = pq_evaluator.evaluate(trec_run)
    per_query = {qid: v["ndcg_cut_10"] for qid, v in pq_raw.items()}
    return {
        "config_id":           cfg["config_id"],
        "config_hash":         hash_config(cfg),
        "dataset":             "trec-dl-19",
        "metric_NDCG@10":      metrics.get("NDCG@10", 0.0),
        "metric_MRR@10":       metrics.get("MRR@10", 0.0),
        "per_query_NDCG@10":   per_query,
        "n_queries":           len(query_ids),
        "timestamp":           datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "layer_set":           layer_label,
        "normalizer":          cfg["normalize"],
        "ablation":            abl_name,
    }


def _paired_randomization_test(a: np.ndarray, b: np.ndarray) -> float:
    """Two-tailed paired randomization test, H0: mean(a - b) = 0."""
    diff = a - b
    obs = np.abs(diff.mean())
    rng = np.random.default_rng(SEED)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(N_PERM, len(diff)))
    perm_stats = np.abs((diff * signs).mean(axis=1))
    return float((perm_stats >= obs).mean())


def _holm_correct(p_values: list[float]) -> list[float]:
    n = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = p_values[idx] * (n - rank)
        running_max = max(running_max, adj)
        adjusted[idx] = min(1.0, running_max)
    return adjusted.tolist()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs_path = RESULTS_DIR / "runs.jsonl"

    print("Loading dataset...")
    query_ids, qrels = _load_dataset()
    print(f"  {len(query_ids)} queries")

    evaluator = Evaluator(mrr_cutoffs=(10, 100), ndcg_cutoffs=(10, 100))

    # Store all results in memory for contrast analysis
    # results[layer_label][normalizer][ablation_name] = row
    results: dict[str, dict[str, dict[str, dict]]] = {}

    total = len(LAYER_SETS) * len(NORMALIZERS) * len(ABLATIONS)
    done = 0

    for layer_label, layers in LAYER_SETS.items():
        results[layer_label] = {}
        for normalizer in NORMALIZERS:
            results[layer_label][normalizer] = {}
            print(f"\n--- layer_set={layer_label}  normalizer={normalizer} ---")
            for abl_name, matrices in ABLATIONS.items():
                cfg = {
                    "config_id":    f"{abl_name}_{normalizer}_{layer_label}",
                    "_layer_label": layer_label,
                    "_ablation":    abl_name,
                    "matrices":     matrices,
                    "reduce":       REDUCE,
                    "normalize":    normalizer,
                    "log_matrices": ["B", "C"],
                    "aggregate":    "arithmetic_mean",
                    "layers":       layers,
                    "rrf_k":        60,
                }
                row = _run_config(cfg, query_ids, qrels, evaluator)
                results[layer_label][normalizer][abl_name] = row
                with open(runs_path, "a") as f:
                    # strip private keys before saving
                    save_row = {k: v for k, v in row.items() if not k.startswith("_")}
                    f.write(json.dumps(save_row) + "\n")
                done += 1
                ndcg = row["metric_NDCG@10"]
                print(f"  {abl_name:<12} NDCG@10={ndcg:.4f}  ({done}/{total})")

    # -----------------------------------------------------------------------
    # Contrast analysis
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("CONTRAST ANALYSIS")
    print("=" * 72)

    contrasts_out: dict = {}

    for layer_label in LAYER_SETS:
        contrasts_out[layer_label] = {}
        print(f"\nLayer set: {layer_label}")

        # Collect per-query arrays for each (normalizer, ablation)
        def pq_arr(norm, abl):
            row = results[layer_label][norm][abl]
            return np.array([row["per_query_NDCG@10"].get(q, 0.0) for q in query_ids])

        # C1: full vs delta_C  (positive means full > delta_C, i.e. B helps)
        print(f"\n  C1: full - delta_C  (positive = B contributes positively)")
        print(f"  {'normalizer':<16} {'Δ NDCG@10':>10} {'p-value':>10} {'p-Holm':>10}")
        c1_ps = []
        c1_data = []
        for norm in NORMALIZERS[1:]:  # skip identity (it's the reference)
            full_arr = pq_arr(norm, "full")
            dc_arr   = pq_arr(norm, "delta_C")
            delta    = float((full_arr - dc_arr).mean())
            p        = _paired_randomization_test(full_arr, dc_arr)
            c1_ps.append(p)
            c1_data.append((norm, delta, p))
        c1_holm = _holm_correct(c1_ps)
        identity_delta_c1 = float(
            (pq_arr("identity", "full") - pq_arr("identity", "delta_C")).mean()
        )
        print(f"  {'identity':<16} {identity_delta_c1:>+10.4f} {'—':>10} {'—':>10}  (baseline)")
        for (norm, delta, p), p_holm in zip(c1_data, c1_holm):
            sig = "*" if p_holm < 0.05 else ""
            print(f"  {norm:<16} {delta:>+10.4f} {p:>10.4f} {p_holm:>10.4f} {sig}")
        contrasts_out[layer_label]["C1_full_vs_deltaC"] = [
            {"normalizer": n, "mean_delta": d, "p_raw": p, "p_holm": ph}
            for (n, d, p), ph in zip(c1_data, c1_holm)
        ]

        # C2a: delta_B vs delta_only
        print(f"\n  C2a: delta_B - delta_only  (positive = B helps delta)")
        print(f"  {'normalizer':<16} {'Δ NDCG@10':>10} {'p-value':>10} {'p-Holm':>10}")
        c2a_ps = []
        c2a_data = []
        for norm in NORMALIZERS[1:]:
            db_arr = pq_arr(norm, "delta_B")
            do_arr = pq_arr(norm, "delta_only")
            delta  = float((db_arr - do_arr).mean())
            p      = _paired_randomization_test(db_arr, do_arr)
            c2a_ps.append(p)
            c2a_data.append((norm, delta, p))
        c2a_holm = _holm_correct(c2a_ps)
        identity_delta_c2a = float(
            (pq_arr("identity", "delta_B") - pq_arr("identity", "delta_only")).mean()
        )
        print(f"  {'identity':<16} {identity_delta_c2a:>+10.4f} {'—':>10} {'—':>10}  (baseline)")
        for (norm, delta, p), p_holm in zip(c2a_data, c2a_holm):
            sig = "*" if p_holm < 0.05 else ""
            print(f"  {norm:<16} {delta:>+10.4f} {p:>10.4f} {p_holm:>10.4f} {sig}")
        contrasts_out[layer_label]["C2a_deltaB_vs_deltaOnly"] = [
            {"normalizer": n, "mean_delta": d, "p_raw": p, "p_holm": ph}
            for (n, d, p), ph in zip(c2a_data, c2a_holm)
        ]

        # C2b: B_C vs C_only
        print(f"\n  C2b: B_C - C_only  (positive = B helps C)")
        print(f"  {'normalizer':<16} {'Δ NDCG@10':>10} {'p-value':>10} {'p-Holm':>10}")
        c2b_ps = []
        c2b_data = []
        for norm in NORMALIZERS[1:]:
            bc_arr = pq_arr(norm, "B_C")
            co_arr = pq_arr(norm, "C_only")
            delta  = float((bc_arr - co_arr).mean())
            p      = _paired_randomization_test(bc_arr, co_arr)
            c2b_ps.append(p)
            c2b_data.append((norm, delta, p))
        c2b_holm = _holm_correct(c2b_ps)
        identity_delta_c2b = float(
            (pq_arr("identity", "B_C") - pq_arr("identity", "C_only")).mean()
        )
        print(f"  {'identity':<16} {identity_delta_c2b:>+10.4f} {'—':>10} {'—':>10}  (baseline)")
        for (norm, delta, p), p_holm in zip(c2b_data, c2b_holm):
            sig = "*" if p_holm < 0.05 else ""
            print(f"  {norm:<16} {delta:>+10.4f} {p:>10.4f} {p_holm:>10.4f} {sig}")
        contrasts_out[layer_label]["C2b_BC_vs_Conly"] = [
            {"normalizer": n, "mean_delta": d, "p_raw": p, "p_holm": ph}
            for (n, d, p), ph in zip(c2b_data, c2b_holm)
        ]

        # Full ablation table per normalizer
        print(f"\n  Full ablation table (NDCG@10):")
        header = f"  {'ablation':<12}" + "".join(f" {n:>14}" for n in NORMALIZERS)
        print(header)
        print("  " + "-" * (12 + 15 * len(NORMALIZERS)))
        for abl in ABLATIONS:
            row_str = f"  {abl:<12}"
            for norm in NORMALIZERS:
                v = results[layer_label][norm][abl]["metric_NDCG@10"]
                row_str += f" {v:>14.4f}"
            print(row_str)

    # Save contrast analysis
    out_path = RESULTS_DIR / "session2_contrasts.json"
    with open(out_path, "w") as f:
        json.dump(contrasts_out, f, indent=2)
    print(f"\nSaved contrast analysis to {out_path}")
    print(f"All {total} run rows appended to {runs_path}")


if __name__ == "__main__":
    main()

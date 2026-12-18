"""Repeated-seed CV for the DL-19 linear probe (docs/fold_composition_plan.md Task C).

The fold-composition check refuted the rankability/depth artifact: collapsed folds 0/4 are
*richer*, not harder. This script disentangles the remaining question — does the bimodal
collapse follow **specific queries** (query-intrinsic hardness ⇒ composition by some unmeasured
axis ⇒ stratified CV warranted) or the **fold indices** 0/4 (an accident of the seed-0 shuffle ⇒
small-sample / co-fold variance)?

Method: re-run the exact DL-19 nested CV over many seeds (cached features → near-free). Each seed
reshuffles the query→fold assignment, so a fixed query is grouped with different co-fold queries
and trained on a slightly different subset. For every query we collect its **held-out NDCG@10**
once per seed, then ask whether it is *consistently* at floor:

  * `floor_rate(q)` = fraction of seeds where q's held-out NDCG@10 ≤ floor (0.0704).
  * high floor_rate across seeds ⇒ query-intrinsic hardness (follows the query);
  * floor_rate near chance / high seed-variance ⇒ the collapse is fold-luck (follows the index).

Reuses `run_probe_dl19.build_query_data` (judged-train / full-pool-eval split), `probe.cv.
cross_validate`, and `run_latim_dl19` metric helpers. No extraction, no model.

Usage::
    python scripts/repeated_seed_cv_dl19.py                 # seeds 0..9, layers {7,16,31,40}
    python scripts/repeated_seed_cv_dl19.py --seeds 0-20 --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import cross_validate
from probe.features import EXTRACTION_LAYERS, default_config
from scripts.run_latim_dl19 import MODEL_NAME, load_dl19_eval_data, mean, per_query_ndcg10
from scripts.run_probe_dl19 import build_query_data

RESULTS_FILE = Path("results/repeated_seed_cv.json")
FLOOR = 0.0704          # doc-id random
SIGNAL = 0.0882         # LaTIM ℓ7
STABLE_FRACTION = 0.8   # ≥80% of seeds on one side ⇒ "stable"


def parse_seeds(spec: str) -> list[int]:
    spec = spec.strip()
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi)))
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    return list(range(int(spec)))


def analyze_query_stability(ndcg_by_qid: dict[str, list[float]]) -> dict:
    """Classify each query by its held-out NDCG@10 across seeds (pure; testable offline).

    Returns per-query floor_rate / signal_rate / mean / std plus aggregate counts:
      * ``stable_hard``  — ≥STABLE_FRACTION of seeds at/below floor (query-intrinsic hardness);
      * ``stable_good``  — ≥STABLE_FRACTION of seeds at/above signal (consistently clears LaTIM);
      * ``variable``     — neither (bounces with the fold shuffle).
    """
    per_query: dict[str, dict] = {}
    stable_hard, stable_good, variable = [], [], []
    for qid, vals in ndcg_by_qid.items():
        v = np.asarray(vals, dtype=float)
        floor_rate = float(np.mean(v <= FLOOR))
        signal_rate = float(np.mean(v >= SIGNAL))
        per_query[qid] = {
            "floor_rate": floor_rate, "signal_rate": signal_rate,
            "mean": float(v.mean()), "std": float(v.std()),
            "min": float(v.min()), "max": float(v.max()),
        }
        if floor_rate >= STABLE_FRACTION:
            stable_hard.append(qid)
        elif signal_rate >= STABLE_FRACTION:
            stable_good.append(qid)
        else:
            variable.append(qid)
    return {
        "per_query": per_query,
        "n_stable_hard": len(stable_hard),
        "n_stable_good": len(stable_good),
        "n_variable": len(variable),
        "stable_hard_qids": sorted(stable_hard),
        "follows_queries": len(stable_hard) >= max(2, len(per_query) // 10),
    }


def layer_reading(analysis: dict) -> str:
    """Plain-language reading for one layer's stability analysis."""
    if analysis["follows_queries"]:
        return (
            f"Collapse FOLLOWS SPECIFIC QUERIES: {analysis['n_stable_hard']} queries sit at/below "
            "floor in ≥80% of seeds regardless of fold-mates — query-intrinsic hardness "
            "(composition by an unmeasured axis). Stratified CV warranted."
        )
    return (
        f"Collapse is SEED-UNSTABLE: only {analysis['n_stable_hard']} consistently-floor queries; "
        f"{analysis['n_variable']} bounce with the shuffle — the bimodality is small-sample / "
        "co-fold variance, not a fixed hard-query set."
    )


def run(args) -> dict:
    seeds = parse_seeds(args.seeds)
    layers = list(EXTRACTION_LAYERS)
    config = default_config(model_name=MODEL_NAME)

    print("Loading ir_datasets …")
    _, _queries, qrels, _ = load_dl19_eval_data()
    eval_by_layer, train_by_layer = build_query_data(qrels, config)
    n_q = len(eval_by_layer[layers[0]])
    print(f"DL-19 probe repeated-seed CV: {n_q} queries, layers {layers}, seeds {list(seeds)} "
          f"({'cuda' if args.device in ('auto', 'cuda') else args.device})\n")

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    report: dict = {
        "dataset": "msmarco-passage/trec-dl-2019/judged", "system": "linear_probe_repeated_seed",
        "config": {"layers": layers, "seeds": list(seeds), "n_folds": args.n_folds,
                   "floor": FLOOR, "signal": SIGNAL, "stable_fraction": STABLE_FRACTION},
        "layers": {},
    }

    for ell in layers:
        # qid -> [held-out NDCG@10 for each seed]
        ndcg_by_qid: dict[str, list[float]] = {q: [] for q in eval_by_layer[ell]}
        per_seed_mean: list[float] = []
        for seed in seeds:
            cv = cross_validate(
                train_by_layer[ell], ell, eval_queries=eval_by_layer[ell],
                n_folds=args.n_folds, lr=args.lr, epochs=args.epochs, seed=seed, device=device,
            )
            seed_pq: dict[str, float] = {}
            for fold in cv.folds:
                qrels_fold = {q: qrels[q] for q in fold.heldout_scores if q in qrels}
                seed_pq.update(per_query_ndcg10(fold.heldout_scores, qrels_fold))
            for qid, val in seed_pq.items():
                ndcg_by_qid[qid].append(val)
            per_seed_mean.append(mean(seed_pq))
            print(f"  layer {ell:>2} seed {seed:>2}: mean held-out NDCG@10 = {mean(seed_pq):.4f}",
                  flush=True)

        analysis = analyze_query_stability(ndcg_by_qid)
        analysis["mean_ndcg_per_seed"] = per_seed_mean
        analysis["mean_ndcg_over_seeds"] = float(np.mean(per_seed_mean))
        analysis["reading"] = layer_reading(analysis)
        report["layers"][str(ell)] = analysis
        print(f"  layer {ell}: {analysis['reading']}\n")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", default="10", help="N (→0..N-1), 'a-b', or 'a,b,c'. Default 10.")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="auto")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

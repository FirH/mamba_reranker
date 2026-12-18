"""Stratified-CV re-run of the DL-19 linear probe (docs/fold_composition_plan.md Task C).

The repeated-seed sweep showed the bimodal collapse **follows specific queries** — a small
rankable minority carries the signal while ~30 queries sit at floor regardless of the shuffle.
Random query-level folds therefore land an uneven number of rankable queries per fold, producing
the bimodal per-fold NDCG (folds 0/4 collapse). This script balances that: it **stratifies the
outer folds on per-query rankability** so each held-out fold gets a representative share of the
rankable minority, then re-runs the exact nested CV.

Rankability is taken from the repeated-seed sweep (`results/repeated_seed_cv.json`): each query's
mean held-out NDCG@10 averaged over layers. **Methodology note (honest):** this uses prior
probe estimates to *design the folds* (not to score them — held-out scoring stays clean: each
fold's probe is trained only on the other folds). It is a **variance-reduction diagnostic** that
tests "do balanced folds remove the bimodal artifact and expose a stable central estimate?", NOT
a leakage-free held-out protocol — so its mean is read as a stability check on the ~0.085
repeated-seed central estimate, not as a new headline number.

Reuses `run_probe_dl19.build_query_data`, `probe.cv.{cross_validate, query_level_folds_stratified}`,
the batched-L2 fast path, and the `reclassify_probe_verdict` §5 bands. No model, no extraction.

Usage::
    python scripts/stratified_cv_dl19.py                 # needs results/repeated_seed_cv.json
    python scripts/stratified_cv_dl19.py --device auto
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import CVResult, cross_validate, query_level_folds_stratified
from probe.features import default_config
from scripts.reclassify_probe_verdict import FLOOR_BAND, SIGNAL_BAND, classify_layer
from scripts.run_latim_dl19 import MODEL_NAME, load_dl19_eval_data, mean, per_query_ndcg10
from scripts.run_probe_dl19 import build_query_data

REPEATED_FILE = Path("results/repeated_seed_cv.json")
RANDOM_CV_FILE = Path("results/probe_dl19_cv.json")
RESULTS_FILE = Path("results/stratified_cv_dl19.json")


def rankability_from_repeated(path: Path) -> dict[str, float]:
    """Per-query rankability = mean held-out NDCG@10 averaged over layers (repeated-seed sweep)."""
    rep = json.load(open(path, encoding="utf-8"))
    per_qid: dict[str, list[float]] = {}
    for layer_block in rep["layers"].values():
        for qid, stats in layer_block["per_query"].items():
            per_qid.setdefault(qid, []).append(stats["mean"])
    return {qid: float(np.mean(vals)) for qid, vals in per_qid.items()}


def run(args) -> dict:
    if not REPEATED_FILE.exists():
        raise FileNotFoundError(
            f"{REPEATED_FILE} not found. Run scripts/repeated_seed_cv_dl19.py first "
            "(stratification needs the per-query rankability estimates)."
        )
    config = default_config(model_name=MODEL_NAME)
    print("Loading ir_datasets …")
    _, _q, qrels, _ = load_dl19_eval_data()
    eval_by_layer, train_by_layer = build_query_data(qrels, config)
    layers = list(config.layers)

    strat = rankability_from_repeated(REPEATED_FILE)
    qids = list(train_by_layer[layers[0]].keys())
    folds = query_level_folds_stratified(qids, strat, args.n_folds, seed=args.seed)
    fold_sizes = [len(t) for _, t in folds]
    # Rankable = repeated-seed rankability ≥ signal band; show they're spread across folds.
    rankable = {q for q in qids if strat.get(q, 0.0) >= SIGNAL_BAND}
    rankable_per_fold = [sum(1 for q in t if q in rankable) for _, t in folds]
    print(f"Stratified outer folds (sizes {fold_sizes}); rankable (≥{SIGNAL_BAND}) per fold = "
          f"{rankable_per_fold} (was clumped under random splits)\n")

    device = args.device
    if device == "auto":
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    random_cv = json.load(open(RANDOM_CV_FILE, encoding="utf-8")) if RANDOM_CV_FILE.exists() else None

    report: dict = {
        "dataset": "msmarco-passage/trec-dl-2019/judged", "system": "linear_probe_stratified_cv",
        "stratified_on": "repeated_seed_per_query_rankability (fold design only; scoring clean)",
        "config": {"layers": layers, "n_folds": args.n_folds, "seed": args.seed,
                   "floor": FLOOR_BAND, "signal": SIGNAL_BAND},
        "rankable_per_fold": rankable_per_fold,
        "layers": {},
    }

    print(f"  {'Layer':>5}  {'stratified per-fold NDCG@10':>40}  {'mean':>7}  {'σ':>6}  {'label':>13}")
    print("  " + "-" * 84)
    for ell in layers:
        cv: CVResult = cross_validate(
            train_by_layer[ell], ell, eval_queries=eval_by_layer[ell],
            n_folds=args.n_folds, seed=args.seed, device=device, outer_folds=folds,
        )
        per_fold, per_query = [], {}
        for fold in cv.folds:
            qrels_fold = {q: qrels[q] for q in fold.heldout_scores if q in qrels}
            pq = per_query_ndcg10(fold.heldout_scores, qrels_fold)
            per_query.update(pq)
            per_fold.append(mean(pq))
        row = classify_layer(per_fold)
        heldout_mean = float(np.mean(list(per_query.values()))) if per_query else 0.0
        block = {
            "per_fold_ndcg10": per_fold, "heldout_ndcg10_mean": heldout_mean,
            "fold_std": float(np.std(per_fold)), "label": row["label"],
            "n_floor": row["n_floor"], "n_signal": row["n_signal"],
            "random_split_per_fold_ndcg10": (
                random_cv["layers"][str(ell)]["per_fold_ndcg10"] if random_cv else None
            ),
        }
        report["layers"][str(ell)] = block
        vec = "[" + ", ".join(f"{x:.3f}" for x in per_fold) + "]"
        print(f"  {ell:>5}  {vec:>40}  {heldout_mean:>7.4f}  {block['fold_std']:>6.3f}  {row['label']:>13}")

    # Aggregate reading: did stratification remove the bimodal straddle?
    labels = [b["label"] for b in report["layers"].values()]
    any_straddle = any(lbl == "UNDERPOWERED" for lbl in labels)
    report["overall_label"] = "UNDERPOWERED" if any_straddle else (
        "H1" if all(l == "H1" for l in labels) else "PARTIAL"
    )
    report["bimodality_removed"] = not any_straddle
    print(f"\n  Overall (stratified): {report['overall_label']}  "
          f"| bimodal straddle removed: {report['bimodality_removed']}")
    print("  Read as a stability check on the ~0.085 repeated-seed central estimate "
          "(fold design uses prior rankability; held-out scoring is clean).\n")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())

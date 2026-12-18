"""Reclassify the DL-19 linear-probe verdict from the PER-FOLD vectors (spec §5).

`results/probe_dl19_cv.json` was auto-verdicted **H1** by comparing the held-out NDCG@10
**mean** vs LaTIM 0.0882. That is wrong: the per-fold vectors are **bimodal** — folds 1/2/3
clear LaTIM while folds 0 and 4 collapse to ~floor at *every* layer {7,16,31,40}. Spec §5
routes a floor/signal **straddle** to UNDERPOWERED/INCONCLUSIVE (MS MARCO gate open), not H1.

This script makes that reclassification reproducible: pure function of the per-fold vectors
already in the JSON — **no model, no re-run, no loaders**. It writes
`results/probe_dl19_cv_corrected.json` carrying floors, per-layer rows, the cross-layer
fold-stability block, the overall verdict, and BOTH the original and corrected MS MARCO gate.

Plan: `docs/fold_composition_plan.md` Task B. Instruction: `docs/fold_composition_check.md`.

Usage::
    python scripts/reclassify_probe_verdict.py
    python scripts/reclassify_probe_verdict.py --in results/probe_dl19_cv.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Pre-registered constants — declared here, never tuned to data (B.1).
DOC_ID_RANDOM = 0.0704   # doc-id-order random floor
LATIM_L7 = 0.0882        # LaTIM fixed-aggregator ℓ7
BM25 = 0.506             # Anserini BM25
FLOOR_BAND = 0.0704      # fold ≤ this ⇒ "floor"
SIGNAL_BAND = 0.0882     # fold ≥ this ⇒ "signal" (clears LaTIM)
H3_BAR = 0.30            # strict near-BM25 bar for H3
STRADDLE_MIN_FLOOR = 1   # ≥1 floor fold ...
STRADDLE_MIN_SIGNAL = 2  # ... AND ≥2 signal folds ⇒ straddle

IN_FILE = Path("results/probe_dl19_cv.json")
OUT_FILE = Path("results/probe_dl19_cv_corrected.json")


def classify_layer(per_fold: list[float]) -> dict:
    """Classify one layer from its per-fold NDCG@10 vector (NOT the mean) — B.2.

    Decision order (pre-registered):
      1. every fold ≥ signal AND max ≥ H3 bar         → H3
      2. straddle (≥1 floor fold AND ≥2 signal folds) → UNDERPOWERED/INCONCLUSIVE (§5 last row)
      3. no fold reaches the signal band              → H1
      4. otherwise (some signal folds, not uniform)   → PARTIAL
    """
    v = list(per_fold)
    n_floor = sum(1 for x in v if x <= FLOOR_BAND)
    n_signal = sum(1 for x in v if x >= SIGNAL_BAND)
    mx = max(v) if v else 0.0

    if v and n_signal == len(v) and mx >= H3_BAR:
        label = "H3"
    elif n_floor >= STRADDLE_MIN_FLOOR and n_signal >= STRADDLE_MIN_SIGNAL:
        label = "UNDERPOWERED"
    elif n_signal == 0:
        label = "H1"
    else:
        label = "PARTIAL"

    return {
        "label": label,
        "per_fold_ndcg10": v,
        "n_floor": n_floor,
        "n_signal": n_signal,
        "max": mx,
        "floor_folds": [i for i, x in enumerate(v) if x <= FLOOR_BAND],
        "signal_folds": [i for i, x in enumerate(v) if x >= SIGNAL_BAND],
    }


def fold_stability(per_fold_by_layer: dict[str, list[float]], l2_by_layer: dict[str, list[float]]) -> dict:
    """Cross-layer fold-stability diagnostic (B.3).

    Reports which fold indices are ≤floor at *every* layer (all-layer-shared collapse ⇒
    composition artifact, supports UNDERPOWERED over H1) and whether the selected L2 differs
    on those collapsed folds vs the rest.
    """
    layers = list(per_fold_by_layer)
    n_folds = len(per_fold_by_layer[layers[0]])
    collapsed_every = [
        f for f in range(n_folds)
        if all(per_fold_by_layer[ell][f] <= FLOOR_BAND for ell in layers)
    ]

    l2_collapsed: list[float] = []
    l2_other: list[float] = []
    for ell in layers:
        for f in range(n_folds):
            (l2_collapsed if f in collapsed_every else l2_other).append(l2_by_layer[ell][f])

    def _mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "collapsed_at_every_layer": collapsed_every,
        "interpretation": (
            f"Folds {collapsed_every} collapse to ≤floor at EVERY layer — a composition "
            "artifact signature (specific held-out query groups unrankable regardless of "
            "layer), supporting UNDERPOWERED over H1."
            if collapsed_every
            else "No fold collapses at every layer; collapse is layer-specific."
        ),
        "l2_mean_collapsed_folds": _mean(l2_collapsed),
        "l2_mean_other_folds": _mean(l2_other),
        "l2_differs": (
            _mean(l2_collapsed) != _mean(l2_other)
            if l2_collapsed and l2_other else None
        ),
    }


def collapsed_folds_from_json(report: dict) -> list[int]:
    """Fold indices that are ≤floor at *every* layer, derived from a `probe_dl19_cv.json` dict.

    Shared with `check_fold_composition.py` so the collapsed/signal partition is computed from
    the per-fold NDCG vectors, never hardcoded (plan A.3 / test_collapsed_partition_from_json).
    """
    per_fold_by_layer = {ell: blk["per_fold_ndcg10"] for ell, blk in report["layers"].items()}
    l2_by_layer = {ell: blk["per_fold_l2"] for ell, blk in report["layers"].items()}
    return fold_stability(per_fold_by_layer, l2_by_layer)["collapsed_at_every_layer"]


def reclassify(report: dict) -> dict:
    """Build the corrected report from a `probe_dl19_cv.json` dict."""
    layers_in = report["layers"]
    per_fold_by_layer = {ell: blk["per_fold_ndcg10"] for ell, blk in layers_in.items()}
    l2_by_layer = {ell: blk["per_fold_l2"] for ell, blk in layers_in.items()}

    layer_rows = {ell: classify_layer(per_fold_by_layer[ell]) for ell in layers_in}
    labels = [row["label"] for row in layer_rows.values()]

    if all(l == "H1" for l in labels):
        overall = "H1"
    elif any(l == "UNDERPOWERED" for l in labels):
        overall = "UNDERPOWERED"
    elif any(l == "H3" for l in labels):
        overall = "H3"
    else:
        overall = "PARTIAL"

    corrected_gate_open = any(l != "H1" for l in labels)

    return {
        "dataset": report.get("dataset"),
        "system": "linear_probe_reclassified",
        "source": "results/probe_dl19_cv.json",
        "method": "per-fold vector classification (spec §5), not held-out mean",
        "floors": {"doc_id_random_ndcg10": DOC_ID_RANDOM, "latim_l7_ndcg10": LATIM_L7, "bm25_ndcg10": BM25},
        "bands": {
            "floor_band": FLOOR_BAND, "signal_band": SIGNAL_BAND, "h3_bar": H3_BAR,
            "straddle": f"≥{STRADDLE_MIN_FLOOR} floor fold AND ≥{STRADDLE_MIN_SIGNAL} signal folds",
        },
        "layers": layer_rows,
        "fold_stability": fold_stability(per_fold_by_layer, l2_by_layer),
        "overall_verdict": overall,
        "original_msmarco_gate_open": report.get("msmarco_gate_open"),
        "corrected_msmarco_gate_open": corrected_gate_open,
        "scope_limit": report.get("scope_limit"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="in_file", default=str(IN_FILE))
    p.add_argument("--out", dest="out_file", default=str(OUT_FILE))
    args = p.parse_args()

    with open(args.in_file, encoding="utf-8") as fh:
        report = json.load(fh)
    corrected = reclassify(report)

    print(f"\n{'='*64}\n  DL-19 probe verdict — reclassified from per-fold vectors\n{'='*64}")
    print(f"  Floors: random {DOC_ID_RANDOM}  LaTIM {LATIM_L7}  BM25 {BM25}")
    print(f"  Bands:  floor ≤{FLOOR_BAND}  signal ≥{SIGNAL_BAND}  H3 ≥{H3_BAR}  "
          f"straddle = ≥{STRADDLE_MIN_FLOOR} floor ∧ ≥{STRADDLE_MIN_SIGNAL} signal\n")
    print(f"  {'Layer':>5}  {'per-fold NDCG@10':>34}  {'floor':>5}  {'sig':>3}  {'label':>13}")
    print(f"  {'-'*70}")
    for ell, row in corrected["layers"].items():
        vec = "[" + ", ".join(f"{x:.3f}" for x in row["per_fold_ndcg10"]) + "]"
        print(f"  {ell:>5}  {vec:>34}  {row['n_floor']:>5}  {row['n_signal']:>3}  {row['label']:>13}")

    fs = corrected["fold_stability"]
    print(f"\n  Fold stability: collapsed-at-every-layer = {fs['collapsed_at_every_layer']}")
    print(f"    {fs['interpretation']}")
    print(f"    L2 mean (collapsed folds) = {fs['l2_mean_collapsed_folds']}  "
          f"(other folds) = {fs['l2_mean_other_folds']}")
    print(f"\n  OVERALL: {corrected['overall_verdict']}")
    print(f"  MS MARCO gate:  original = {corrected['original_msmarco_gate_open']}  "
          f"→ corrected = {corrected['corrected_msmarco_gate_open']}\n{'='*64}\n")

    Path(args.out_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_file, "w", encoding="utf-8") as fh:
        json.dump(corrected, fh, indent=2)
    print(f"Wrote {args.out_file}")


if __name__ == "__main__":
    main()

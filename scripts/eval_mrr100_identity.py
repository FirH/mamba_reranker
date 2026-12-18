"""Re-evaluate all identity-normalizer (RRF, no normalizer) MS MARCO configs with MRR@100.

Scores from cache (no GPU, no model). Runs the same configs as Session 3 Part 1 and
Part 2 (identity rows only), computing MRR@10, MRR@100, and NDCG@10.

Usage::
    python scripts/eval_mrr100_identity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from mamba_reranker.evaluator import Evaluator
from mamba_reranker.runner import ScoringRunner

CACHE_DIR   = Path("cache/msmarco-dev")
RESULTS_DIR = Path("results")
DATASET_ID  = "msmarco-passage/dev/small"
OUT_FILE    = RESULTS_DIR / "msmarco_identity_mrr100.json"
SKEW_PATH   = RESULTS_DIR / "skew_diagnostic.json"

REDUCE = {"delta": "mean", "B": "l2norm", "C": "l2norm"}

ABLATIONS = {
    "delta_only": ["delta"],
    "B_only":     ["B"],
    "C_only":     ["C"],
    "delta_B":    ["delta", "B"],
    "delta_C":    ["delta", "C"],
    "B_C":        ["B", "C"],
    "full":       ["delta", "B", "C"],
}

OUTLIER_LAYERS = {
    "delta": [27, 28, 30, 31, 32, 33, 34],
    "B":     [0, 30, 32],
    "C":     [14, 24, 31, 34],
}

PRUNED_COMBOS = {
    "delta_only": ["delta"],
    "delta_C":    ["delta", "C"],
    "full":       ["delta", "B", "C"],
}


def _pruned_layers(matrices: list[str]) -> list[int]:
    drop: set[int] = set()
    for m in matrices:
        drop.update(OUTLIER_LAYERS.get(m, []))
    return sorted(set(range(48)) - drop)


def _load_dataset():
    ds = ir_datasets.load(DATASET_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    query_ids = sorted(qid for qid in qrels if (CACHE_DIR / f"{qid}.npz").exists())
    return query_ids, qrels


def _score(
    abl_name: str,
    matrices: list[str],
    layers: list[int],
    query_ids: list[str],
    qrels: dict,
    evaluator: Evaluator,
    label: str,
) -> dict:
    cfg = {
        "config_id":    f"id_{abl_name}_{label}",
        "matrices":     matrices,
        "reduce":       REDUCE,
        "normalize":    "identity",
        "log_matrices": ["B", "C"],
        "aggregate":    "arithmetic_mean",
        "layers":       layers,
        "rrf_k":        60,
    }
    runner   = ScoringRunner(cfg, CACHE_DIR)
    trec_run = runner.run(query_ids)
    agg      = evaluator.evaluate(qrels, trec_run)
    return {
        "ablation":    abl_name,
        "layer_label": label,
        "n_layers":    len(layers),
        "MRR@10":      round(agg["MRR@10"],  4),
        "MRR@100":     round(agg["MRR@100"], 4),
        "NDCG@10":     round(agg["NDCG@10"], 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading MS MARCO dev dataset...")
    query_ids, qrels = _load_dataset()
    print(f"  {len(query_ids)} cached queries\n")

    evaluator = Evaluator(mrr_cutoffs=(10, 100), ndcg_cutoffs=(10,))
    rows: list[dict] = []

    # BM25 reference
    bm25_ref = {"ablation": "BM25 (reference)", "layer_label": "—", "n_layers": "—",
                "MRR@10": 0.1074, "MRR@100": "N/A", "NDCG@10": 0.1337}
    rows.append(bm25_ref)

    # Part 1: all ablations × {3-layer, 48-layer}
    for layer_label, layers in [("[16, 24, 32]", [16, 24, 32]),
                                  ("all 48", list(range(48)))]:
        abls = ["delta_C"] if layer_label == "[16, 24, 32]" else list(ABLATIONS.keys())
        for abl_name in abls:
            matrices = ABLATIONS[abl_name]
            row = _score(abl_name, matrices, layers, query_ids, qrels, evaluator, layer_label)
            rows.append(row)
            print(f"  {abl_name:<12} {layer_label:<14}  "
                  f"MRR@10={row['MRR@10']:.4f}  MRR@100={row['MRR@100']:.4f}")

    # Part 2: outlier-pruned configs
    print()
    for combo_name, matrices in PRUNED_COMBOS.items():
        pruned = _pruned_layers(matrices)
        n_dropped = 48 - len(pruned)
        label = f"48 − {n_dropped} outlier layers"
        row = _score(combo_name, matrices, pruned, query_ids, qrels, evaluator, label)
        rows.append(row)
        print(f"  {combo_name:<12} {label:<28}  "
              f"MRR@10={row['MRR@10']:.4f}  MRR@100={row['MRR@100']:.4f}")

    # Save JSON
    with open(OUT_FILE, "w") as f:
        json.dump({"dataset": DATASET_ID, "n_queries": len(query_ids),
                   "normalizer": "identity", "rrf_k": 60, "rows": rows}, f, indent=2)
    print(f"\nSaved → {OUT_FILE}")

    # Print table
    print("\n" + "=" * 72)
    print(f"  {'Matrices':<18} {'Layers':<28} {'MRR@10':>8} {'MRR@100':>8} {'NDCG@10':>8}")
    print("  " + "-" * 70)
    for r in rows:
        mrr100 = f"{r['MRR@100']:.4f}" if isinstance(r['MRR@100'], float) else r['MRR@100']
        print(f"  {r['ablation']:<18} {r['layer_label']:<28} "
              f"{r['MRR@10']:>8.4f} {mrr100:>8} {r['NDCG@10']:>8.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()

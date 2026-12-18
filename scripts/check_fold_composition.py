"""Fold-composition check for the DL-19 linear probe (docs/fold_composition_plan.md Task A).

Tests whether the bimodal collapse — folds 0/4 at ~floor at *every* layer — is a
**composition artifact** (those held-out folds hold the structurally-hardest queries) rather
than representational absence. If the collapsed folds are markedly lower on
`relevant_in_pool_per_q` (the rankability ceiling — a relevant doc not in the BM25 pool can
never be ranked) or judgment depth, the collapse is explained by *which queries landed there*,
which supports the UNDERPOWERED reclassification over H1.

Reuses existing loaders — `scripts.run_latim_dl19.load_dl19_eval_data` (queries/qrels) and the
`cache/trec-dl-19/{qid}.npz` candidate pool — and the fold→qid map persisted by
`run_probe_dl19.py --dump-folds`. No model, no training.

Usage::
    python scripts/run_probe_dl19.py --dump-folds        # produce the fold map first
    python scripts/check_fold_composition.py
    python scripts/check_fold_composition.py --collapsed 0,4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import query_level_folds
from scripts.reclassify_probe_verdict import collapsed_folds_from_json
from scripts.run_latim_dl19 import CACHE_DIR, MODEL_NAME, load_dl19_eval_data

FOLDS_FILE = Path("results/probe_dl19_folds.json")
CV_FILE = Path("results/probe_dl19_cv.json")
OUT_FILE = Path("results/fold_composition.json")


# ---------------------------------------------------------------------------
# Fold-map sourcing (A.1): prefer the persisted map; else reconstruct + verify.
# ---------------------------------------------------------------------------


def reconstruct_folds(qids: list[str], n_folds: int, seed: int) -> dict[int, list[str]]:
    """Re-derive the fold→qid map from the same splitter/seed the run uses."""
    return {
        i: list(test) for i, (_train, test) in enumerate(query_level_folds(qids, n_folds, seed=seed))
    }


def verify_reproduces(fold_map: dict[int, list[str]], qids: list[str], n_folds: int, seed: int) -> None:
    """Assert ``fold_map`` reproduces the run's split; raise on mismatch (A.1 guard)."""
    recon = reconstruct_folds(qids, n_folds, seed)
    as_sets = {int(k): set(v) for k, v in fold_map.items()}
    if as_sets != {k: set(v) for k, v in recon.items()}:
        raise ValueError(
            "fold map does not reproduce the run's split (seed/qids/splitter mismatch); aborting."
        )


def load_fold_map() -> tuple[dict[int, list[str]], str]:
    """Return ``(fold_map, source)``; prefer the persisted map, verifying it reproduces the run."""
    if FOLDS_FILE.exists():
        data = json.load(open(FOLDS_FILE, encoding="utf-8"))
        fold_map = {int(k): list(v) for k, v in data["folds"].items()}
        verify_reproduces(fold_map, data["qids_order"], data["n_folds"], data["seed"])
        return fold_map, "persisted"
    raise FileNotFoundError(
        f"{FOLDS_FILE} not found. Run `python scripts/run_probe_dl19.py --dump-folds` first "
        "(the fold map must come from the run's splitter/seed, not be fabricated)."
    )


# ---------------------------------------------------------------------------
# Per-fold composition stats (A.2), via existing loaders.
# ---------------------------------------------------------------------------


def _pool_doc_ids(qid: str) -> set[str]:
    path = CACHE_DIR / f"{qid}.npz"
    if not path.exists():
        return set()
    return {str(d) for d in np.load(path, allow_pickle=True)["doc_ids"]}


def fold_stats(test_qids: list[str], queries: dict, qrels: dict, tokenizer) -> dict:
    """Composition axes for one fold's held-out queries (A.2)."""
    judged, relevant, rel_in_pool, qlen = [], [], [], []
    for qid in test_qids:
        q_qrels = qrels.get(qid, {})
        judged.append(len(q_qrels))
        rel_docs = {d for d, r in q_qrels.items() if r >= 1}
        relevant.append(len(rel_docs))
        rel_in_pool.append(len(rel_docs & _pool_doc_ids(qid)))
        qlen.append(len(tokenizer(queries.get(qid, ""))["input_ids"]))
    return {
        "n_queries": len(test_qids),
        "judged_per_q_mean": mean(judged) if judged else 0.0,
        "judged_per_q_median": median(judged) if judged else 0.0,
        "relevant_per_q_mean": mean(relevant) if relevant else 0.0,
        "relevant_in_pool_per_q_mean": mean(rel_in_pool) if rel_in_pool else 0.0,
        "query_len_tokens_mean": mean(qlen) if qlen else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collapsed", default=None,
                   help="Comma-separated collapsed fold indices (default: derive from "
                        "probe_dl19_cv.json — folds ≤floor at every layer).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fold_map, source = load_fold_map()
    print(f"FOLD SOURCE: {source}")

    # Collapsed partition is DERIVED from the per-fold NDCG floor membership (A.3), not hardcoded.
    cv_report = json.load(open(CV_FILE, encoding="utf-8"))
    derived_collapsed = collapsed_folds_from_json(cv_report)
    if args.collapsed is not None:
        collapsed = [int(x) for x in args.collapsed.split(",")]
    else:
        collapsed = derived_collapsed
    signal = [f for f in sorted(fold_map) if f not in collapsed]
    print(f"Collapsed folds: {collapsed} (derived from cv json: {derived_collapsed})  "
          f"| signal folds: {signal}")

    print("Loading queries/qrels + tokenizer …")
    _, queries, qrels, _ = load_dl19_eval_data()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    per_fold = {f: fold_stats(fold_map[f], queries, qrels, tokenizer) for f in sorted(fold_map)}

    axes = [
        "n_queries", "judged_per_q_mean", "judged_per_q_median",
        "relevant_per_q_mean", "relevant_in_pool_per_q_mean", "query_len_tokens_mean",
    ]
    print(f"\n  {'fold':>4}  " + "  ".join(f"{a:>22}" for a in axes))
    print("  " + "-" * (6 + 24 * len(axes)))
    for f in sorted(fold_map):
        row = per_fold[f]
        mark = " (collapsed)" if f in collapsed else ""
        print(f"  {f:>4}  " + "  ".join(f"{row[a]:>22.3f}" for a in axes) + mark)

    def _grp_mean(folds: list[int], axis: str) -> float:
        return mean(per_fold[f][axis] for f in folds) if folds else 0.0

    contrast = {}
    print(f"\n  {'axis':>26}  {'collapsed':>11}  {'signal':>11}  {'Δ (coll-sig)':>13}")
    print("  " + "-" * 64)
    for a in axes[1:]:
        c, s = _grp_mean(collapsed, a), _grp_mean(signal, a)
        contrast[a] = {"collapsed": c, "signal": s, "delta": c - s}
        print(f"  {a:>26}  {c:>11.3f}  {s:>11.3f}  {c - s:>13.3f}")

    # Plain-language reading (A.3), three-way on the rankability ceiling + judgment depth.
    # "markedly" = the collapsed/signal gap exceeds 10% of the signal-fold mean on that axis.
    rip = contrast["relevant_in_pool_per_q_mean"]
    jd = contrast["judged_per_q_mean"]

    def _rel(axis: dict) -> float:
        return (axis["collapsed"] - axis["signal"]) / axis["signal"] if axis["signal"] else 0.0

    markedly_lower = _rel(rip) < -0.10 or _rel(jd) < -0.10
    markedly_higher = _rel(rip) > 0.10 and _rel(jd) > 0.10
    if markedly_lower:
        composition_artifact = True
        reading = (
            "COMPOSITION ARTIFACT: collapsed folds are markedly LOWER on relevant-in-pool "
            "and/or judgment depth — the collapse is explained by which queries landed there, "
            "supporting UNDERPOWERED over H1."
        )
    elif markedly_higher:
        composition_artifact = False
        reading = (
            "ANTI-ARTIFACT (rankability): collapsed folds are markedly HIGHER on relevant-in-"
            "pool AND judgment depth — they are EASIER on paper yet collapse, so the bimodality "
            "is NOT a rankability/depth artifact. The UNDERPOWERED verdict stands on small-"
            "sample instability, but its cause is elsewhere (query difficulty/topic/probe "
            "generalization) — MS MARCO adjudication and repeated-seed CV are the deciders."
        )
    else:
        composition_artifact = False
        reading = (
            "Composition does NOT explain the collapse: axes are similar across collapsed vs "
            "signal folds — H1 regains some support."
        )
    print(f"\n  Reading: {reading}\n")

    out = {
        "fold_source": source,
        "collapsed_folds": collapsed,
        "collapsed_derived_from_cv_json": derived_collapsed,
        "signal_folds": signal,
        "per_fold": {str(f): per_fold[f] for f in sorted(fold_map)},
        "contrast": contrast,
        "composition_artifact": composition_artifact,
        "reading": reading,
    }
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {OUT_FILE}")


if __name__ == "__main__":
    main()

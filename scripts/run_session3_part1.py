"""Session 3 Part 1: MS MARCO dev confirmation.

Runs rank_perquery + 48-layer ablation (7 matrix combos) plus identity + 48-layer
and identity + 3-layer baselines on the 2000-query MS MARCO dev subsample.

Primary metric for contrasts: MRR@10 (MS MARCO standard).
Also records NDCG@10 for cross-dataset comparability.

Contrasts tested (rank_perquery + 48-layer):
  C1:  full        − delta_C   (positive = B contributes)
  C2a: delta_B     − delta_only (positive = B helps delta)
  C2b: B_C         − C_only    (positive = B helps C)
  C3:  delta_B     − delta_C   (positive = 48-layer matrix flip is real)

Paired randomization test, 10,000 permutations, Holm-corrected across C1–C3.
Appends runs to results/runs.jsonl; saves contrasts to results/session3_contrasts.json.

Usage::

    python scripts/run_session3_part1.py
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

CACHE_DIR  = Path("cache/msmarco-dev")
RESULTS_DIR = Path("results")
DATASET_ID  = "msmarco-passage/dev/small"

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

# (normalizer, layer_label, layers, ablations)
RUN_PLAN = [
    ("rank_perquery", "48layer", list(range(48)), list(ABLATIONS.keys())),
    ("identity",      "48layer", list(range(48)), list(ABLATIONS.keys())),
    ("identity",      "3layer",  [16, 24, 32],   ["delta_C"]),
]

N_PERM = 10_000
SEED   = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_dataset():
    ds = ir_datasets.load(DATASET_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qrel in ds.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
    # Only score queries we have cached
    query_ids = sorted(qid for qid in qrels if (CACHE_DIR / f"{qid}.npz").exists())
    return query_ids, qrels


def _per_query_mrr10(
    trec_run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    """Compute per-query MRR@10 using binary relevance (threshold=1)."""
    binary_qrels = {
        qid: {did: int(rel >= 1) for did, rel in docs.items()}
        for qid, docs in qrels.items()
    }
    truncated = {
        qid: dict(sorted(docs.items(), key=lambda x: (-x[1], x[0]))[:10])
        for qid, docs in trec_run.items()
    }
    evaluator = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
    raw = evaluator.evaluate(truncated)
    return {qid: v["recip_rank"] for qid, v in raw.items()}


def _per_query_ndcg10(
    trec_run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
) -> dict[str, float]:
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    raw = evaluator.evaluate(trec_run)
    return {qid: v["ndcg_cut_10"] for qid, v in raw.items()}


def _run_config(
    cfg: dict,
    query_ids: list[str],
    qrels: dict,
    evaluator: Evaluator,
) -> dict:
    layer_label = cfg.pop("_layer_label", "")
    abl_name    = cfg.pop("_ablation", "")
    normalizer  = cfg["normalize"]

    runner = ScoringRunner(cfg, CACHE_DIR)
    trec_run = runner.run(query_ids)

    agg = evaluator.evaluate(qrels, trec_run)
    pq_mrr  = _per_query_mrr10(trec_run, qrels)
    pq_ndcg = _per_query_ndcg10(trec_run, qrels)

    return {
        "config_id":          cfg["config_id"],
        "config_hash":        hash_config(cfg),
        "dataset":            "msmarco-dev-2k",
        "metric_MRR@10":      agg.get("MRR@10", 0.0),
        "metric_NDCG@10":     agg.get("NDCG@10", 0.0),
        "per_query_MRR@10":   pq_mrr,
        "per_query_NDCG@10":  pq_ndcg,
        "n_queries":          len(query_ids),
        "timestamp":          datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "layer_set":          layer_label,
        "normalizer":         normalizer,
        "ablation":           abl_name,
    }


def _paired_randomization_test(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    obs  = np.abs(diff.mean())
    rng  = np.random.default_rng(SEED)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(N_PERM, len(diff)))
    perm_stats = np.abs((diff * signs).mean(axis=1))
    return float((perm_stats >= obs).mean())


def _holm_correct(p_values: list[float]) -> list[float]:
    n     = len(p_values)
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

    print("Loading MS MARCO dev dataset...")
    query_ids, qrels = _load_dataset()
    print(f"  {len(query_ids)} cached queries found")

    evaluator = Evaluator(mrr_cutoffs=(10,), ndcg_cutoffs=(10,))

    # results[normalizer][layer_label][ablation] = row
    results: dict[str, dict[str, dict[str, dict]]] = {}

    total = sum(len(abls) for _, _, _, abls in RUN_PLAN)
    done  = 0

    for normalizer, layer_label, layers, ablation_names in RUN_PLAN:
        results.setdefault(normalizer, {}).setdefault(layer_label, {})
        print(f"\n--- normalizer={normalizer}  layer_set={layer_label} ---")
        for abl_name in ablation_names:
            matrices = ABLATIONS[abl_name]
            cfg = {
                "config_id":    f"s3_{abl_name}_{normalizer}_{layer_label}",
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
            results[normalizer][layer_label][abl_name] = row

            with open(runs_path, "a") as f:
                save_row = {k: v for k, v in row.items() if not k.startswith("_")}
                f.write(json.dumps(save_row) + "\n")

            done += 1
            print(
                f"  {abl_name:<12}  MRR@10={row['metric_MRR@10']:.4f}"
                f"  NDCG@10={row['metric_NDCG@10']:.4f}  ({done}/{total})"
            )

    # -----------------------------------------------------------------------
    # Summary tables
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("ABLATION TABLE — rank_perquery + 48-layer (MRR@10 | NDCG@10)")
    print("=" * 72)
    rank_res = results["rank_perquery"]["48layer"]
    id48_res = results["identity"]["48layer"]
    id3_row  = results["identity"]["3layer"].get("delta_C")
    print(f"{'ablation':<14} {'rank MRR@10':>12} {'rank NDCG@10':>13} {'id48 MRR@10':>12} {'id48 NDCG@10':>13}")
    print("-" * 66)
    for abl in ABLATIONS:
        rr = rank_res[abl]
        ir = id48_res[abl]
        print(
            f"  {abl:<12}  {rr['metric_MRR@10']:>11.4f}  {rr['metric_NDCG@10']:>12.4f}"
            f"  {ir['metric_MRR@10']:>11.4f}  {ir['metric_NDCG@10']:>12.4f}"
        )
    if id3_row:
        print(
            f"\n  {'delta_C (id/3L)':<12}  {'—':>11}  {'—':>12}"
            f"  {id3_row['metric_MRR@10']:>11.4f}  {id3_row['metric_NDCG@10']:>12.4f}"
            f"  ← project baseline"
        )

    # -----------------------------------------------------------------------
    # Contrast analysis (rank_perquery + 48-layer, per-query MRR@10)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("CONTRAST ANALYSIS — rank_perquery + 48-layer vs identity + 48-layer")
    print("Primary metric: per-query MRR@10.  N=" + str(len(query_ids)))
    print("=" * 72)

    def pq_arr(norm: str, layer: str, abl: str) -> np.ndarray:
        row = results[norm][layer][abl]
        return np.array([row["per_query_MRR@10"].get(q, 0.0) for q in query_ids])

    # Compute contrasts for rank_perquery + 48layer
    CONTRASTS = [
        ("C1",  "full",    "delta_C",    "positive = B contributes"),
        ("C2a", "delta_B", "delta_only", "positive = B helps delta"),
        ("C2b", "B_C",     "C_only",     "positive = B helps C"),
        ("C3",  "delta_B", "delta_C",    "positive = 48L flip is real"),
    ]

    contrast_ps: list[float] = []
    contrast_data: list[dict] = []

    for label, abl_a, abl_b, desc in CONTRASTS:
        rank_a = pq_arr("rank_perquery", "48layer", abl_a)
        rank_b = pq_arr("rank_perquery", "48layer", abl_b)
        id_a   = pq_arr("identity",      "48layer", abl_a)
        id_b   = pq_arr("identity",      "48layer", abl_b)

        mean_rank = float((rank_a - rank_b).mean())
        mean_id   = float((id_a   - id_b).mean())
        p         = _paired_randomization_test(rank_a, rank_b)
        contrast_ps.append(p)
        contrast_data.append({
            "label":       label,
            "abl_a":       abl_a,
            "abl_b":       abl_b,
            "desc":        desc,
            "mean_delta_rank": mean_rank,
            "mean_delta_id":   mean_id,
            "p_raw":       p,
        })

    holm_ps = _holm_correct(contrast_ps)

    print(f"\n  {'label':<6} {'Δ MRR (rank)':>13} {'Δ MRR (id)':>12} {'p-raw':>8} {'p-Holm':>8}  desc")
    print("  " + "-" * 76)
    for cd, ph in zip(contrast_data, holm_ps):
        sig = " *" if ph < 0.05 else ""
        print(
            f"  {cd['label']:<6}  {cd['mean_delta_rank']:>+12.4f}  {cd['mean_delta_id']:>+11.4f}"
            f"  {cd['p_raw']:>8.4f}  {ph:>8.4f}{sig}  {cd['desc']}"
        )
        cd["p_holm"] = ph

    # -----------------------------------------------------------------------
    # Decision branch
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("DECISION BRANCH")
    print("=" * 72)

    c3 = next(cd for cd in contrast_data if cd["label"] == "C3")
    # Check if rank_perquery > identity for delta_B at 48-layer
    rank_db_mrr = results["rank_perquery"]["48layer"]["delta_B"]["metric_MRR@10"]
    id_db_mrr   = results["identity"]["48layer"]["delta_B"]["metric_MRR@10"]
    rank_beats_id = rank_db_mrr > id_db_mrr

    # Check significance of rank > identity (C3 contrast uses delta_B vs delta_C,
    # but we also need rank_perquery significantly better than identity for delta_B)
    rank_arr = pq_arr("rank_perquery", "48layer", "delta_B")
    id_arr   = pq_arr("identity",      "48layer", "delta_B")
    p_rank_vs_id = _paired_randomization_test(rank_arr, id_arr)
    print(f"\n  rank_perquery delta_B MRR@10 = {rank_db_mrr:.4f}")
    print(f"  identity      delta_B MRR@10 = {id_db_mrr:.4f}")
    print(f"  rank > identity: {rank_beats_id}   p(rank vs id) = {p_rank_vs_id:.4f}")
    print(f"\n  C3 (delta_B − delta_C) under rank_perquery:")
    print(f"    Δ MRR@10 = {c3['mean_delta_rank']:+.4f}   p_holm = {c3['p_holm']:.4f}")

    if c3["mean_delta_rank"] >= 0 and rank_beats_id and p_rank_vs_id < 0.05:
        branch = "A"
        print("\n  >> BRANCH A: delta_B >= delta_C holds AND rank_perquery > identity")
        print("     The 48-layer rank regime is confirmed. Adopt as new baseline.")
        print("     Proceed to Part 2 (outlier-layer mechanism test).")
    elif c3["mean_delta_rank"] < 0:
        branch = "B"
        print("\n  >> BRANCH B: delta_C > delta_B on MS MARCO (matrix flip reverted).")
        print("     Session 2's delta_B win was a 43-query artefact.")
        print("     Re-baseline on MS MARCO ordering; Part 2 still runs.")
    else:
        branch = "C"
        print("\n  >> BRANCH C: rank_perquery does not beat identity on MS MARCO.")
        print("     Session 2 headline was DL-19 overfit end-to-end.")
        print("     Revert to 3-layer delta_C baseline; pivot to Direction 4a.")

    # -----------------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------------
    contrasts_out = {
        "dataset":       "msmarco-dev-2k",
        "n_queries":     len(query_ids),
        "metric":        "MRR@10",
        "branch":        branch,
        "contrasts":     contrast_data,
        "rank_vs_id_deltaB": {
            "rank_MRR@10": rank_db_mrr,
            "id_MRR@10":   id_db_mrr,
            "p_raw":       p_rank_vs_id,
        },
    }
    out_path = RESULTS_DIR / "session3_contrasts.json"
    with open(out_path, "w") as f:
        json.dump(contrasts_out, f, indent=2)

    print(f"\nSaved contrast analysis → {out_path}")
    print(f"Appended {total} run rows → {runs_path}")


if __name__ == "__main__":
    main()

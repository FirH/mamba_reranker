"""Config-driven scoring runner that reads from the per-layer vector cache.

Usage examples::

    # Reproduce delta_C baseline on TREC DL-19 (no GPU needed)
    python scripts/run_from_cache.py \\
        --cache-dir cache/trec-dl-19 \\
        --runner-config configs/runner_baseline_delta_C.yaml \\
        --dataset trec-dl-19

    # Smoke test (no downloads, uses a pre-built smoke cache)
    python scripts/run_from_cache.py --smoke --cache-dir /tmp/smoke_cache

Results are appended to ``results/runs.jsonl`` (one JSON line per run).
Per-query NDCG@10 scores are stored in every row for significance testing.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DATASET_IDS = {
    "trec-dl-19": "msmarco-passage/trec-dl-2019/judged",
    "msmarco-dev": "msmarco-passage/dev/small",
}

DATASET_LABELS = {
    "trec-dl-19": "trec-dl-19",
    "msmarco-dev": "msmarco-dev",
}


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return ""


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run config-driven scorer from cache")
    p.add_argument("--cache-dir", default="cache/trec-dl-19")
    p.add_argument("--runner-config", default="configs/runner_baseline_delta_C.yaml",
                   help="YAML file with the runner config dict")
    p.add_argument("--dataset", choices=list(DATASET_IDS), default="trec-dl-19")
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--run-file", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--smoke", action="store_true", help="Offline smoke run")
    p.add_argument("--smoke-cache-dir", default=None,
                   help="Cache dir to use for smoke (defaults to --cache-dir)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    import yaml
    from mamba_reranker.evaluator import Evaluator
    from mamba_reranker.runner import ScoringRunner, hash_config

    # Load runner config
    if args.smoke:
        runner_config = {
            "config_id": "smoke_delta_C",
            "matrices": ["delta", "C"],
            "reduce": {"delta": "mean", "B": "l2norm", "C": "l2norm"},
            "normalize": "identity",
            "aggregate": "arithmetic_mean",
            "layers": "all",
            "rrf_k": 60,
        }
    else:
        with open(args.runner_config, encoding="utf-8") as fh:
            runner_config = yaml.safe_load(fh)

    cache_dir = Path(args.smoke_cache_dir or args.cache_dir)
    config_hash = hash_config(runner_config)
    config_id = runner_config.get("config_id", config_hash)

    # Load dataset
    if args.smoke:
        from scripts._common import build_synthetic_dataset
        queries_candidates, qrels, _ = build_synthetic_dataset()
        dataset_label = "smoke"
        query_ids = list(queries_candidates.keys())
    else:
        from scripts._common import load_real_queries_candidates
        queries_candidates, qrels, _ = load_real_queries_candidates(
            DATASET_IDS[args.dataset],
            top_k=args.top_k,
            limit=args.limit,
            run_file=args.run_file,
        )
        dataset_label = DATASET_LABELS[args.dataset]
        query_ids = list(queries_candidates.keys())

    evaluator = Evaluator(
        mrr_cutoffs=(10, 100),
        ndcg_cutoffs=(10, 100),
    )

    runner = ScoringRunner(runner_config, cache_dir)
    trec_run = runner.run(query_ids)

    # Evaluate
    metrics = evaluator.evaluate(qrels, trec_run)

    # Per-query NDCG@10
    per_query_ndcg: dict[str, float] = {}
    for qid in query_ids:
        if qid not in trec_run or qid not in qrels:
            continue
        single_run = {qid: trec_run[qid]}
        single_qrels = {qid: qrels[qid]}
        q_metrics = evaluator.evaluate(single_qrels, single_run)
        per_query_ndcg[qid] = q_metrics.get("NDCG@10", 0.0)

    # Print headline
    print(f"\n=== {config_id} on {dataset_label} ===")
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v:.4f}")

    # Build results row
    row = {
        "config_id": config_id,
        "config_hash": config_hash,
        "dataset": dataset_label,
        "metric_NDCG@10": metrics.get("NDCG@10", 0.0),
        "metric_MRR@10": metrics.get("MRR@10", 0.0),
        "per_query_NDCG@10": per_query_ndcg,
        "n_queries": len(query_ids),
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cache_pool_mode": runner_config.get("pool_mode", "mean"),
        "git_commit": _get_git_commit(),
    }

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    runs_path = results_dir / "runs.jsonl"
    with open(runs_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")

    print(f"\nAppended result to {runs_path}")


if __name__ == "__main__":
    main()

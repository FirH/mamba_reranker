"""End-to-end MS MARCO passage reranking with the Mamba selectivity reranker.

Examples:
    Fast offline smoke test (tiny random model + synthetic data, no downloads)::

        python scripts/run_msmarco.py --smoke

    Real run against MS MARCO dev/small (requires ir_datasets download + a BM25 run)::

        python scripts/run_msmarco.py --config configs/default.yaml \\
            --run-file runs/bm25.msmarco-dev.trec --limit 100

Prints the headline metrics (MRR@10/100, NDCG@10/100), prints the full ablation table,
and writes ``results/ablation_table.csv`` and ``results/vram_log.csv``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # make the project root importable when the script is run directly (not installed as a package)

from scripts._common import (  # noqa: E402
    build_smoke_extractor,
    build_synthetic_dataset,
    load_config,
    load_real_queries_candidates,
    run_full_experiment,
    set_seed,
)

DATASET_ID = "msmarco-passage/dev/small"  # 6,980 queries with official BM25 top-1000 candidates; standard MRR@10 eval set


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fully offline with a tiny random model and synthetic data.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max number of queries.")
    parser.add_argument("--top-k", type=int, default=1000, help="Candidates per query (default 1000 matches standard MS MARCO protocol).")
    parser.add_argument("--run-file", default=None, help="TREC run file for BM25 candidates.")
    parser.add_argument("--device", default=None, help="Override config device (cpu/cuda/auto).")
    parser.add_argument("--fast", action="store_true", help="Skip null_query and resample_query ablations.")
    parser.add_argument("--reset-checkpoint", action="store_true", help="Delete any saved checkpoint and start scoring from scratch.")
    return parser.parse_args()


def main() -> None:
    """Run the MS MARCO pipeline (smoke or real)."""
    args = parse_args()

    if args.smoke:
        config = {
            "seed": 42,
            "rrf": {"k": 60},
            "evaluation": {"mrr_cutoffs": [10, 100], "ndcg_cutoffs": [10, 100]},
            "ablation": {"null_query_text": "N/A", "resample_count": 3},
            "results_dir": "results",
        }
        set_seed(config["seed"])
        extractor = build_smoke_extractor(config["seed"])
        queries_candidates, qrels, query_pool = build_synthetic_dataset()
        run_full_experiment(
            extractor, queries_candidates, qrels, query_pool, config, "MS MARCO (smoke)",
            reset_checkpoint=args.reset_checkpoint,
        )
        return

    config = load_config(args.config)
    set_seed(config.get("seed", 42))
    if args.fast:
        config.setdefault("ablation", {})["skip_baselines"] = True

    from mamba_reranker.extractor import MambaProjectionExtractor

    model_cfg = config.get("model", {})
    extract_cfg = config.get("extraction", {})
    extractor = MambaProjectionExtractor.from_pretrained(
        model_cfg.get("name", "state-spaces/mamba-370m-hf"),
        layer_indices=extract_cfg.get("layer_indices"),
        max_length=extract_cfg.get("max_length", 512),
        separator=extract_cfg.get("separator", "<|endoftext|>"),
        device=args.device or model_cfg.get("device", "auto"),  # CLI --device flag overrides the value in the config file
        dtype=model_cfg.get("dtype", "float32"),
        batch_size=extract_cfg.get("batch_size", 1),
    )

    queries_candidates, qrels, query_pool = load_real_queries_candidates(
        DATASET_ID, top_k=args.top_k, limit=args.limit, run_file=args.run_file  # limit caps query count for quick development runs without a full eval
    )
    run_full_experiment(extractor, queries_candidates, qrels, query_pool, config, "MS MARCO dev", reset_checkpoint=args.reset_checkpoint)


if __name__ == "__main__":
    main()

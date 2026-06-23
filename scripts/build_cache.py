"""Build the per-layer pooled vector cache for TREC DL-19 or MS MARCO dev.

Usage examples::

    # Full TREC DL-19 run (requires GPU + downloaded data)
    python scripts/build_cache.py --dataset trec-dl-19 --cache-dir cache/trec-dl-19

    # MS MARCO dev/small
    python scripts/build_cache.py --dataset msmarco-dev --cache-dir cache/msmarco-dev

    # Offline smoke test (no model or data downloads needed)
    python scripts/build_cache.py --smoke --cache-dir /tmp/smoke_cache

The script skips queries whose .npz already exists, so interrupted runs can be
resumed by re-running the same command.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

DATASET_IDS = {
    "trec-dl-19": "msmarco-passage/trec-dl-2019/judged",
    "msmarco-dev": "msmarco-passage/dev/small",
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build per-layer vector cache")
    p.add_argument("--dataset", choices=list(DATASET_IDS), default="trec-dl-19")
    p.add_argument("--cache-dir", default="cache/trec-dl-19")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--run-file", default=None, help="TREC run file for first-stage candidates")
    p.add_argument("--top-k", type=int, default=1000)
    p.add_argument("--limit", type=int, default=None, help="Cap number of queries")
    p.add_argument("--skip", type=int, default=0, help="Skip the first N queries (for parallel sharding)")
    p.add_argument("--device", default=None)
    p.add_argument("--smoke", action="store_true", help="Offline smoke run with tiny model")
    p.add_argument("--model-name", default="state-spaces/mamba-370m-hf")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    from scripts._common import (
        build_smoke_extractor,
        build_synthetic_dataset,
        load_config,
        load_real_queries_candidates,
    )
    from mamba_reranker.cache import build_query_cache

    cache_dir = Path(args.cache_dir)

    if args.smoke:
        extractor = build_smoke_extractor()
        queries_candidates, _, _ = build_synthetic_dataset()
        model_name = "smoke"
    else:
        config = load_config(args.config)
        extraction_cfg = config.get("extraction", {})
        model_cfg = config.get("model", {})
        device = args.device or model_cfg.get("device", "auto")

        from mamba_reranker.extractor import MambaProjectionExtractor

        extractor = MambaProjectionExtractor.from_pretrained(
            args.model_name,
            max_length=extraction_cfg.get("max_length", 512),
            device=device,
            dtype=model_cfg.get("dtype", "float32"),
            batch_size=extraction_cfg.get("batch_size", 8),
        )
        model_name = args.model_name
        dataset_id = DATASET_IDS[args.dataset]
        queries_candidates, _, _ = load_real_queries_candidates(
            dataset_id,
            top_k=args.top_k,
            limit=args.limit,
            skip=args.skip,
            run_file=args.run_file,
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    already_done = {p.stem for p in cache_dir.glob("*.npz")}
    todo = [
        (qid, query, candidates)
        for qid, (query, candidates) in queries_candidates.items()
        if qid not in already_done
    ]
    skipped = len(queries_candidates) - len(todo)
    if skipped:
        print(f"Resuming: {skipped} queries already cached, {len(todo)} remaining.")

    for qid, query, candidates in tqdm(todo, desc="Building cache", unit="q"):
        build_query_cache(
            extractor,
            qid,
            query,
            candidates,
            cache_dir,
            model_name=model_name,
        )

    print(f"\nCache written to {cache_dir}/ ({len(queries_candidates)} queries total)")


if __name__ == "__main__":
    main()

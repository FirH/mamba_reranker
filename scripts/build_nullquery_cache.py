"""Build null-query cache for Session 4 Part 1.

Reads doc pools from the existing real-query cache (cache/msmarco-dev/), fetches
doc texts from the ir_datasets docstore, and re-runs extraction with a content-free
query string. Supports resume (skips existing .npz files).

Run both variants in parallel on separate GPUs::

    python -u scripts/build_nullquery_cache.py \
        --null-query "N/A" --cache-dir cache/msmarco-dev-nullquery-na \
        --device cuda:0 > logs/nullcache_na.log 2>&1 &

    python -u scripts/build_nullquery_cache.py \
        --null-query "." --cache-dir cache/msmarco-dev-nullquery-dot \
        --device cuda:1 > logs/nullcache_dot.log 2>&1 &
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

REAL_CACHE = Path("cache/msmarco-dev")
DATASET_ID = "msmarco-passage/dev/small"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build null-query cache")
    p.add_argument("--null-query",  default="N/A",
                   help="Content-free query string (e.g. 'N/A' or '.')")
    p.add_argument("--cache-dir",   required=True,
                   help="Output cache directory for this null-query variant")
    p.add_argument("--real-cache",  default=str(REAL_CACHE),
                   help="Existing real-query cache to read doc pools from")
    p.add_argument("--dataset",     default=DATASET_ID)
    p.add_argument("--model-name",  default="state-spaces/mamba-370m-hf")
    p.add_argument("--device",      default=None)
    p.add_argument("--dtype",       default="float32")
    p.add_argument("--batch-size",  type=int, default=32)
    p.add_argument("--max-length",  type=int, default=512)
    p.add_argument("--limit",       type=int, default=None,
                   help="Cap number of queries (for quick validation runs)")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    real_cache = Path(args.real_cache)
    out_dir    = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_qids = sorted(p.stem for p in real_cache.glob("*.npz"))
    if args.limit:
        all_qids = all_qids[:args.limit]

    already_done = {p.stem for p in out_dir.glob("*.npz")}
    todo = [qid for qid in all_qids if qid not in already_done]
    if len(all_qids) - len(todo):
        print(f"Resuming: {len(all_qids) - len(todo)} already done, {len(todo)} remaining.")
    if not todo:
        print("Nothing to do.")
        return

    print(f"Null query:  {args.null_query!r}")
    print(f"Output dir:  {out_dir}")
    print(f"Queries:     {len(todo)}")

    import ir_datasets
    ds = ir_datasets.load(args.dataset)
    docstore = ds.docs_store()

    from mamba_reranker.extractor import MambaProjectionExtractor
    from mamba_reranker.cache import load_cache_arrays, build_query_cache

    extractor = MambaProjectionExtractor.from_pretrained(
        args.model_name,
        max_length=args.max_length,
        device=args.device or "auto",
        dtype=args.dtype,
        batch_size=args.batch_size,
    )

    null_query = args.null_query
    t0 = time.time()

    for i, qid in enumerate(tqdm(todo, unit="q", desc="null-query cache")):
        arrays = load_cache_arrays(real_cache, qid)
        doc_ids = arrays["doc_ids"]

        candidates: list[tuple[str, str]] = []
        for doc_id in doc_ids:
            try:
                candidates.append((doc_id, docstore.get(doc_id).text))
            except KeyError:
                continue

        if not candidates:
            continue

        build_query_cache(
            extractor,
            qid,
            null_query,
            candidates,
            out_dir,
            model_name=args.model_name,
        )

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            remaining = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(f"  {i+1}/{len(todo)} done | {rate:.1f} q/s | ETA {remaining/60:.0f} min")

    print(f"\nDone. {len(todo)} queries written to {out_dir}/")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

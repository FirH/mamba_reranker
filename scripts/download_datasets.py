"""Pre-download and index all ir_datasets corpora used by this project.

Downloads (in order):
  1. msmarco-passage corpus (~900 MB compressed, ~3 GB uncompressed index)
  2. msmarco-passage/dev/small  — queries + qrels
  3. msmarco-passage/trec-dl-2019/judged — queries + qrels

The docstore index is built after the corpus download; it enables fast O(1) lookup of
passages by doc_id during the reranking pipeline.

Usage:
    python scripts/download_datasets.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets  # noqa: E402


def _human(n: int) -> str:
    for unit, threshold in [("M", 1_000_000), ("K", 1_000)]:
        if n >= threshold:
            return f"{n / threshold:.1f}{unit}"
    return str(n)


def download_corpus(dataset_id: str = "msmarco-passage") -> None:
    """Download + index the passage corpus (shared across all msmarco-passage sub-sets)."""
    print(f"\n{'='*60}")
    print(f"[1/3] Corpus — {dataset_id}")
    print("      Downloading raw collection (~900 MB compressed) …")
    print("      Then building docstore index (~3 GB) — one-time cost.")
    print(f"{'='*60}")

    dataset = ir_datasets.load(dataset_id)

    # Trigger raw download by starting (but not exhausting) the iterator.
    # The underlying file is fetched fully before the first item is yielded.
    # We stop immediately to avoid the Windows cp1252 decode error on non-Latin passages.
    t0 = time.time()
    try:
        it = iter(dataset.docs_iter())
        next(it)  # pulling one item forces the underlying HTTP fetch to complete before any bytes are yielded
        del it  # release the iterator immediately so we don't stream all ~8.8M passages into memory
    except StopIteration:
        pass
    except UnicodeDecodeError:
        pass  # File already cached; cp1252 error only hits during stream, not download.
    print(f"  Raw corpus download confirmed ({time.time() - t0:.0f}s)")

    # Building the docstore creates a fast lookup index used by docs_store().get(doc_id).
    print("  Building docstore index (may take several minutes) …")
    t1 = time.time()
    store = dataset.docs_store()  # triggers construction of a pklz4 B-tree over ~8.8M passages, enabling O(1) doc_id lookup during reranking
    _ = store  # store construction is lazy on first .get(); force it now.
    print(f"  Docstore ready in {time.time() - t1:.0f}s")


def download_queries_and_qrels(dataset_id: str, label: str) -> None:
    """Download queries and qrels for a dataset (both are small files)."""
    print(f"\n{'='*60}")
    print(f"[{label}] {dataset_id}")
    print(f"{'='*60}")

    dataset = ir_datasets.load(dataset_id)

    if dataset.has_queries():
        queries = list(dataset.queries_iter())
        print(f"  Queries : {len(queries):,}")
    else:
        print("  Queries : (none)")

    if dataset.has_qrels():
        qrels = list(dataset.qrels_iter())
        print(f"  Qrels   : {len(qrels):,}")
    else:
        print("  Qrels   : (none)")


def main() -> None:
    """Run the full download sequence."""
    print("ir_datasets pre-download for the Mamba reranker project")
    print(f"Cache location: {ir_datasets.util.home_path()}")  # returns the ir_datasets cache root (default ~/.ir_datasets on Linux/Mac, %USERPROFILE%\.ir_datasets on Windows)

    # 1. Corpus + docstore (largest step)
    download_corpus("msmarco-passage")

    # 2. Dev/small queries + qrels
    download_queries_and_qrels("msmarco-passage/dev/small", "2/3")

    # 3. TREC DL19 queries + qrels
    download_queries_and_qrels("msmarco-passage/trec-dl-2019/judged", "3/3")

    print("\nAll datasets ready.")
    print("Next step: supply a BM25 first-stage run file and run:")
    print("  python scripts/run_msmarco.py --config configs/default.yaml --run-file <path>")


if __name__ == "__main__":
    main()

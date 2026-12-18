"""Extract post-norm doc-span-mean probe features for an arbitrary layer set.

Generalizes `run_probe_layer33.py` phase 1 to any layer tuple, into its own config-keyed
cache dir so the published {7,16,31,40} and {33} caches are never touched.

All requested layers come from ONE forward pass per (query, doc) pair — the pass dominates
cost, so extracting {1,15,37,43} costs about the same as extracting a single layer.

Usage::
    python scripts/extract_probe_layers.py --dataset msmarco --layers 1 15 37 43 \
        --cache-dir cache/probe_features/msmarco_lextra --device cuda:0
    python scripts/extract_probe_layers.py --dataset dl19 --layers 1 15 37 43 \
        --cache-dir cache/probe_features/dl19_lextra --device cuda:1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from probe.features import (
    ExtractionConfig,
    extract_query_features,
    feature_cache_path,
    load_query_features,
    save_query_features,
)

MODEL_NAME = "state-spaces/mamba-370m-hf"

DATASETS = {
    "msmarco": ("msmarco-passage/dev/small", Path("cache/msmarco-dev")),
    "dl19": ("msmarco-passage/trec-dl-2019/judged", Path("cache/trec-dl-19")),
}


def _fetch_from_latim_cache(latim_cache: Path, qid: str, docstore) -> list[tuple[str, str]]:
    """The query's cached BM25 candidate pool as [(doc_id, text)] — same source as the drivers."""
    data = np.load(latim_cache / f"{qid}.npz", allow_pickle=True)
    cands = []
    for doc_id in (str(d) for d in data["doc_ids"]):
        try:
            cands.append((doc_id, docstore.get(doc_id).text))
        except KeyError:
            pass
    return cands


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    p.add_argument("--layers", type=int, nargs="+", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--limit", type=int, default=None,
                   help="Query count (MS MARCO probe subsample = 100).")
    p.add_argument("--shard", type=int, nargs=2, default=None, metavar=("IDX", "TOTAL"))
    p.add_argument("--reset", action="store_true")
    args = p.parse_args()

    import torch
    from transformers import AutoTokenizer, MambaForCausalLM

    from probe.linear_probe import freeze_backbone

    layers = tuple(sorted(args.layers))
    config = ExtractionConfig(
        layers=layers, post_norm=True, pooling="doc_mean",
        max_length=args.max_length, model_name=MODEL_NAME,
    )
    dataset_id, latim_cache = DATASETS[args.dataset]
    probe_cache = Path(args.cache_dir)

    cache_files = sorted(latim_cache.glob("*.npz"), key=lambda q: q.name)
    if args.limit:
        cache_files = cache_files[: args.limit]
    if args.shard:
        idx, total = args.shard
        cache_files = [f for i, f in enumerate(cache_files) if i % total == idx]
        print(f"  Shard {idx}/{total}: {len(cache_files)} queries")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
        else args.device
    )

    print(f"Loading model on {device} …", flush=True)
    model = MambaForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=getattr(torch, args.dtype))
    model.config.use_cache = False
    model.to(device)
    model.eval()
    freeze_backbone(model)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Opening docstore ({dataset_id}) …", flush=True)
    docstore = ir_datasets.load(dataset_id).docs_store()
    queries = {q.query_id: q.text for q in ir_datasets.load(dataset_id).queries_iter()}

    probe_cache.mkdir(parents=True, exist_ok=True)
    done = skipped = 0
    for cache_path in cache_files:
        qid = cache_path.stem
        out_path = feature_cache_path(probe_cache, qid)
        if not args.reset and load_query_features(out_path, config) is not None:
            skipped += 1
            continue
        query_text = queries.get(qid, "")
        if not query_text:
            continue
        cands = _fetch_from_latim_cache(latim_cache, qid, docstore)
        if not cands:
            continue
        print(f"  [{done+1}/{len(cache_files)}] qid={qid} ({len(cands)} docs) …", flush=True)
        doc_ids, feats = extract_query_features(
            model, tokenizer, query_text, cands, layers,
            max_length=args.max_length, device=device,
        )
        save_query_features(out_path, doc_ids, feats, config)
        done += 1
    print(f"  Done: {done} extracted, {skipped} already cached → {probe_cache}", flush=True)


if __name__ == "__main__":
    main()

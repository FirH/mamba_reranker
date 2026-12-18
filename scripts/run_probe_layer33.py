"""Linear-probe diagnostic for layer 33 on MS MARCO + DL-19.

Adds layer 33 to the probe comparison without invalidating the existing
{7,16,31,40} feature cache. Uses separate cache dirs keyed to (33,) only.
Also re-runs the layer-7 CV on the existing {7,16,31,40} MS MARCO cache to
compute MRR@100 (not stored in the original probe_msmarco.json).

Outputs: results/probe_layer33_results.json

Usage::
    # Phase 1 — extract layer 33 features (needs GPU, ~30-60 min)
    python scripts/run_probe_layer33.py --extract-only
    python scripts/run_probe_layer33.py --extract-only --shard 0 2
    python scripts/run_probe_layer33.py --extract-only --shard 1 2

    # Phase 2 — CV + metrics (no GPU needed)
    python scripts/run_probe_layer33.py --eval-only

    # Both phases
    python scripts/run_probe_layer33.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import CVResult, L2_GRID, cross_validate
from probe.features import (
    ExtractionConfig,
    extract_query_features,
    feature_cache_path,
    load_query_features,
    save_query_features,
)
from probe.linear_probe import QueryData
import ir_datasets
import pytrec_eval

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_NAME   = "state-spaces/mamba-370m-hf"
TARGET_LAYER = 33

MSMARCO_ID   = "msmarco-passage/dev/small"
DL19_ID      = "msmarco-passage/trec-dl-2019/judged"

MSMARCO_LATIM_CACHE = Path("cache/msmarco-dev")
DL19_LATIM_CACHE    = Path("cache/trec-dl-19")

# Separate cache dirs keyed to (33,) — do not overwrite {7,16,31,40} caches
MSMARCO_L33_CACHE = Path("cache/probe_features/msmarco_l33")
DL19_L33_CACHE    = Path("cache/probe_features/dl19_l33")

# Existing {7,16,31,40} MS MARCO cache for layer-7 MRR@100
MSMARCO_EXISTING_CACHE = Path("cache/probe_features/msmarco")

RESULTS_FILE = Path("results/probe_layer33_results.json")

N_FOLDS      = 5
INNER_FOLDS  = 4


def l33_config(max_length: int = 512) -> ExtractionConfig:
    return ExtractionConfig(
        layers=(TARGET_LAYER,),
        post_norm=True,
        pooling="doc_mean",
        max_length=max_length,
        model_name=MODEL_NAME,
    )


def existing_msmarco_config(max_length: int = 512) -> ExtractionConfig:
    return ExtractionConfig(
        layers=(7, 16, 31, 40),
        post_norm=True,
        pooling="doc_mean",
        max_length=max_length,
        model_name=MODEL_NAME,
    )


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _binary_qrels(qrels: dict) -> dict:
    return {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}


def per_query_mrr(run: dict, qrels: dict, cutoff: int) -> dict[str, float]:
    binary = _binary_qrels(qrels)
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))[:cutoff])
        for q, docs in run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


def per_query_ndcg10(run: dict, qrels: dict) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {qid: m["ndcg_cut_10"] for qid, m in ev.evaluate(run).items()}


def _mean(d: dict) -> float:
    v = list(d.values())
    return float(np.mean(v)) if v else 0.0


# ---------------------------------------------------------------------------
# CV result → metrics
# ---------------------------------------------------------------------------

def cv_to_msmarco_metrics(cv: CVResult, qrels: dict) -> dict:
    pq_mrr10:  dict[str, float] = {}
    pq_mrr100: dict[str, float] = {}
    fold_mrr10: list[float] = []
    for fold in cv.folds:
        run = fold.heldout_scores
        qrels_fold = {q: qrels[q] for q in run if q in qrels}
        m10  = per_query_mrr(run, qrels_fold, 10)
        m100 = per_query_mrr(run, qrels_fold, 100)
        pq_mrr10.update(m10)
        pq_mrr100.update(m100)
        fold_mrr10.append(_mean(m10))
    return {
        "mrr10":      _mean(pq_mrr10),
        "mrr100":     _mean(pq_mrr100),
        "fold_mrr10": fold_mrr10,
        "fold_std":   float(np.std(fold_mrr10)) if fold_mrr10 else 0.0,
    }


def cv_to_dl19_metrics(cv: CVResult, qrels: dict) -> dict:
    pq_ndcg: dict[str, float] = {}
    fold_ndcg: list[float] = []
    for fold in cv.folds:
        run = fold.heldout_scores
        qrels_fold = {q: qrels[q] for q in run if q in qrels}
        nd = per_query_ndcg10(run, qrels_fold)
        pq_ndcg.update(nd)
        fold_ndcg.append(_mean(nd))
    return {
        "ndcg10":      _mean(pq_ndcg),
        "fold_ndcg10": fold_ndcg,
        "fold_std":    float(np.std(fold_ndcg)) if fold_ndcg else 0.0,
    }


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_msmarco_qrels() -> dict:
    ds = ir_datasets.load(MSMARCO_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qr in ds.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)
    return qrels


def load_dl19_qrels() -> dict:
    ds = ir_datasets.load(DL19_ID)
    qrels: dict[str, dict[str, int]] = {}
    for qr in ds.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)
    return qrels


def load_queries(dataset_id: str) -> dict[str, str]:
    ds = ir_datasets.load(dataset_id)
    return {q.query_id: q.text for q in ds.queries_iter()}


# ---------------------------------------------------------------------------
# Phase 1 — feature extraction
# ---------------------------------------------------------------------------

def _fetch_from_latim_cache(latim_cache: Path, qid: str, docstore,
                             limit: int | None = None) -> list[tuple[str, str]]:
    data = np.load(latim_cache / f"{qid}.npz", allow_pickle=True)
    doc_ids = [str(d) for d in data["doc_ids"]]
    if limit:
        doc_ids = doc_ids[:limit]
    cands = []
    for doc_id in doc_ids:
        try:
            cands.append((doc_id, docstore.get(doc_id).text))
        except KeyError:
            pass
    return cands


def extract_l33_features(args, dataset_id: str, latim_cache: Path,
                          probe_cache: Path, queries: dict, limit: int | None) -> None:
    import torch
    from transformers import AutoTokenizer, MambaForCausalLM
    from probe.linear_probe import freeze_backbone

    config = l33_config(args.max_length)
    shard = tuple(args.shard) if args.shard else None

    cache_files = sorted(latim_cache.glob("*.npz"), key=lambda p: p.name)
    if limit:
        cache_files = cache_files[:limit]
    if shard:
        idx, total = shard
        cache_files = [f for i, f in enumerate(cache_files) if i % total == idx]
        print(f"  Shard {idx}/{total}: {len(cache_files)} queries")

    if args.device == "auto":
        if shard and torch.cuda.is_available():
            device = torch.device(f"cuda:{shard[0]}")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("Loading model …")
    model = MambaForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=getattr(torch, args.dtype))
    model.config.use_cache = False
    model.to(device)
    model.eval()
    freeze_backbone(model)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Opening docstore ({dataset_id}) …")
    docstore = ir_datasets.load(dataset_id).docs_store()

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
        print(f"  [{done+1}] qid={qid} ({len(cands)} docs) …", flush=True)
        doc_ids, feats = extract_query_features(
            model, tokenizer, query_text, cands, (TARGET_LAYER,),
            max_length=args.max_length, device=device,
        )
        save_query_features(out_path, doc_ids, feats, config)
        done += 1
    print(f"  Done: {done} extracted, {skipped} cached.")


# ---------------------------------------------------------------------------
# Phase 2 — CV
# ---------------------------------------------------------------------------

def _load_features_msmarco_l33(config: ExtractionConfig, qrels: dict,
                                 limit: int | None) -> tuple[dict, dict]:
    eval_map:  dict[str, QueryData] = {}
    train_map: dict[str, QueryData] = {}
    paths = sorted(MSMARCO_L33_CACHE.glob("*.npz"))
    if limit:
        paths = paths[:limit]
    for path in paths:
        qid = path.stem
        loaded = load_query_features(path, config)
        if loaded is None:
            print(f"  [SKIP] {qid}: stale/missing")
            continue
        doc_ids, feats = loaded
        labels = np.array(
            [1 if qrels.get(qid, {}).get(d, 0) >= 1 else 0 for d in doc_ids], dtype=int
        )
        X = feats[TARGET_LAYER]
        eval_map[qid] = QueryData(qid, list(doc_ids), X, labels)
        if labels.any():
            train_map[qid] = QueryData(qid, list(doc_ids), X, labels)
    return eval_map, train_map


def _load_features_dl19_l33(config: ExtractionConfig, qrels: dict) -> tuple[dict, dict]:
    eval_map:  dict[str, QueryData] = {}
    train_map: dict[str, QueryData] = {}
    for path in sorted(DL19_L33_CACHE.glob("*.npz")):
        qid = path.stem
        loaded = load_query_features(path, config)
        if loaded is None:
            print(f"  [SKIP] {qid}: stale/missing")
            continue
        doc_ids, feats = loaded
        labels = np.array([qrels.get(qid, {}).get(d, 0) for d in doc_ids], dtype=int)
        judged = np.array([d in qrels.get(qid, {}) for d in doc_ids], dtype=bool)
        X = feats[TARGET_LAYER]
        eval_map[qid] = QueryData(qid, list(doc_ids), X, labels)
        if judged.any():
            jids = [d for d, m in zip(doc_ids, judged) if m]
            train_map[qid] = QueryData(qid, jids, X[judged], labels[judged])
    return eval_map, train_map


def _load_features_msmarco_l7(qrels: dict, limit: int | None) -> tuple[dict, dict]:
    """Load layer 7 features from existing {7,16,31,40} cache for MRR@100 recomputation."""
    config = existing_msmarco_config()
    eval_map:  dict[str, QueryData] = {}
    train_map: dict[str, QueryData] = {}
    paths = sorted(MSMARCO_EXISTING_CACHE.glob("*.npz"))
    if limit:
        paths = paths[:limit]
    for path in paths:
        qid = path.stem
        loaded = load_query_features(path, config)
        if loaded is None:
            continue
        doc_ids, feats = loaded
        labels = np.array(
            [1 if qrels.get(qid, {}).get(d, 0) >= 1 else 0 for d in doc_ids], dtype=int
        )
        X = feats[7]
        eval_map[qid] = QueryData(qid, list(doc_ids), X, labels)
        if labels.any():
            train_map[qid] = QueryData(qid, list(doc_ids), X, labels)
    return eval_map, train_map


def run_cv(train_map: dict, eval_map: dict, layer: int, args) -> CVResult:
    import torch
    if args.device == "auto":
        cv_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        cv_device = args.device
    return cross_validate(
        train_map, layer, eval_queries=eval_map,
        n_folds=N_FOLDS, inner_folds=INNER_FOLDS,
        lr=args.lr, epochs=args.epochs, seed=args.seed,
        device=cv_device,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--eval-only",    action="store_true")
    p.add_argument("--limit",        type=int, default=100,
                   help="MS MARCO query limit (default 100).")
    p.add_argument("--device",  default="auto")
    p.add_argument("--dtype",   default="float32")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lr",     type=float, default=1e-2)
    p.add_argument("--epochs", type=int,   default=200)
    p.add_argument("--seed",   type=int,   default=0)
    p.add_argument("--reset",  action="store_true")
    p.add_argument("--shard",  type=int, nargs=2, metavar=("INDEX", "TOTAL"))
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("Loading datasets …")
    ms_qrels  = load_msmarco_qrels()
    dl19_qrels = load_dl19_qrels()

    # -----------------------------------------------------------------------
    # Phase 1 — extract
    # -----------------------------------------------------------------------
    if not args.eval_only:
        ms_queries   = load_queries(MSMARCO_ID)
        dl19_queries = load_queries(DL19_ID)

        print(f"\n[Extract] MS MARCO layer {TARGET_LAYER} …")
        extract_l33_features(args, MSMARCO_ID, MSMARCO_LATIM_CACHE,
                              MSMARCO_L33_CACHE, ms_queries, args.limit)

        print(f"\n[Extract] DL-19 layer {TARGET_LAYER} …")
        extract_l33_features(args, DL19_ID, DL19_LATIM_CACHE,
                              DL19_L33_CACHE, dl19_queries, limit=None)

        if args.extract_only:
            print("\nExtraction done. Run --eval-only to cross-validate.")
            return
        if args.shard is not None:
            print(f"\nShard {args.shard[0]}/{args.shard[1]} done.")
            return

    # -----------------------------------------------------------------------
    # Phase 2 — CV
    # -----------------------------------------------------------------------
    config33 = l33_config(args.max_length)

    print(f"\n[CV] Layer {TARGET_LAYER} — MS MARCO …")
    ms_eval33,  ms_train33  = _load_features_msmarco_l33(config33, ms_qrels, args.limit)
    print(f"  {len(ms_eval33)} queries loaded.")
    cv_ms33 = run_cv(ms_train33, ms_eval33, TARGET_LAYER, args)
    ms33_metrics = cv_to_msmarco_metrics(cv_ms33, ms_qrels)

    print(f"\n[CV] Layer {TARGET_LAYER} — DL-19 …")
    dl19_eval33, dl19_train33 = _load_features_dl19_l33(config33, dl19_qrels)
    print(f"  {len(dl19_eval33)} queries loaded.")
    cv_dl19_33 = run_cv(dl19_train33, dl19_eval33, TARGET_LAYER, args)
    dl19_33_metrics = cv_to_dl19_metrics(cv_dl19_33, dl19_qrels)

    print("\n[CV] Layer 7 MRR@100 — MS MARCO (existing cache) …")
    ms_eval7, ms_train7 = _load_features_msmarco_l7(ms_qrels, args.limit)
    print(f"  {len(ms_eval7)} queries loaded.")
    cv_ms7 = run_cv(ms_train7, ms_eval7, 7, args)
    ms7_metrics = cv_to_msmarco_metrics(cv_ms7, ms_qrels)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print(f"\n{'='*62}")
    print(f"  {'System':<32} {'DL19 NDCG@10':>13} {'MS MRR@10':>10} {'MS MRR@100':>11}")
    print(f"  {'-'*60}")
    print(f"  {'Probe layer 7':<32} {'(see dl19 cv)':>13} {ms7_metrics['mrr10']:>10.4f} {ms7_metrics['mrr100']:>11.4f}")
    print(f"  {'Probe layer 33':<32} {dl19_33_metrics['ndcg10']:>13.4f} {ms33_metrics['mrr10']:>10.4f} {ms33_metrics['mrr100']:>11.4f}")
    print(f"  {'Anserini BM25 (ref)':<32} {'~0.506':>13} {'~0.214':>10} {'~0.224':>11}")
    print(f"{'='*62}\n")

    out = {
        "layer_33": {
            "msmarco": ms33_metrics,
            "dl19":    dl19_33_metrics,
        },
        "layer_7_mrr100_rerun": {
            "msmarco": ms7_metrics,
        },
    }
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Saved → {RESULTS_FILE}")


if __name__ == "__main__":
    main()

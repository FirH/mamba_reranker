"""Linear-probe diagnostic on MS MARCO passage dev/small — DL-19 adjudication (spec §4c).

MS MARCO is the standing adjudicator: a DL-19 probe result is validity-pending until MS MARCO
agrees (spec §4c/§5). This driver mirrors ``run_probe_dl19.py`` exactly — same frozen
backbone, same post-norm doc-span features at layers {7,16,31,40}, same nested-CV protocol
(λ chosen on inner-held-out pairwise loss, review C1) — but on MS MARCO's **binary** qrels with
**MRR@10** as the primary metric (NDCG@10 reported alongside).

The DL-19 run returned H1 at every layer, which CLOSES the adjudication gate (the gate opens
only for an H3/intermediate DL-19 result that would weaken the headline negative). This driver
is provided for completeness and can be run on demand; it does not change the DL-19 verdict.

Pipeline (identical shape to ``run_probe_dl19.py``):
  1. Extract + cache post-norm features over each query's BM25 pool → ``cache/probe_features/
     msmarco/{qid}.npz`` (config-keyed, review C4). Reuses the LaTIM capture path only.
  2. Per-layer 5-fold query-level nested CV. Train on **judged-relevant vs non-relevant** pairs
     (binary qrels); held-out MRR@10/NDCG@10 over the full BM25 pool.
  3. Map held-out MRR@10 (+ loss gap) to the §5 adjudication outcome with floors attached.

Usage::
    python scripts/run_probe_msmarco.py --limit 100                       # extract + CV + report
    python scripts/run_probe_msmarco.py --extract-only --limit 100 --shard 0 2
    python scripts/run_probe_msmarco.py --extract-only --limit 100 --shard 1 2
    python scripts/run_probe_msmarco.py --eval-only --limit 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import L2_GRID, CVResult, cross_validate
from probe.features import (
    EXTRACTION_LAYERS,
    default_config,
    extract_query_features,
    feature_cache_path,
    load_query_features,
    save_query_features,
)
from probe.linear_probe import QueryData
from scripts.run_latim_msmarco import (
    CACHE_DIR,
    DATASET_ID,
    MODEL_NAME,
    mean,
    per_query_mrr10,
    per_query_ndcg10,
)

PROBE_FEATURE_CACHE = Path("cache/probe_features/msmarco")
RESULTS_FILE = Path("results/probe_msmarco.json")

N_FOLDS = 5
INNER_FOLDS = 4

# Reference floors (spec §4d), committed before running — never edited post-hoc. MS MARCO's
# primary metric is MRR@10, so floors are in MRR@10.
BM25_MRR10 = 0.184           # Anserini BM25, MS MARCO dev (Nogueira & Cho 2019)
LATIM_BEST_MRR10 = 0.020     # LaTIM best layer (33) on MS MARCO 100q (ch6_latim_msmarco_results)
FLOORS = {"bm25_mrr10": BM25_MRR10, "latim_best_mrr10": LATIM_BEST_MRR10}

SCOPE_LIMIT = (
    "Claim earned (H1 outcome): relevance is 'not linearly accessible from the frozen "
    "post-norm document-span pooled state at layers {7,16,31,40}' — NOT 'absent in any form'. "
    "Scoped to mamba-370m-hf, frozen, {query} <eos> {document}, doc-span mean, pairwise loss, "
    "query-level held-out splits. No FFN claim."
)

# §5 adjudication thresholds (on MRR@10) — fixed here, NOT after seeing results.
H1_MRR_CEILING = LATIM_BEST_MRR10 + 1e-3   # at/below LaTIM's 0.020 ⇒ "no better than LaTIM"
H3_MRR_FLOOR = 0.12                         # approaching BM25 ≈0.184 ⇒ H3
OVERFIT_LOSS_GAP = 0.15
OVERFIT_TRAIN_LOSS = 0.35


def probe_verdict_msmarco(heldout_mrr: float, train_loss: float, heldout_loss: float) -> str:
    """Map (held-out MRR@10, loss gap) to the §5 adjudication outcome (analogue of DL-19)."""
    loss_gap = heldout_loss - train_loss
    if heldout_mrr <= H1_MRR_CEILING:
        if loss_gap > OVERFIT_LOSS_GAP and train_loss < OVERFIT_TRAIN_LOSS:
            return (
                "OVERFITTING / inconclusive (§5 row 4): low train loss but a large held-out "
                "loss gap with floor-level held-out MRR@10 — memorization, NOT H3."
            )
        return (
            "H1 — not linearly present (§5 row 2): a learned linear readout also fails on "
            "MS MARCO (held-out MRR@10 ≤ LaTIM 0.020). AGREES with the DL-19 H1 verdict."
        )
    if heldout_mrr >= H3_MRR_FLOOR:
        return (
            "H3 — present-but-readable (§5 row 1): held-out MRR@10 approaches BM25 ≈0.184. "
            "DISAGREES with the DL-19 H1 verdict — DL-19 result would be validity-pending."
        )
    return (
        "PARTIAL linear signal (§5 row 3): held-out MRR@10 above LaTIM 0.020 but well below "
        "BM25 ≈0.184. Quantify the gap; reconcile with the DL-19 outcome."
    )


def summarize_layer(cv: CVResult, qrels: dict) -> dict:
    """Per-layer report block (MRR@10 primary + NDCG@10), floors attached (spec §4d)."""
    per_fold_mrr: list[float] = []
    per_query_mrr: dict[str, float] = {}
    per_query_ndcg: dict[str, float] = {}
    for fold in cv.folds:
        run = fold.heldout_scores
        qrels_fold = {q: qrels[q] for q in run if q in qrels}
        mrr = per_query_mrr10(run, qrels_fold)
        ndcg = per_query_ndcg10(run, qrels_fold)
        per_query_mrr.update(mrr)
        per_query_ndcg.update(ndcg)
        per_fold_mrr.append(mean(mrr))

    heldout_mrr = float(np.mean(list(per_query_mrr.values()))) if per_query_mrr else 0.0
    heldout_ndcg = float(np.mean(list(per_query_ndcg.values()))) if per_query_ndcg else 0.0
    fold_std = float(np.std(per_fold_mrr)) if per_fold_mrr else 0.0
    train_loss = float(np.nanmean([f.train_loss for f in cv.folds]))
    heldout_loss = float(np.nanmean([f.heldout_loss for f in cv.folds]))

    straddles = any(f <= H1_MRR_CEILING for f in per_fold_mrr) and any(
        f >= H3_MRR_FLOOR for f in per_fold_mrr
    )
    verdict = probe_verdict_msmarco(heldout_mrr, train_loss, heldout_loss)
    if straddles:
        verdict = (
            "UNDERPOWERED / inconclusive (§5 last row): held-out folds straddle the floor and "
            "the signal region. " + verdict
        )

    return {
        "layer": cv.layer,
        "heldout_mrr10_mean": heldout_mrr,
        "heldout_ndcg10_mean": heldout_ndcg,
        "heldout_mrr10_fold_std": fold_std,
        "per_fold_mrr10": per_fold_mrr,
        "per_fold_l2": [f.l2_selected for f in cv.folds],
        "train_pairwise_loss_mean": train_loss,
        "heldout_pairwise_loss_mean": heldout_loss,
        "loss_gap": heldout_loss - train_loss,
        "underpowered": straddles,
        "verdict": verdict,
        "floors": FLOORS,
    }


def build_report(cv_by_layer: dict[int, CVResult], qrels: dict, config: dict) -> dict:
    """Assemble the report dict for ``results/probe_msmarco.json``."""
    layers_report = {str(ell): summarize_layer(cv, qrels) for ell, cv in cv_by_layer.items()}
    agrees_h1 = all(blk["verdict"].startswith("H1") for blk in layers_report.values())
    return {
        "dataset": DATASET_ID,
        "system": "linear_probe",
        "config": config,
        "floors": FLOORS,
        "scope_limit": SCOPE_LIMIT,
        "layers": layers_report,
        "agrees_with_dl19_h1": agrees_h1,
    }


# ---------------------------------------------------------------------------
# Data loading (MS MARCO: binary qrels, BM25 pool from the cache file order)
# ---------------------------------------------------------------------------


def load_msmarco_eval_data():
    """Load MS MARCO dev queries + binary qrels (mirrors run_latim_msmarco main)."""
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)
    return dataset, queries, qrels


# ---------------------------------------------------------------------------
# Phase 1 — feature extraction (model loaded).
# ---------------------------------------------------------------------------


def _fetch_candidates(qid: str, docstore, top_k_docs: int) -> list[tuple[str, str]]:
    cache_data = np.load(CACHE_DIR / f"{qid}.npz", allow_pickle=True)
    doc_ids = [str(d) for d in cache_data["doc_ids"]][:top_k_docs]
    cands: list[tuple[str, str]] = []
    for doc_id in doc_ids:
        try:
            cands.append((doc_id, docstore.get(doc_id).text))
        except KeyError:
            pass
    return cands


def extract_features(args, queries, config) -> None:
    """Extract + cache post-norm features for the assigned queries (resumable, sharded)."""
    import torch
    from transformers import AutoTokenizer, MambaForCausalLM

    from probe.linear_probe import freeze_backbone

    shard = tuple(args.shard) if args.shard is not None else None
    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not cache_files:
        raise FileNotFoundError(f"No candidate cache in {CACHE_DIR}. Build the MS MARCO cache first.")
    if args.limit is not None:
        cache_files = cache_files[: args.limit]
    if shard is not None:
        idx, total = shard
        cache_files = [f for i, f in enumerate(cache_files) if i % total == idx]
        print(f"Shard {idx}/{total}: {len(cache_files)} queries assigned.")

    if args.device == "auto":
        if shard is not None and torch.cuda.is_available():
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
    freeze_backbone(model)  # spec §3.1
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Opening docstore …")
    import ir_datasets

    docstore = ir_datasets.load(DATASET_ID).docs_store()

    PROBE_FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    for cache_path in cache_files:
        qid = cache_path.stem
        out_path = feature_cache_path(PROBE_FEATURE_CACHE, qid)
        if not args.reset and load_query_features(out_path, config) is not None:
            continue
        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue
        candidates = _fetch_candidates(qid, docstore, args.top_k_docs)
        if not candidates:
            print(f"  [SKIP] {qid}: no docs fetched.")
            continue
        print(f"  Extracting qid={qid} ({len(candidates)} docs) …", flush=True)
        doc_ids, feats = extract_query_features(
            model, tokenizer, query_text, candidates, EXTRACTION_LAYERS,
            max_length=args.max_length, device=device,
        )
        save_query_features(out_path, doc_ids, feats, config)


# ---------------------------------------------------------------------------
# Phase 2 — CV + report (no model).
# ---------------------------------------------------------------------------


def build_query_data(
    qrels: dict, config, limit: int | None
) -> tuple[dict[int, dict[str, QueryData]], dict[int, dict[str, QueryData]]]:
    """Per-layer eval + train query maps from the cached features (MS MARCO binary qrels).

    **MS MARCO differs from DL-19.** MS MARCO dev qrels are positive-only (they mark the
    relevant passage(s); there are no judged-negatives). So pairs cannot be drawn from judged
    docs alone — that yields all-positive labels and zero contrast. The standard MS MARCO
    convention applies instead: relevant docs (qrels, rel≥1) are positives and **the rest of
    the BM25 pool (unjudged) are negatives** (spec §4b "binary for MS MARCO"). This matches how
    MRR@10 is scored (pytrec_eval treats unjudged as non-relevant), so train and eval share the
    same binary labelling over the full pool. A query with no relevant doc *in its pool* has no
    positive → no pair → it is excluded from training (held-out MRR@10 for it is simply 0).
    """
    eval_by_layer: dict[int, dict[str, QueryData]] = {ell: {} for ell in config.layers}
    train_by_layer: dict[int, dict[str, QueryData]] = {ell: {} for ell in config.layers}

    paths = sorted(PROBE_FEATURE_CACHE.glob("*.npz"))
    if limit is not None:
        paths = paths[:limit]
    for path in paths:
        qid = path.stem
        loaded = load_query_features(path, config)
        if loaded is None:
            print(f"  [SKIP] {qid}: cache missing/stale for current config.")
            continue
        doc_ids, feats = loaded
        # Binary: 1 if relevant in qrels, else 0 (unjudged pool docs are the negatives).
        labels = np.array(
            [1 if qrels.get(qid, {}).get(d, 0) >= 1 else 0 for d in doc_ids], dtype=int
        )
        has_positive = bool(labels.any())  # relevant doc present in this BM25 pool
        for ell in config.layers:
            X = feats[ell]
            eval_by_layer[ell][qid] = QueryData(qid, list(doc_ids), X, labels)
            if has_positive:  # need ≥1 positive for relevant-vs-pool pairs
                train_by_layer[ell][qid] = QueryData(qid, list(doc_ids), X, labels)
    return eval_by_layer, train_by_layer


def evaluate(args, qrels: dict, config) -> dict:
    """Run per-layer nested CV on MS MARCO and write the report."""
    eval_by_layer, train_by_layer = build_query_data(qrels, config, args.limit)
    n_queries = len(eval_by_layer[config.layers[0]])
    if n_queries < args.n_folds:
        raise ValueError(
            f"Only {n_queries} queries with cached features; need ≥ {args.n_folds} for CV. "
            "Run extraction first (or lower --n-folds)."
        )

    cfg_record = {
        "layers": list(config.layers),
        "n_folds": args.n_folds,
        "inner_folds": INNER_FOLDS,
        "l2_grid": list(L2_GRID),
        "lr": args.lr,
        "epochs": args.epochs,
        "seed": args.seed,
        "top_k_docs": args.top_k_docs,
        "format": "{query} <eos> {document}",
        "pooling": config.pooling,
        "post_norm": config.post_norm,
        "max_length": config.max_length,
        "n_queries": n_queries,
    }

    # Probe training is the heavy step on MS MARCO (full 1000-doc pools); run it on GPU when
    # available. No model is loaded in this phase, so the GPU is free for the probe tensors.
    import torch

    if args.device == "auto":
        cv_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        cv_device = args.device
    print(f"\n{'='*68}\n  Linear probe diagnostic — MS MARCO dev (N={n_queries})\n{'='*68}")
    print(f"  Floors:  LaTIM best MRR@10 = {LATIM_BEST_MRR10:.4f}   BM25 ≈ {BM25_MRR10:.3f}"
          f"   (probe training on {cv_device})\n")

    cv_by_layer: dict[int, CVResult] = {}
    for ell in config.layers:
        print(f"  Cross-validating layer {ell} …", flush=True)
        cv_by_layer[ell] = cross_validate(
            train_by_layer[ell], ell, eval_queries=eval_by_layer[ell],
            n_folds=args.n_folds, inner_folds=INNER_FOLDS,
            lr=args.lr, epochs=args.epochs, seed=args.seed, device=cv_device,
        )

    report = build_report(cv_by_layer, qrels, cfg_record)

    print(f"\n  {'Layer':>5}  {'held-out MRR@10':>16}  {'NDCG@10':>9}  {'fold σ':>8}  {'loss gap':>9}")
    print(f"  {'-'*54}")
    for ell in config.layers:
        b = report["layers"][str(ell)]
        print(f"  {ell:>5}  {b['heldout_mrr10_mean']:>16.4f}  {b['heldout_ndcg10_mean']:>9.4f}  "
              f"{b['heldout_mrr10_fold_std']:>8.4f}  {b['loss_gap']:>9.4f}")
    print()
    for ell in config.layers:
        print(f"  Layer {ell}: {report['layers'][str(ell)]['verdict']}")
    print(f"\n  Adjudication: {'AGREES with DL-19 H1' if report['agrees_with_dl19_h1'] else 'DISAGREES with DL-19 — DL-19 validity-pending'}.")
    print(f"\n  Scope: {SCOPE_LIMIT}\n{'='*68}\n")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract-only", action="store_true", help="Phase 1 only (load model).")
    p.add_argument("--eval-only", action="store_true", help="Phase 2 only (no model).")
    p.add_argument("--limit", type=int, default=100,
                   help="Number of queries (spec §4c MS MARCO = 100).")
    p.add_argument("--top-k-docs", type=int, default=1000,
                   help="Reranking window: top-K BM25 candidates per query.")
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--reset", action="store_true", help="Ignore cached features and re-extract.")
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"),
                   help="Extract shard INDEX of TOTAL (0-based). Per-query npz; no merge needed.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = default_config(max_length=args.max_length, model_name=MODEL_NAME)

    print("Loading ir_datasets …")
    _, queries, qrels = load_msmarco_eval_data()

    if not args.eval_only:
        extract_features(args, queries, config)
        if args.shard is not None:
            print(f"\nShard {args.shard[0]}/{args.shard[1]} extraction done. "
                  f"Run --eval-only after all shards complete.")
            return
    if args.extract_only:
        print("Extraction done (--extract-only). Run --eval-only to cross-validate.")
        return

    evaluate(args, qrels, config)


if __name__ == "__main__":
    main()

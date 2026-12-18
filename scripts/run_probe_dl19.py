"""Linear-probe diagnostic on TREC DL-19 (docs/spec_lienar_probe_diagnostic.md).

Trains the smallest possible object — one ``Linear(d_model, 1)`` with the Mamba backbone
**frozen** — to decide whether query-document relevance is *linearly accessible* from the
frozen post-norm document-span pooled state (H3) or not (H1). This crosses the training-free
boundary once, by design (spec §0); it is NOT a reranker.

Pipeline (plan §7 step 3):
  1. **Extract** the post-norm doc-span features ``h_ℓ`` for layers {7,16,31,40} over each
     query's full BM25 pool, cache to ``cache/probe_features/dl19/{qid}.npz`` (config-keyed,
     review C4). Reuses the LaTIM capture path only (NOT ``latim_layer_scores``; plan §0.1).
  2. **Cross-validate** per layer: 5-fold leave-N-queries-out at the query level. λ chosen by
     nested CV on inner-held-out pairwise **loss** (review C1). The probe **trains on judged
     docs** (pairs drawn from qrels, spec §4b) but held-out **NDCG@10 is scored over the full
     BM25 pool** so the number is comparable to LaTIM's 0.0882.
  3. **Map** each layer's held-out NDCG@10 (+ the train/held-out loss gap) to the §5 verdict
     table, every scalar carrying its reference floors (spec §4d), and write
     ``results/probe_dl19_cv.json`` with the §6 scope limit verbatim.

Usage::
    python scripts/run_probe_dl19.py                       # extract (if needed) + CV + report
    python scripts/run_probe_dl19.py --extract-only        # phase 1 only (model loaded)
    python scripts/run_probe_dl19.py --eval-only           # phase 2 only (no model)
    python scripts/run_probe_dl19.py --limit 5 --max-docs 100   # fast smoke

    # Two-GPU sharded extraction (per-query npz files; no merge needed, then --eval-only):
    python scripts/run_probe_dl19.py --extract-only --shard 0 2
    python scripts/run_probe_dl19.py --extract-only --shard 1 2
    python scripts/run_probe_dl19.py --eval-only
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
from scripts.run_latim_dl19 import (
    CACHE_DIR,
    DATASET_ID,
    MODEL_NAME,
    load_dl19_eval_data,
    mean,
    per_query_ndcg10,
)

PROBE_FEATURE_CACHE = Path("cache/probe_features/dl19")
RESULTS_FILE = Path("results/probe_dl19_cv.json")

N_FOLDS = 5
INNER_FOLDS = 4

# Reference floors (spec §4d), committed before running — never edited post-hoc.
DOC_ID_RANDOM_NDCG10 = 0.0704   # the floor to beat (NOT BM25)
BM25_NDCG10 = 0.506             # Anserini BM25, literature
LATIM_L7_NDCG10 = 0.0882        # LaTIM fixed-aggregator number at ℓ=7
FLOORS = {
    "doc_id_random_ndcg10": DOC_ID_RANDOM_NDCG10,
    "bm25_ndcg10": BM25_NDCG10,
    "latim_l7_ndcg10": LATIM_L7_NDCG10,
}

# §6 scope-limit sentence — printed/stored verbatim (do not inflate beyond this).
SCOPE_LIMIT = (
    "Claim earned (H1 outcome): relevance is 'not linearly accessible from the frozen "
    "post-norm document-span pooled state at layers {7,16,31,40}' — NOT 'absent in any form' "
    "(a strictly-linear probe cannot distinguish absent from nonlinearly-entangled). Scoped to "
    "mamba-370m-hf, frozen, {query} <eos> {document}, doc-span mean, pairwise loss, query-level "
    "held-out splits. No FFN claim."
)

# ---------------------------------------------------------------------------
# §5 verdict thresholds — fixed here, NOT after seeing results (mirrors run_attonly_dl19).
# ---------------------------------------------------------------------------
H1_NDCG_CEILING = LATIM_L7_NDCG10 + 1e-3   # at/below LaTIM's 0.0882 ⇒ "no better than LaTIM"
H3_NDCG_FLOOR = 0.40                        # "approaching ≈0.506 region" ⇒ H3
OVERFIT_LOSS_GAP = 0.15                     # held-out minus train pairwise loss (log space)
OVERFIT_TRAIN_LOSS = 0.35                   # "low" train loss (chance pairwise loss = ln2≈0.693)


def probe_verdict(heldout_ndcg: float, train_loss: float, heldout_loss: float) -> str:
    """Map (held-out NDCG@10, train/held-out loss gap) to the §5 pre-registered outcome.

    Order matters: a floor-level held-out NDCG@10 is split into genuine H1 (the learned linear
    readout also fails — no train/held-out loss gap) vs overfitting/inconclusive (low train
    loss but a large held-out loss gap — review C1, §5 row 4). DL-19↔MS MARCO adjudication is
    handled by the MS MARCO driver (plan step 4); here a non-H1 verdict is validity-pending.
    """
    loss_gap = heldout_loss - train_loss
    if heldout_ndcg <= H1_NDCG_CEILING:
        if loss_gap > OVERFIT_LOSS_GAP and train_loss < OVERFIT_TRAIN_LOSS:
            return (
                "OVERFITTING / inconclusive (§5 row 4): low train loss but a large held-out "
                "loss gap with floor-level held-out NDCG@10 — 43-query memorization, NOT H3. "
                "Report as inconclusive."
            )
        return (
            "H1 — not linearly present (§5 row 2): a LEARNED linear readout also fails "
            "(held-out NDCG@10 ≤ LaTIM 0.0882, no train/held-out loss gap). Hardens the "
            "negative into a representational claim. MS MARCO adjudication pending."
        )
    if heldout_ndcg >= H3_NDCG_FLOOR:
        return (
            "H3 — present-but-readable (§5 row 1): held-out NDCG@10 approaches BM25 and is "
            "clearly above LaTIM 0.0882 — signal WAS linearly in the frozen state; the fixed "
            "aggregator was the wrong readout. WEAKENS the headline negative. MS MARCO must agree."
        )
    return (
        "PARTIAL linear signal (§5 row 3): held-out NDCG@10 clearly above LaTIM 0.0882 but well "
        "below BM25 — more than the fixed aggregator extracted, less than competitive. Quantify "
        "the gap. MS MARCO adjudication pending."
    )


# ---------------------------------------------------------------------------
# Per-layer fold summary (NDCG@10 on the OUTER held-out fold only — review C1).
# ---------------------------------------------------------------------------


def summarize_layer(cv: CVResult, qrels: dict) -> dict:
    """Turn one layer's :class:`CVResult` into a report block, floors attached (spec §4d).

    NDCG@10 is computed only from each fold's held-out scores (outer fold; review C1). Reports
    per-fold NDCG@10, the cross-fold mean ± std (spec §4c spread), the train/held-out pairwise
    **loss** gap (overfit signal), the §5 verdict, and an underpowered flag when folds straddle
    the LaTIM line so the mean's conclusion is unstable (§5 last row).
    """
    per_fold_ndcg: list[float] = []
    per_query_ndcg: dict[str, float] = {}
    for fold in cv.folds:
        run = fold.heldout_scores
        qrels_fold = {q: qrels[q] for q in run if q in qrels}
        pq = per_query_ndcg10(run, qrels_fold)
        per_query_ndcg.update(pq)
        per_fold_ndcg.append(mean(pq))

    heldout_mean = float(np.mean(list(per_query_ndcg.values()))) if per_query_ndcg else 0.0
    fold_std = float(np.std(per_fold_ndcg)) if per_fold_ndcg else 0.0
    train_loss = float(np.nanmean([f.train_loss for f in cv.folds]))
    heldout_loss = float(np.nanmean([f.heldout_loss for f in cv.folds]))

    # §5 last row: folds straddle floor and signal ⇒ the mean's sign of conclusion is unstable.
    straddles = any(f <= H1_NDCG_CEILING for f in per_fold_ndcg) and any(
        f >= H3_NDCG_FLOOR for f in per_fold_ndcg
    )

    verdict = probe_verdict(heldout_mean, train_loss, heldout_loss)
    if straddles:
        verdict = (
            "UNDERPOWERED / inconclusive (§5 last row): held-out folds straddle the floor and "
            "the signal region — 43 queries too few for a stable linear-accessibility verdict. "
            + verdict
        )

    return {
        "layer": cv.layer,
        "heldout_ndcg10_mean": heldout_mean,
        "heldout_ndcg10_fold_std": fold_std,
        "per_fold_ndcg10": per_fold_ndcg,
        "per_fold_l2": [f.l2_selected for f in cv.folds],
        "train_pairwise_loss_mean": train_loss,
        "heldout_pairwise_loss_mean": heldout_loss,
        "loss_gap": heldout_loss - train_loss,
        "underpowered": straddles,
        "verdict": verdict,
        "floors": FLOORS,  # every emitted scalar carries its floors (test_reference_floors_attached)
    }


def build_report(cv_by_layer: dict[int, CVResult], qrels: dict, config: dict) -> dict:
    """Assemble the full report dict for ``results/probe_dl19_cv.json``."""
    layers_report = {str(ell): summarize_layer(cv, qrels) for ell, cv in cv_by_layer.items()}
    msmarco_gate_open = any(
        not blk["verdict"].startswith("H1") for blk in layers_report.values()
    )
    return {
        "dataset": DATASET_ID,
        "system": "linear_probe",
        "config": config,
        "floors": FLOORS,
        "scope_limit": SCOPE_LIMIT,
        "layers": layers_report,
        "msmarco_gate_open": msmarco_gate_open,
    }


# ---------------------------------------------------------------------------
# Phase 1 — feature extraction (model loaded).
# ---------------------------------------------------------------------------


def _fetch_candidates(qid: str, docstore, max_docs: int | None) -> list[tuple[str, str]]:
    cache_data = np.load(CACHE_DIR / f"{qid}.npz", allow_pickle=True)
    doc_ids = [str(d) for d in cache_data["doc_ids"]]
    if max_docs is not None:
        doc_ids = doc_ids[:max_docs]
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
        raise FileNotFoundError(f"No candidate cache in {CACHE_DIR}. Build the DL-19 cache first.")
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
    freeze_backbone(model)  # spec §3.1 — belt-and-braces (extraction is inference_mode anyway)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Opening docstore …")
    import ir_datasets

    docstore = ir_datasets.load(DATASET_ID).docs_store()

    PROBE_FEATURE_CACHE.mkdir(parents=True, exist_ok=True)
    for cache_path in cache_files:
        qid = cache_path.stem
        out_path = feature_cache_path(PROBE_FEATURE_CACHE, qid)
        if not args.reset and load_query_features(out_path, config) is not None:
            continue  # already extracted with the current config (review C4)
        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue
        candidates = _fetch_candidates(qid, docstore, args.max_docs)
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
    qrels: dict, config
) -> tuple[dict[int, dict[str, QueryData]], dict[int, dict[str, QueryData]]]:
    """Load cached features and build per-layer eval (full pool) + train (judged) query maps."""
    eval_by_layer: dict[int, dict[str, QueryData]] = {ell: {} for ell in config.layers}
    train_by_layer: dict[int, dict[str, QueryData]] = {ell: {} for ell in config.layers}

    for path in sorted(PROBE_FEATURE_CACHE.glob("*.npz")):
        qid = path.stem
        loaded = load_query_features(path, config)
        if loaded is None:
            print(f"  [SKIP] {qid}: cache missing/stale for current config.")
            continue
        doc_ids, feats = loaded
        labels = np.array([qrels.get(qid, {}).get(d, 0) for d in doc_ids], dtype=int)
        judged = np.array([d in qrels.get(qid, {}) for d in doc_ids], dtype=bool)
        for ell in config.layers:
            X = feats[ell]
            eval_by_layer[ell][qid] = QueryData(qid, list(doc_ids), X, labels)
            if judged.any():
                jids = [d for d, m in zip(doc_ids, judged) if m]
                train_by_layer[ell][qid] = QueryData(qid, jids, X[judged], labels[judged])
    return eval_by_layer, train_by_layer


def dump_folds(args, qrels: dict, config) -> None:
    """Persist the actual fold→qid map the run uses (additive; `--dump-folds`, plan A.1).

    Uses the **exact same** splitter/seed `cross_validate` consumes: `query_level_folds` over
    the training-query order from :func:`build_query_data` (so fold index *i* here lines up with
    `per_fold_ndcg10[i]` in `results/probe_dl19_cv.json`). No model, no training. Writes
    `results/probe_dl19_folds.json`; does not alter any existing output.
    """
    from probe.cv import query_level_folds

    _, train_by_layer = build_query_data(qrels, config)
    qids = list(train_by_layer[config.layers[0]].keys())  # exactly what cross_validate consumes
    folds = query_level_folds(qids, args.n_folds, seed=args.seed)
    fold_map = {str(i): list(test) for i, (_train, test) in enumerate(folds)}

    out = Path("results/probe_dl19_folds.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(
            {"seed": args.seed, "n_folds": args.n_folds, "qids_order": qids, "folds": fold_map},
            fh, indent=2,
        )
    print(f"Wrote {out}  (seed={args.seed}, n_folds={args.n_folds}, {len(qids)} queries)")


def evaluate(args, qrels: dict, config) -> dict:
    """Run per-layer nested CV and write the report."""
    eval_by_layer, train_by_layer = build_query_data(qrels, config)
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
        "format": "{query} <eos> {document}",
        "pooling": config.pooling,
        "post_norm": config.post_norm,
        "max_length": config.max_length,
        "n_queries": n_queries,
    }

    print(f"\n{'='*68}\n  Linear probe diagnostic — TREC DL-19 (N={n_queries})\n{'='*68}")
    print(f"  Floors:  doc-id-random NDCG@10 = {DOC_ID_RANDOM_NDCG10:.4f}   "
          f"LaTIM ℓ7 = {LATIM_L7_NDCG10:.4f}   BM25 ≈ {BM25_NDCG10:.3f}\n")

    cv_by_layer: dict[int, CVResult] = {}
    for ell in config.layers:
        print(f"  Cross-validating layer {ell} …", flush=True)
        cv_by_layer[ell] = cross_validate(
            train_by_layer[ell], ell, eval_queries=eval_by_layer[ell],
            n_folds=args.n_folds, inner_folds=INNER_FOLDS,
            lr=args.lr, epochs=args.epochs, seed=args.seed,
        )

    report = build_report(cv_by_layer, qrels, cfg_record)

    print(f"\n  {'Layer':>5}  {'held-out NDCG@10':>18}  {'fold σ':>8}  "
          f"{'loss gap':>9}")
    print(f"  {'-'*46}")
    for ell in config.layers:
        blk = report["layers"][str(ell)]
        print(f"  {ell:>5}  {blk['heldout_ndcg10_mean']:>18.4f}  "
              f"{blk['heldout_ndcg10_fold_std']:>8.4f}  {blk['loss_gap']:>9.4f}")
    print()
    for ell in config.layers:
        print(f"  Layer {ell}: {report['layers'][str(ell)]['verdict']}")
    print(f"\n  MS MARCO gate: {'OPEN' if report['msmarco_gate_open'] else 'CLOSED'} "
          f"(open ⇒ at least one layer is non-H1 ⇒ run scripts/run_probe_msmarco.py).")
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
    p.add_argument("--dump-folds", action="store_true",
                   help="Write results/probe_dl19_folds.json (fold→qid map) and exit. "
                        "Additive; no model, no training, no effect on other outputs.")
    p.add_argument("--limit", type=int, default=None, help="Cap number of queries (debug).")
    p.add_argument("--max-docs", type=int, default=None,
                   help="Cap docs/query during extraction (debug; default = full BM25 pool).")
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--reset", action="store_true", help="Ignore cached features and re-extract.")
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"),
                   help="Extract shard INDEX of TOTAL (0-based). Per-query npz; no merge needed. "
                        "With --device auto, shard INDEX maps to cuda:INDEX.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = default_config(max_length=args.max_length, model_name=MODEL_NAME)

    print("Loading ir_datasets …")
    _, queries, qrels, _ = load_dl19_eval_data()

    if args.dump_folds:
        dump_folds(args, qrels, config)
        return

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

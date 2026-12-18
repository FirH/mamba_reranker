"""LaTIM per-query token-interaction reranking on TREC DL-19, with hygiene reporting.

Scores all DL-19 queries with the LaTIM (ℓ₂) reranker (real query and null query),
builds the BM25 reference from ir_datasets scoreddocs, then reports NDCG@10 / MRR@10
against BM25, the null-query control (Kendall τ real-vs-null + null/real MRR fraction,
spec §6.2), and — with ``--layer-sweep`` — per-layer NDCG@10 across all 48 layers (§6.4).

Raw per-layer scalars are checkpointed, so the layer sweep and any layer combination
(``--combine mean`` over a pool, or ``--combine single``) are derived from one scoring
pass without re-running the model.

There is **no RRF**: documents are ranked by ``argsort`` of one scalar (spec §3, §7).

Usage::
    python scripts/run_latim_dl19.py --layers 16-32 --combine mean
    python scripts/run_latim_dl19.py --layer-sweep            # per-layer NDCG@10, all layers
    python scripts/run_latim_dl19.py --layers 24 --combine single --document-first
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval
from scipy.stats import kendalltau

from latim.capture import span_indices, tokenize_pair
from latim.rerank import combine_layers, latim_layer_scores

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
CACHE_DIR = Path("cache/trec-dl-19")
RESULTS_FILE = Path("results/latim_dl19.json")
CHECKPOINT_FILE = Path("results/latim_dl19_checkpoint.json")
NULL_TEXT = "N/A"
MODEL_NAME = "state-spaces/mamba-370m-hf"


def _checkpoint_path(shard: tuple[int, int] | None) -> Path:
    if shard is None:
        return CHECKPOINT_FILE
    idx, total = shard
    return CHECKPOINT_FILE.parent / f"{CHECKPOINT_FILE.stem}_s{idx}of{total}.json"


# ---------------------------------------------------------------------------
# Layer-spec parsing
# ---------------------------------------------------------------------------


def load_dl19_eval_data():
    """Load DL-19 queries, qrels, and the BM25 reference run from ir_datasets.

    Returns ``(dataset, queries, qrels, bm25_run)``. The BM25 run scores each query's
    scoreddocs by descending first-stage rank (``len - rank``), matching the reference
    used throughout the Chapter 6 drivers — single source so the floor never drifts (§7).
    """
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    bm25_run: dict[str, dict[str, float]] = {}
    bm25_by_query: dict[str, list[tuple[int, str]]] = {}
    for pos, sd in enumerate(dataset.scoreddocs_iter()):
        bm25_by_query.setdefault(sd.query_id, []).append((pos, sd.doc_id))
    for qid, items in bm25_by_query.items():
        ordered = sorted(items, key=lambda x: x[0])
        bm25_run[qid] = {d: float(len(ordered) - r) for r, (_, d) in enumerate(ordered)}
    return dataset, queries, qrels, bm25_run


def parse_layers(spec: str) -> list[int]:
    """Parse ``"16-32"`` (half-open range) or ``"24"`` or ``"16,20,24"`` into indices."""
    spec = spec.strip()
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi)))
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    return [int(spec)]


# ---------------------------------------------------------------------------
# Per-query metric helpers (pytrec_eval)
# ---------------------------------------------------------------------------


def per_query_ndcg10(run: dict, qrels: dict) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {qid: m["ndcg_cut_10"] for qid, m in ev.evaluate(run).items()}


def per_query_mrr10(run: dict, qrels: dict) -> dict[str, float]:
    binary = {q: {d: int(r >= 1) for d, r in docs.items()} for q, docs in qrels.items()}
    truncated = {
        q: dict(sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))[:10])
        for q, docs in run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


def mean(d: dict[str, float]) -> float:
    vals = list(d.values())
    return sum(vals) / len(vals) if vals else 0.0


# ---------------------------------------------------------------------------
# Scoring: one forward pass per (query, doc) -> per-layer scalars
# ---------------------------------------------------------------------------


@torch.no_grad()
def score_candidates_per_layer(
    model,
    tokenizer,
    query: str,
    candidates: list[tuple[str, str]],
    layers: list[int],
    *,
    cij_method: str,
    block_mode: str,
    topk: int,
    max_length: int,
    document_first: bool,
    device,
    scorer: str = "latim",
) -> dict[str, dict[str, float]]:
    """Return ``{doc_id: {str(layer): score}}`` for one query's candidates.

    ``scorer`` selects ``"latim"`` (default, full contribution path) or ``"attonly"`` (raw
    implicit-attention ablation; see :func:`latim.rerank.latim_layer_scores`).
    """
    out: dict[str, dict[str, float]] = {}
    for doc_id, text in candidates:
        input_ids = tokenize_pair(
            tokenizer, query, text, max_length=max_length, document_first=document_first
        ).to(device)
        spans = span_indices(input_ids, tokenizer.eos_token_id)
        layer_scores = latim_layer_scores(
            model, input_ids, spans, layers,
            cij_method=cij_method, block_mode=block_mode, topk=topk, scorer=scorer,
        )
        out[doc_id] = {str(ell): float(s) for ell, s in layer_scores.items()}
    return out


def build_run_for_layers(
    per_layer: dict[str, dict[str, dict[str, float]]],
    layers: list[int],
    combine: str,
) -> dict[str, dict[str, float]]:
    """Collapse ``{qid: {doc: {layer: score}}}`` to a TREC run by combining ``layers``."""
    run: dict[str, dict[str, float]] = {}
    for qid, docs in per_layer.items():
        run[qid] = {}
        for doc_id, ls in docs.items():
            scores = {int(k): v for k, v in ls.items()}
            run[qid][doc_id] = combine_layers(scores, layers, combine)
    return run


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------


def load_checkpoint(shard: tuple[int, int] | None = None) -> dict:
    path = _checkpoint_path(shard)
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_checkpoint(state: dict, shard: tuple[int, int] | None = None) -> None:
    path = _checkpoint_path(shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state, fh)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="16-32",
                   help='Layers to score/combine, e.g. "16-32" (half-open), "24", "16,20,24".')
    p.add_argument("--combine", default="mean", choices=["mean", "single"])
    p.add_argument("--cij", default="c2", choices=["c2", "c1", "alti"])
    p.add_argument("--block", default="mean",
                   choices=["mean", "sum", "max_mean", "topk_mean"])
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--document-first", action="store_true",
                   help="Use {document} <sep> {query} ordering (input-order test, §6.3).")
    p.add_argument("--layer-sweep", action="store_true",
                   help="Score all 48 layers and report per-layer NDCG@10 (§6.4).")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--limit", type=int, default=None, help="Cap number of queries (debug).")
    p.add_argument("--no-null", action="store_true", help="Skip the null-query control.")
    p.add_argument("--reset", action="store_true", help="Ignore checkpoint and restart.")
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"),
                   help="Process shard INDEX of TOTAL (0-based). Writes to a shard checkpoint. "
                        "With --device auto, shard INDEX maps to cuda:INDEX.")
    p.add_argument("--merge-shards", type=int, metavar="TOTAL",
                   help="Merge TOTAL shard checkpoints and run full evaluation. "
                        "No model is loaded; must run scoring shards first.")
    return p.parse_args()


def _evaluate(
    real: dict,
    null: dict | None,
    qrels: dict,
    bm25_run: dict,
    layers: list[int],
    args,
) -> None:
    """Run evaluation on fully-merged real/null dicts and write RESULTS_FILE."""
    score_null = null is not None
    scored_qids = sorted(set(real) & set(qrels) & set(bm25_run))
    if score_null:
        scored_qids = sorted(set(scored_qids) & set(null))
    if not scored_qids:
        print("No scored queries. Exiting.")
        return
    qrels_eval = {q: qrels[q] for q in scored_qids}
    bm25_eval = {q: bm25_run[q] for q in scored_qids}
    real_eval = {q: real[q] for q in scored_qids}
    N = len(scored_qids)

    results: dict = {
        "dataset": DATASET_ID, "n_queries": N, "system": "latim",
        "config": {
            "layers": layers, "combine": args.combine, "cij": args.cij,
            "block": args.block, "topk": args.topk, "document_first": args.document_first,
        },
    }

    if args.layer_sweep:
        print(f"\n{'='*55}\n  LaTIM layer sweep — TREC DL-19 (N={N})\n{'='*55}")
        bm25_ndcg = mean(per_query_ndcg10(bm25_eval, qrels_eval))
        print(f"  BM25 reference NDCG@10 = {bm25_ndcg:.4f}\n")
        sweep: dict[int, float] = {}
        for ell in layers:
            run = build_run_for_layers(real_eval, [ell], "single")
            sweep[ell] = mean(per_query_ndcg10(run, qrels_eval))
        best = max(sweep, key=sweep.get)
        for ell in layers:
            mark = "  <- best" if ell == best else ""
            print(f"  layer {ell:>2}:  NDCG@10 = {sweep[ell]:.4f}{mark}")
        print(f"\n  Best layer ℓ*={best}  NDCG@10={sweep[best]:.4f}  "
              f"(BM25={bm25_ndcg:.4f})")
        results["bm25_ndcg10"] = bm25_ndcg
        results["layer_sweep_ndcg10"] = {str(k): v for k, v in sweep.items()}
        results["best_layer"] = best
    else:
        real_run = build_run_for_layers(real_eval, layers, args.combine)
        bm25_ndcg_pq = per_query_ndcg10(bm25_eval, qrels_eval)
        real_ndcg_pq = per_query_ndcg10(real_run, qrels_eval)
        bm25_mrr_pq = per_query_mrr10(bm25_eval, qrels_eval)
        real_mrr_pq = per_query_mrr10(real_run, qrels_eval)

        print(f"\n{'='*60}\n  LaTIM ({args.cij}) reranking — TREC DL-19 (N={N})\n{'='*60}")
        print(f"\n  {'System':<30}  {'NDCG@10':>9}  {'MRR@10':>9}")
        print(f"  {'-'*52}")
        print(f"  {'BM25 (first-stage ref)':<30}  "
              f"{mean(bm25_ndcg_pq):>9.4f}  {mean(bm25_mrr_pq):>9.4f}")
        print(f"  {'LaTIM (real query)':<30}  "
              f"{mean(real_ndcg_pq):>9.4f}  {mean(real_mrr_pq):>9.4f}")

        results["scores"] = {
            "BM25": {"NDCG@10": mean(bm25_ndcg_pq), "MRR@10": mean(bm25_mrr_pq)},
            "real": {"NDCG@10": mean(real_ndcg_pq), "MRR@10": mean(real_mrr_pq)},
        }
        results["per_query_ndcg10"] = {"BM25": bm25_ndcg_pq, "real": real_ndcg_pq}

        if score_null:
            null_eval = {q: null[q] for q in scored_qids}
            null_run = build_run_for_layers(null_eval, layers, args.combine)
            null_ndcg_pq = per_query_ndcg10(null_run, qrels_eval)
            null_mrr_pq = per_query_mrr10(null_run, qrels_eval)
            print(f"  {'LaTIM (null=\"' + NULL_TEXT + '\")':<30}  "
                  f"{mean(null_ndcg_pq):>9.4f}  {mean(null_mrr_pq):>9.4f}")

            taus = []
            for qid in scored_qids:
                doc_ids_q = sorted(real_run[qid].keys())
                r = [real_run[qid][d] for d in doc_ids_q]
                nz = [null_run[qid][d] for d in doc_ids_q]
                tau, _ = kendalltau(r, nz)
                if tau == tau:
                    taus.append(float(tau))
            tau_median = float(np.median(taus)) if taus else float("nan")
            null_frac = (mean(null_mrr_pq) / mean(real_mrr_pq)
                         if mean(real_mrr_pq) > 0 else float("nan"))
            print(f"\n  Null-query control (spec §6.2):")
            print(f"    Kendall τ (real vs null)  median={tau_median:.4f}")
            print(f"    Null MRR@10 / Real MRR@10 = {null_frac:.4f}")
            verdict = (
                "query sensitivity RECOVERED (τ materially < prior gate τ≈0.988)"
                if tau_median < 0.9
                else "still document-dominated (τ high) — fall back to layer selection"
            )
            print(f"    Verdict: {verdict}")
            results["scores"]["null"] = {
                "NDCG@10": mean(null_ndcg_pq), "MRR@10": mean(null_mrr_pq)
            }
            results["null_control"] = {"tau_median": tau_median, "null_mrr_frac": null_frac}

    print(f"\n  Note: validity-pending (training-free proxy; confirm on MS MARCO dev "
          f"MRR@10 before claiming). No '+X% over baseline' framing.\n{'='*60}\n")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")


def main() -> None:
    args = parse_args()
    layers = list(range(48)) if args.layer_sweep else parse_layers(args.layers)
    shard = tuple(args.shard) if args.shard is not None else None

    global RESULTS_FILE, CHECKPOINT_FILE
    if args.document_first:
        RESULTS_FILE = Path("results/latim_dl19_docfirst.json")
        CHECKPOINT_FILE = Path("results/latim_dl19_docfirst_checkpoint.json")

    # ---- Load dataset (always needed for evaluation) ----
    print("Loading ir_datasets …")
    dataset, queries, qrels, bm25_run = load_dl19_eval_data()

    # ---- Merge-only mode: no model, just combine shard checkpoints + evaluate ----
    if args.merge_shards is not None:
        total = args.merge_shards
        real: dict = {}
        null: dict = {}
        for idx in range(total):
            state = load_checkpoint(shard=(idx, total))
            real.update(state.get("real", {}))
            null.update(state.get("null", {}))
        n_null = len(null)
        print(f"Merged {len(real)} real / {n_null} null queries from {total} shards.")
        save_checkpoint({"real": real, "null": null}, shard=None)
        _evaluate(real, null if n_null else None, qrels, bm25_run, layers, args)
        return

    # ---- Scoring mode ----
    print("Opening docstore …")
    docstore = dataset.docs_store()

    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not cache_files:
        raise FileNotFoundError(
            f"No cache files in {CACHE_DIR}. Build the DL-19 candidate cache first."
        )
    if args.limit is not None:
        cache_files = cache_files[: args.limit]

    # Shard: interleave queries across shards (idx, idx+total, idx+2*total, ...).
    if shard is not None:
        shard_idx, shard_total = shard
        cache_files = [f for i, f in enumerate(cache_files) if i % shard_total == shard_idx]
        print(f"Shard {shard_idx}/{shard_total}: {len(cache_files)} queries assigned.")
    else:
        print(f"Found {len(cache_files)} cached queries.")

    print("Loading model …")
    from transformers import AutoTokenizer, MambaForCausalLM

    if args.device == "auto":
        if shard is not None and torch.cuda.is_available():
            device = torch.device(f"cuda:{shard[0]}")
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = MambaForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=getattr(torch, args.dtype))
    model.config.use_cache = False
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print(f"Scoring layers {layers[0]}..{layers[-1]} on {device} "
          f"(cij={args.cij}, block={args.block}, combine={args.combine}, "
          f"document_first={args.document_first}).")

    # ---- Scoring loop with checkpointing ----
    score_null = not args.no_null
    state = {} if args.reset else load_checkpoint(shard)
    real = state.get("real", {})
    null_scores: dict[str, dict[str, dict[str, float]]] = state.get("null", {})
    if real:
        print(f"Resuming: {len(real)} queries already scored.")

    for cache_path in cache_files:
        qid = cache_path.stem
        if qid in real and (not score_null or qid in null_scores):
            continue
        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue

        cache_data = np.load(cache_path, allow_pickle=True)
        candidates: list[tuple[str, str]] = []
        for doc_id in (str(d) for d in cache_data["doc_ids"]):
            try:
                candidates.append((doc_id, docstore.get(doc_id).text))
            except KeyError:
                pass
        if not candidates:
            print(f"  [SKIP] {qid}: no docs fetched.")
            continue

        print(f"  Scoring qid={qid} ({len(candidates)} docs) …", flush=True)
        if qid not in real:
            real[qid] = score_candidates_per_layer(
                model, tokenizer, query_text, candidates, layers,
                cij_method=args.cij, block_mode=args.block, topk=args.topk,
                max_length=args.max_length, document_first=args.document_first, device=device,
            )
        if score_null and qid not in null_scores:
            null_scores[qid] = score_candidates_per_layer(
                model, tokenizer, NULL_TEXT, candidates, layers,
                cij_method=args.cij, block_mode=args.block, topk=args.topk,
                max_length=args.max_length, document_first=args.document_first, device=device,
            )
        save_checkpoint({"real": real, "null": null_scores}, shard)

    # ---- Evaluate (single-process or no-shard run only) ----
    if shard is not None:
        print(f"\nShard {shard[0]}/{shard[1]} done. "
              f"Run with --merge-shards {shard[1]} --layer-sweep to evaluate.")
        return
    _evaluate(real, null_scores if score_null else None, qrels, bm25_run, layers, args)


if __name__ == "__main__":
    main()

"""LaTIM per-query token-interaction reranking on MS MARCO passage dev/small.

Mirrors ``run_latim_dl19.py`` but targets the MS MARCO cache
(``cache/msmarco-dev/``, 2000 queries × 1000 BM25 docs each).  Primary
metric is MRR@10 (binary qrels, standard MS MARCO protocol).  Use
``--top-k-docs`` to limit the reranking window (default 1000; 100 is ~10×
faster and standard for training-free rerankers).

Usage::
    # Quick confirmation: 200 queries, top-100 docs, both GPUs
    python scripts/run_latim_msmarco.py --layer-sweep --limit 200 --top-k-docs 100 --shard 0 2
    python scripts/run_latim_msmarco.py --layer-sweep --limit 200 --top-k-docs 100 --shard 1 2
    # then merge:
    python scripts/run_latim_msmarco.py --merge-shards 2 --layer-sweep --limit 200 --top-k-docs 100

    # Single best layer null control:
    python scripts/run_latim_msmarco.py --merge-shards 2 --layers 7 --combine single --limit 200 --top-k-docs 100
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

DATASET_ID = "msmarco-passage/dev/small"
CACHE_DIR = Path("cache/msmarco-dev")
RESULTS_FILE = Path("results/latim_msmarco.json")
CHECKPOINT_FILE = Path("results/latim_msmarco_checkpoint.json")
NULL_TEXT = "N/A"
MODEL_NAME = "state-spaces/mamba-370m-hf"


def _checkpoint_path(shard: tuple[int, int] | None) -> Path:
    if shard is None:
        return CHECKPOINT_FILE
    idx, total = shard
    return CHECKPOINT_FILE.parent / f"latim_msmarco_checkpoint_s{idx}of{total}.json"


# ---------------------------------------------------------------------------
# Layer-spec parsing
# ---------------------------------------------------------------------------


def parse_layers(spec: str) -> list[int]:
    spec = spec.strip()
    if "-" in spec:
        lo, hi = spec.split("-")
        return list(range(int(lo), int(hi)))
    if "," in spec:
        return [int(x) for x in spec.split(",")]
    return [int(spec)]


# ---------------------------------------------------------------------------
# Metric helpers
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
# Scoring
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
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for doc_id, text in candidates:
        input_ids = tokenize_pair(
            tokenizer, query, text, max_length=max_length, document_first=document_first
        ).to(device)
        spans = span_indices(input_ids, tokenizer.eos_token_id)
        layer_scores = latim_layer_scores(
            model, input_ids, spans, layers,
            cij_method=cij_method, block_mode=block_mode, topk=topk,
        )
        out[doc_id] = {str(ell): float(s) for ell, s in layer_scores.items()}
    return out


def build_run_for_layers(
    per_layer: dict[str, dict[str, dict[str, float]]],
    layers: list[int],
    combine: str,
) -> dict[str, dict[str, float]]:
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
# Evaluation
# ---------------------------------------------------------------------------


def _evaluate(
    real: dict,
    null: dict | None,
    qrels: dict,
    bm25_run: dict,
    layers: list[int],
    args,
) -> None:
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
            "block": args.block, "topk": args.topk,
            "top_k_docs": args.top_k_docs, "document_first": args.document_first,
        },
    }

    if args.layer_sweep:
        print(f"\n{'='*55}\n  LaTIM layer sweep — MS MARCO dev (N={N})\n{'='*55}")
        bm25_mrr = mean(per_query_mrr10(bm25_eval, qrels_eval))
        bm25_ndcg = mean(per_query_ndcg10(bm25_eval, qrels_eval))
        print(f"  BM25 reference  MRR@10={bm25_mrr:.4f}  NDCG@10={bm25_ndcg:.4f}\n")
        sweep_mrr: dict[int, float] = {}
        sweep_ndcg: dict[int, float] = {}
        for ell in layers:
            run = build_run_for_layers(real_eval, [ell], "single")
            sweep_mrr[ell] = mean(per_query_mrr10(run, qrels_eval))
            sweep_ndcg[ell] = mean(per_query_ndcg10(run, qrels_eval))
        best = max(sweep_mrr, key=sweep_mrr.get)
        for ell in layers:
            mark = "  <- best" if ell == best else ""
            print(f"  layer {ell:>2}:  MRR@10={sweep_mrr[ell]:.4f}  "
                  f"NDCG@10={sweep_ndcg[ell]:.4f}{mark}")
        print(f"\n  Best layer ℓ*={best}  MRR@10={sweep_mrr[best]:.4f}  "
              f"(BM25 MRR@10={bm25_mrr:.4f})")
        results["bm25"] = {"MRR@10": bm25_mrr, "NDCG@10": bm25_ndcg}
        results["layer_sweep_mrr10"] = {str(k): v for k, v in sweep_mrr.items()}
        results["layer_sweep_ndcg10"] = {str(k): v for k, v in sweep_ndcg.items()}
        results["best_layer"] = best
    else:
        real_run = build_run_for_layers(real_eval, layers, args.combine)
        bm25_ndcg_pq = per_query_ndcg10(bm25_eval, qrels_eval)
        real_ndcg_pq = per_query_ndcg10(real_run, qrels_eval)
        bm25_mrr_pq = per_query_mrr10(bm25_eval, qrels_eval)
        real_mrr_pq = per_query_mrr10(real_run, qrels_eval)

        print(f"\n{'='*60}\n  LaTIM ({args.cij}) — MS MARCO dev (N={N})\n{'='*60}")
        print(f"\n  {'System':<30}  {'MRR@10':>9}  {'NDCG@10':>9}")
        print(f"  {'-'*52}")
        print(f"  {'BM25 (first-stage ref)':<30}  "
              f"{mean(bm25_mrr_pq):>9.4f}  {mean(bm25_ndcg_pq):>9.4f}")
        print(f"  {'LaTIM (real query)':<30}  "
              f"{mean(real_mrr_pq):>9.4f}  {mean(real_ndcg_pq):>9.4f}")

        results["scores"] = {
            "BM25": {"MRR@10": mean(bm25_mrr_pq), "NDCG@10": mean(bm25_ndcg_pq)},
            "real": {"MRR@10": mean(real_mrr_pq), "NDCG@10": mean(real_ndcg_pq)},
        }
        results["per_query"] = {"BM25_mrr10": bm25_mrr_pq, "real_mrr10": real_mrr_pq}

        if score_null:
            null_eval = {q: null[q] for q in scored_qids}
            null_run = build_run_for_layers(null_eval, layers, args.combine)
            null_ndcg_pq = per_query_ndcg10(null_run, qrels_eval)
            null_mrr_pq = per_query_mrr10(null_run, qrels_eval)
            print(f"  {'LaTIM (null=\"' + NULL_TEXT + '\")':<30}  "
                  f"{mean(null_mrr_pq):>9.4f}  {mean(null_ndcg_pq):>9.4f}")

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
            print(f"\n  Null-query control:")
            print(f"    Kendall τ (real vs null)  median={tau_median:.4f}")
            print(f"    Null MRR@10 / Real MRR@10 = {null_frac:.4f}")
            verdict = (
                "query sensitivity RECOVERED (τ materially < prior gate τ≈0.988)"
                if tau_median < 0.9
                else "still document-dominated (τ high)"
            )
            print(f"    Verdict: {verdict}")
            results["scores"]["null"] = {
                "MRR@10": mean(null_mrr_pq), "NDCG@10": mean(null_ndcg_pq)
            }
            results["null_control"] = {"tau_median": tau_median, "null_mrr_frac": null_frac}

    print(f"\n{'='*60}\n")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="16-32")
    p.add_argument("--combine", default="mean", choices=["mean", "single"])
    p.add_argument("--cij", default="c2", choices=["c2", "c1", "alti"])
    p.add_argument("--block", default="mean",
                   choices=["mean", "sum", "max_mean", "topk_mean"])
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--document-first", action="store_true")
    p.add_argument("--layer-sweep", action="store_true",
                   help="Score all 48 layers and report per-layer MRR@10.")
    p.add_argument("--top-k-docs", type=int, default=1000,
                   help="Reranking window: only score the top-K BM25 candidates (default 1000).")
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--limit", type=int, default=None,
                   help="Cap number of queries.")
    p.add_argument("--no-null", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"),
                   help="Process shard INDEX of TOTAL. With --device auto, maps to cuda:INDEX.")
    p.add_argument("--merge-shards", type=int, metavar="TOTAL",
                   help="Merge TOTAL shard checkpoints and evaluate. No model loaded.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    layers = list(range(48)) if args.layer_sweep else parse_layers(args.layers)
    shard = tuple(args.shard) if args.shard is not None else None

    print("Loading ir_datasets …")
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    # BM25 reference built from cache file order (already in BM25 rank order).
    # Defer actual construction until we know which cache files we're using.

    # ---- Merge-only mode ----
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

        # Reconstruct BM25 reference from merged checkpoint keys + cache.
        bm25_run: dict[str, dict[str, float]] = {}
        for qid in real:
            cache_path = CACHE_DIR / f"{qid}.npz"
            if cache_path.exists():
                doc_ids = [str(d) for d in np.load(cache_path, allow_pickle=True)["doc_ids"]]
                doc_ids = doc_ids[: args.top_k_docs]
                bm25_run[qid] = {d: float(len(doc_ids) - r) for r, d in enumerate(doc_ids)}

        _evaluate(real, null if n_null else None, qrels, bm25_run, layers, args)
        return

    # ---- Scoring mode ----
    print("Opening docstore …")
    docstore = dataset.docs_store()

    cache_files = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not cache_files:
        raise FileNotFoundError(f"No cache files in {CACHE_DIR}.")
    if args.limit is not None:
        cache_files = cache_files[: args.limit]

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
          f"(top_k_docs={args.top_k_docs}, cij={args.cij}, block={args.block}).")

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
        for doc_id in [str(d) for d in cache_data["doc_ids"]][: args.top_k_docs]:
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

    if shard is not None:
        print(f"\nShard {shard[0]}/{shard[1]} done. "
              f"Run with --merge-shards {shard[1]} --layer-sweep to evaluate.")
        return

    # Build BM25 reference for single-process run.
    bm25_run = {}
    for cache_path in cache_files:
        qid = cache_path.stem
        doc_ids = [str(d) for d in np.load(cache_path, allow_pickle=True)["doc_ids"]]
        doc_ids = doc_ids[: args.top_k_docs]
        bm25_run[qid] = {d: float(len(doc_ids) - r) for r, d in enumerate(doc_ids)}

    _evaluate(real, null_scores if score_null else None, qrels, bm25_run, layers, args)


if __name__ == "__main__":
    main()

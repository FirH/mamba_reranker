"""Rung-1 implicit-attention scoring on TREC DL-19 with full hygiene reporting.

Scores all 43 DL-19 queries with the rung-1 ImplicitAttnScorer (real query and
null query "N/A"), builds the BM25 reference run from ir_datasets scoreddocs,
then reports NDCG@10, Kendall τ (real vs null per-query rankings), null MRR@10
as a fraction of real, and Holm-corrected Wilcoxon signed-rank tests.

Usage::
    python scripts/run_rung1_dl19.py [--batch-size 32] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval
from scipy.stats import kendalltau, wilcoxon

from mamba_reranker.extractor import MambaProjectionExtractor
from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.scorer import PerMatrixRanker

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
CACHE_DIR = Path("cache/trec-dl-19")
RESULTS_FILE = Path("results/rung1_dl19.json")
CHECKPOINT_FILE = Path("results/rung1_dl19_checkpoint.json")
NULL_TEXT = "N/A"


# ---------------------------------------------------------------------------
# JIT-compiled fused scan (memory-efficient: no pre-materialisation of A_bar/B_bar).
# Delta is pre-computed (b, L, d_inner) before the loop; A_bar_i and B_bar_i
# are computed on the fly at each position to avoid the 2+GB full-sequence tensors.
# ---------------------------------------------------------------------------


@torch.jit.script
def _fused_scan(
    delta: torch.Tensor,   # (b, L, d_inner) float32 — pre-computed discretized Δ
    B_t: torch.Tensor,     # (b, L, d_state) float32
    C_t: torch.Tensor,     # (b, L, d_state) float32
    A: torch.Tensor,       # (d_inner, d_state) float32 — static, A < 0
    mask_f: torch.Tensor,  # (b, L) float32 — doc-span mask
) -> torch.Tensor:         # (b,) float32
    """Causal linear recurrence with document-span pooling.

    Computes A_bar_i = exp(delta_i ⊙ A) and B_bar_i = delta_i ⊙ B_t_i on the fly at
    each position, so peak memory is O(b · d_inner · d_state) not O(b · L · d_inner · d_state).
    Reduction: mean over d_inner channels, then mean over doc-span positions (committed order).
    """
    b = delta.shape[0]
    L = delta.shape[1]
    d_inner = delta.shape[2]
    d_state = A.shape[1]
    h = torch.zeros(b, d_inner, d_state, dtype=delta.dtype, device=delta.device)
    score_sum = torch.zeros(b, dtype=delta.dtype, device=delta.device)
    for i in range(L):
        d_i = delta[:, i]                                      # (b, d_inner)
        A_bar_i = torch.exp(d_i.unsqueeze(-1) * A)            # (b, d_inner, d_state)
        B_bar_i = d_i.unsqueeze(-1) * B_t[:, i].unsqueeze(1)  # (b, d_inner, d_state)
        h = A_bar_i * h + B_bar_i
        y_i = (C_t[:, i].unsqueeze(1) * h).sum(-1).mean(-1)   # (b,)
        score_sum = score_sum + y_i * mask_f[:, i]
    count = mask_f.sum(-1).clamp(min=1.0)
    return score_sum / count


# ---------------------------------------------------------------------------
# Per-layer static parameter cache
# ---------------------------------------------------------------------------


def _build_layer_static(
    model: Any, layer_indices: list[int], device: torch.device
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    """Fetch (A, dt_proj_weight, dt_proj_bias) for each layer once."""
    static: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
    for idx in layer_indices:
        mixer = model.backbone.layers[idx].mixer
        A = (-torch.exp(mixer.A_log)).float().to(device)
        w = mixer.dt_proj.weight.float().to(device)
        b = mixer.dt_proj.bias
        bias = b.float().to(device) if b is not None else None
        static[idx] = (A, w, bias)
    return static


# ---------------------------------------------------------------------------
# Doc-span mask builder
# ---------------------------------------------------------------------------


def _doc_mask(
    batch: int, seq_len: int,
    sep_positions: list[int], seq_lengths: list[int],
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(batch, seq_len, dtype=torch.float32, device=device)
    for i in range(batch):
        start = sep_positions[i] + 1
        end = int(seq_lengths[i])
        if start >= end:
            start = max(0, end - 1)
        mask[i, start:end] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Core: score one query's candidates
# ---------------------------------------------------------------------------


def _score_candidates(
    extractor: MambaProjectionExtractor,
    query_text: str,
    candidates: list[tuple[str, str]],  # [(doc_id, doc_text), ...]
    layer_static: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    batch_size: int,
) -> dict[str, float]:
    """Score candidates and return {doc_id: rrf_score} (48-layer RRF)."""
    layer_indices = extractor.layer_indices
    dt_rank = extractor.dt_rank
    d_state = extractor.d_state
    per_layer: dict[int, dict[str, float]] = {idx: {} for idx in layer_indices}

    for start in range(0, len(candidates), batch_size):
        chunk = candidates[start : start + batch_size]
        doc_ids = [d for d, _ in chunk]
        docs = [t for _, t in chunk]

        input_ids, attn_mask = extractor.tokenize_batch(query_text, docs)
        input_ids = input_ids.to(extractor.device)
        attn_mask = attn_mask.to(extractor.device)

        sep_positions = extractor._find_sep_batch(input_ids)
        seq_lengths = attn_mask.sum(dim=1).tolist()
        b, L = input_ids.shape

        mask_f = _doc_mask(b, L, sep_positions, [int(s) for s in seq_lengths], extractor.device)

        storage = extractor._capture(input_ids)

        for idx in layer_indices:
            x = storage[idx].float()
            dt_raw, B_t, C_t = torch.split(x, [dt_rank, d_state, d_state], dim=-1)
            A, weight, bias = layer_static[idx]
            # Reconstruct delta: softplus(dt_proj(dt_raw)) → (b, L, d_inner)
            delta = F.softplus(
                F.linear(dt_raw.view(-1, dt_rank), weight, bias).view(b, L, -1)
            )
            scores = _fused_scan(delta, B_t.float(), C_t.float(), A, mask_f)
            for i, doc_id in enumerate(doc_ids):
                per_layer[idx][doc_id] = float(scores[i].item())

    rankings = {
        str(idx): PerMatrixRanker.rank_by(per_layer[idx])
        for idx in layer_indices
    }
    fuser = ReciprocalRankFusion(k=60)
    return fuser.fuse(rankings)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"real": {}, "null": {}}


def _save_checkpoint(state: dict) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(state, f)


# ---------------------------------------------------------------------------
# Holm step-down correction (manual, no statsmodels dependency)
# ---------------------------------------------------------------------------


def holm_correct(named_pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm step-down FWER correction.

    Args:
        named_pvals: {test_name: p_value}
        alpha: Family-wise error rate.

    Returns:
        {test_name: {"p_raw": ..., "p_holm_threshold": ..., "reject_H0": bool}}
    """
    names = list(named_pvals.keys())
    pvals = [named_pvals[n] for n in names]
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])

    reject = [False] * n
    for rank, idx in enumerate(order):
        threshold = alpha / (n - rank)
        if pvals[idx] <= threshold:
            reject[idx] = True
        else:
            break  # step-down: once we fail, all remaining fail

    return {
        names[i]: {
            "p_raw": pvals[i],
            "p_holm_threshold": alpha / (n - order.index(i)),
            "reject_H0": reject[i],
        }
        for i in range(n)
    }


# ---------------------------------------------------------------------------
# Per-query metric helpers
# ---------------------------------------------------------------------------


def _per_query_ndcg10(run: dict, qrels: dict) -> dict[str, float]:
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    return {qid: m["ndcg_cut_10"] for qid, m in ev.evaluate(run).items()}


def _per_query_mrr10(run: dict, qrels: dict) -> dict[str, float]:
    binary_qrels = {
        qid: {did: int(rel >= 1) for did, rel in docs.items()}
        for qid, docs in qrels.items()
    }
    truncated = {
        qid: dict(sorted(docs.items(), key=lambda x: (-x[1], x[0]))[:10])
        for qid, docs in run.items()
    }
    ev = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
    return {qid: m["recip_rank"] for qid, m in ev.evaluate(truncated).items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--reset", action="store_true", help="Ignore checkpoint and restart.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---- Load dataset ----
    print("Loading ir_datasets …")
    import ir_datasets
    dataset = ir_datasets.load(DATASET_ID)

    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    # Build BM25 run: use scoreddocs rank order (scores are all 0.0, rank = position).
    bm25_run: dict[str, dict[str, float]] = {}
    bm25_by_query: dict[str, list[tuple[int, str]]] = {}
    for pos, sd in enumerate(dataset.scoreddocs_iter()):
        bm25_by_query.setdefault(sd.query_id, []).append((pos, sd.doc_id))
    for qid, items in bm25_by_query.items():
        # Items arrive in BM25 rank order (score=0 so iterator position = rank).
        sorted_items = sorted(items, key=lambda x: x[0])
        bm25_run[qid] = {doc_id: float(len(sorted_items) - rank)
                         for rank, (_, doc_id) in enumerate(sorted_items)}

    # Load doc texts from ir_datasets docstore (for scoring).
    print("Opening docstore …")
    docstore = dataset.docs_store()

    # ---- Load candidate lists from existing cache (ensures identical candidate set) ----
    query_ids = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not query_ids:
        raise FileNotFoundError(f"No cache files found in {CACHE_DIR}. Build the cache first.")

    print(f"Found {len(query_ids)} cached queries.")

    # ---- Load model ----
    print("Loading model …")
    extractor = MambaProjectionExtractor.from_pretrained(
        "state-spaces/mamba-370m-hf",
        max_length=512,
        separator="<|endoftext|>",
        device=args.device,
        dtype="float32",
        batch_size=args.batch_size,
    )
    layer_static = _build_layer_static(
        extractor.model, extractor.layer_indices, extractor.device
    )

    # JIT warmup (compiles on first call; do it once on a tiny synthetic input).
    print("JIT warmup …")
    dev = extractor.device
    _d_inner = extractor.model.backbone.layers[0].mixer.dt_proj.out_features
    _dummy_dt = torch.zeros(1, 8, extractor.dt_rank, device=dev)
    _B = torch.zeros(1, 8, extractor.d_state, device=dev)
    _C = torch.zeros(1, 8, extractor.d_state, device=dev)
    _A, _w, _b = layer_static[extractor.layer_indices[0]]
    _mask = torch.ones(1, 8, device=dev)
    _delta_w = F.softplus(F.linear(_dummy_dt.view(8, -1), _w, _b).view(1, 8, _d_inner))
    _fused_scan(_delta_w, _B, _C, _A, _mask)
    print("JIT compiled.")

    # ---- Scoring loop with checkpointing ----
    state = {} if args.reset else _load_checkpoint()
    real_run: dict[str, dict[str, float]] = state.get("real", {})
    null_run: dict[str, dict[str, float]] = state.get("null", {})
    resumed = len(real_run)
    if resumed:
        print(f"Resuming from checkpoint: {resumed} queries already scored.")

    for cache_path in query_ids:
        qid = cache_path.stem
        if qid in real_run and qid in null_run:
            continue  # already scored

        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text in dataset.")
            continue

        # Load candidate doc_ids from cache (preserves original candidate set).
        cache_data = np.load(cache_path, allow_pickle=True)
        doc_ids_cached = [str(d) for d in cache_data["doc_ids"]]

        # Fetch doc texts (skip missing).
        candidates: list[tuple[str, str]] = []
        for doc_id in doc_ids_cached:
            try:
                candidates.append((doc_id, docstore.get(doc_id).text))
            except KeyError:
                pass

        if not candidates:
            print(f"  [SKIP] {qid}: no docs fetched.")
            continue

        print(f"  Scoring qid={qid} ({len(candidates)} docs) …", flush=True)

        with torch.no_grad():
            if qid not in real_run:
                real_run[qid] = _score_candidates(
                    extractor, query_text, candidates, layer_static, args.batch_size
                )
            if qid not in null_run:
                null_run[qid] = _score_candidates(
                    extractor, NULL_TEXT, candidates, layer_static, args.batch_size
                )

        _save_checkpoint({"real": real_run, "null": null_run})
        print(f"    → checkpoint saved ({len(real_run)}/{len(query_ids)} done).", flush=True)

    # ---- Restrict to queries with both scores and qrels ----
    scored_qids = sorted(set(real_run) & set(null_run) & set(qrels) & set(bm25_run))
    if not scored_qids:
        print("No scored queries found. Exiting.")
        return
    print(f"\nEvaluating {len(scored_qids)} queries.")

    real_run_eval = {q: real_run[q] for q in scored_qids}
    null_run_eval = {q: null_run[q] for q in scored_qids}
    bm25_run_eval = {q: bm25_run[q] for q in scored_qids}
    qrels_eval = {q: qrels[q] for q in scored_qids}

    # ---- Per-query metrics ----
    real_ndcg10 = _per_query_ndcg10(real_run_eval, qrels_eval)
    null_ndcg10 = _per_query_ndcg10(null_run_eval, qrels_eval)
    bm25_ndcg10 = _per_query_ndcg10(bm25_run_eval, qrels_eval)

    real_mrr10 = _per_query_mrr10(real_run_eval, qrels_eval)
    null_mrr10 = _per_query_mrr10(null_run_eval, qrels_eval)
    bm25_mrr10 = _per_query_mrr10(bm25_run_eval, qrels_eval)

    # Aggregate.
    def _mean(d: dict) -> float:
        v = list(d.values())
        return sum(v) / len(v) if v else 0.0

    agg_real_ndcg10 = _mean(real_ndcg10)
    agg_null_ndcg10 = _mean(null_ndcg10)
    agg_bm25_ndcg10 = _mean(bm25_ndcg10)
    agg_real_mrr10 = _mean(real_mrr10)
    agg_null_mrr10 = _mean(null_mrr10)
    agg_bm25_mrr10 = _mean(bm25_mrr10)

    # ---- Kendall τ (real vs null per-query rankings) ----
    # For each query, compute τ between the doc ranking induced by real scores
    # and the doc ranking induced by null scores.
    tau_per_query: dict[str, float] = {}
    for qid in scored_qids:
        doc_ids_q = sorted(real_run[qid].keys())
        real_ranks = [real_run[qid][d] for d in doc_ids_q]
        null_ranks = [null_run[qid][d] for d in doc_ids_q]
        tau, _ = kendalltau(real_ranks, null_ranks)
        tau_per_query[qid] = float(tau)

    tau_values = list(tau_per_query.values())
    tau_median = float(np.median(tau_values))
    tau_mean = float(np.mean(tau_values))
    tau_min = float(np.min(tau_values))
    tau_max = float(np.max(tau_values))

    # ---- Null MRR@10 as fraction of real ----
    null_mrr10_frac = agg_null_mrr10 / agg_real_mrr10 if agg_real_mrr10 > 0 else float("nan")

    # ---- Statistical tests: Wilcoxon signed-rank (N=43 per-query pairs) ----
    # Pair each query's metric value between systems. One-sided: H1 = system > reference.
    qids_list = sorted(scored_qids)

    def _paired(a: dict, b: dict) -> tuple[list, list]:
        shared = [q for q in qids_list if q in a and q in b]
        return [a[q] for q in shared], [b[q] for q in shared]

    def _wilcoxon_pval(x: list, y: list) -> float:
        d = [xi - yi for xi, yi in zip(x, y)]
        if all(v == 0 for v in d):
            return 1.0
        try:
            stat, p = wilcoxon(d, alternative="greater", zero_method="wilcox")
            return float(p)
        except Exception:
            return 1.0

    real_vs_bm25_ndcg, bm25_ndcg_v = _paired(real_ndcg10, bm25_ndcg10)
    real_vs_bm25_mrr, bm25_mrr_v = _paired(real_mrr10, bm25_mrr10)
    real_vs_null_ndcg, null_ndcg_v = _paired(real_ndcg10, null_ndcg10)
    real_vs_null_mrr, null_mrr_v = _paired(real_mrr10, null_mrr10)

    raw_pvals = {
        "implicit_attn>BM25 (NDCG@10)": _wilcoxon_pval(real_vs_bm25_ndcg, bm25_ndcg_v),
        "implicit_attn>BM25 (MRR@10)": _wilcoxon_pval(real_vs_bm25_mrr, bm25_mrr_v),
        "real>null (NDCG@10)": _wilcoxon_pval(real_vs_null_ndcg, null_ndcg_v),
        "real>null (MRR@10)": _wilcoxon_pval(real_vs_null_mrr, null_mrr_v),
    }
    holm_results = holm_correct(raw_pvals, alpha=0.05)

    # ---- Print report ----
    N = len(scored_qids)
    print(f"\n{'='*65}")
    print(f"  Rung-1 Implicit-Attention Scoring — TREC DL-19  (N={N} queries)")
    print(f"{'='*65}")
    print(f"\n{'System':<28}  {'NDCG@10':>9}  {'MRR@10':>9}")
    print(f"  {'-'*48}")
    print(f"  {'BM25 (first-stage ref)':<26}  {agg_bm25_ndcg10:>9.4f}  {agg_bm25_mrr10:>9.4f}")
    print(f"  {'implicit_attn (real query)':<26}  {agg_real_ndcg10:>9.4f}  {agg_real_mrr10:>9.4f}")
    print(f"  {'implicit_attn (null=\"N/A\")':<26}  {agg_null_ndcg10:>9.4f}  {agg_null_mrr10:>9.4f}")

    print(f"\nDocument-side bias check (real vs null rankings):")
    print(f"  Kendall τ  — median={tau_median:.4f}  mean={tau_mean:.4f}  "
          f"min={tau_min:.4f}  max={tau_max:.4f}")
    print(f"  Null MRR@10 / Real MRR@10 = {agg_null_mrr10:.4f} / {agg_real_mrr10:.4f} "
          f"= {null_mrr10_frac:.4f}")

    pre_verdict = (
        "DOCUMENT_SIDE_BIAS confirmed (τ_median > 0.9 and null≥90% of real)"
        if tau_median > 0.9 and null_mrr10_frac >= 0.90
        else "Bias level differs from prior sessions — inspect per-query τ."
    )
    print(f"  Verdict: {pre_verdict}")

    print(f"\nHolm-corrected Wilcoxon signed-rank tests (N={N}, α=0.05):")
    for name, res in holm_results.items():
        star = "✓ reject H0" if res["reject_H0"] else "  retain H0"
        print(f"  {star}  {name:<38}  p={res['p_raw']:.4f}  threshold={res['p_holm_threshold']:.4f}")

    print(f"\nNote: All results are validity-pending (training-free proxy; "
          f"see §8 claim hygiene in rung_1_implementation_spec.md).")
    print(f"{'='*65}\n")

    # ---- Persist results ----
    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "system": "rung1_implicit_attn",
        "scores": {
            "BM25": {"NDCG@10": agg_bm25_ndcg10, "MRR@10": agg_bm25_mrr10},
            "real": {"NDCG@10": agg_real_ndcg10, "MRR@10": agg_real_mrr10},
            "null": {"NDCG@10": agg_null_ndcg10, "MRR@10": agg_null_mrr10},
        },
        "per_query_ndcg10": {
            "BM25": bm25_ndcg10,
            "real": real_ndcg10,
            "null": null_ndcg10,
        },
        "kendall_tau_real_vs_null": {
            "median": tau_median,
            "mean": tau_mean,
            "min": tau_min,
            "max": tau_max,
            "per_query": tau_per_query,
        },
        "null_mrr10_fraction_of_real": null_mrr10_frac,
        "holm_tests": holm_results,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()

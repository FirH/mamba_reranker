"""Rung-2 in-scan capture on TREC DL-19 — methodological control for rung 1.

Scores all 43 DL-19 queries (real + null="N/A"), reports the same metrics as
rung 1, and adds the §5 rung1-vs-rung2 agreement metrics (per-query Kendall τ
between rung-1 and rung-2 rankings) as the primary deliverable.

Fast path: a JIT-compiled scan runs *inside* the dt_proj forward hook so the
per-layer pooling is compiled CUDA (no Python loop per position). x_proj storage
is popped immediately when the dt_proj hook fires, so peak storage is one
layer's (b, L, dt_rank+2*d_state) at a time. Runs at the same batch_size=32 as
rung 1.

Pre-registered prediction: τ_median(rung1-vs-rung2) ≥ 0.98, verdict reproduces.

Usage::
    python scripts/run_rung2_dl19.py [--batch-size 32] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytrec_eval
import torch
import torch.nn.functional as F
from scipy.stats import kendalltau, wilcoxon

from mamba_reranker.extractor import MambaProjectionExtractor
from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.scorer import PerMatrixRanker

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
CACHE_DIR = Path("cache/trec-dl-19")
RUNG1_CHECKPOINT = Path("results/rung1_dl19_checkpoint.json")
RESULTS_FILE = Path("results/rung2_dl19.json")
CHECKPOINT_FILE = Path("results/rung2_dl19_checkpoint.json")  # single-shard default
NULL_TEXT = "N/A"


def _shard_checkpoint(shard: int, n_shards: int) -> Path:
    return Path(f"results/rung2_dl19_checkpoint_s{shard}of{n_shards}.json")


# ---------------------------------------------------------------------------
# JIT-compiled fused scan — identical formula to rung-1's _fused_scan.
# Rung-2 feeds delta from inside the scan (dt_proj hook) instead of
# re-deriving it from x_proj; the downstream math is bit-identical.
# ---------------------------------------------------------------------------


@torch.jit.script
def _fused_scan(
    delta: torch.Tensor,   # (b, L, d_inner) float32 — post-softplus Δ
    B_t: torch.Tensor,     # (b, L, d_state) float32
    C_t: torch.Tensor,     # (b, L, d_state) float32
    A: torch.Tensor,       # (d_inner, d_state) float32 — static, A < 0
    mask_f: torch.Tensor,  # (b, L) float32 — doc-span mask
) -> torch.Tensor:         # (b,) float32
    """Causal linear recurrence with doc-span pooling.

    Computes A_bar_i = exp(delta_i ⊙ A) and B_bar_i = delta_i ⊙ B_t_i
    on the fly (no pre-materialization of the full (b,L,d_inner,d_state) tensors).
    """
    b = delta.shape[0]
    L = delta.shape[1]
    d_inner = delta.shape[2]
    d_state = A.shape[1]
    h = torch.zeros(b, d_inner, d_state, dtype=delta.dtype, device=delta.device)
    score_sum = torch.zeros(b, dtype=delta.dtype, device=delta.device)
    for i in range(L):
        d_i = delta[:, i]
        A_bar_i = torch.exp(d_i.unsqueeze(-1) * A)
        B_bar_i = d_i.unsqueeze(-1) * B_t[:, i].unsqueeze(1)
        h = A_bar_i * h + B_bar_i
        y_i = (C_t[:, i].unsqueeze(1) * h).sum(-1).mean(-1)
        score_sum = score_sum + y_i * mask_f[:, i]
    count = mask_f.sum(-1).clamp(min=1.0)
    return score_sum / count


# ---------------------------------------------------------------------------
# Per-layer static A cache
# ---------------------------------------------------------------------------


def _build_A_cache(
    model: Any, layer_indices: list[int], device: torch.device
) -> dict[int, torch.Tensor]:
    return {
        idx: (-torch.exp(model.backbone.layers[idx].mixer.A_log)).float().to(device)
        for idx in layer_indices
    }


# ---------------------------------------------------------------------------
# Doc-span mask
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
# Hook factories
# ---------------------------------------------------------------------------


def _make_xproj_hook(storage: dict, idx: int):
    """Capture x_proj output; no abort (full forward pass needed for rung 2)."""
    def hook(module, input, output):
        storage[idx] = output.detach()
    return hook


def _make_dtproj_hook(
    x_proj_storage: dict,
    idx: int,
    A: torch.Tensor,
    dt_rank: int,
    d_state: int,
    mask_f: torch.Tensor,
    per_layer_scores: dict,
    fired: dict,
):
    """JIT scan inside the hook: pop x_proj storage immediately, compute score.

    The hook fires inside MambaMixer.slow_forward when self.dt_proj(time_step)
    is called.  x_proj has already fired for this layer (earlier in slow_forward),
    so x_proj_storage[idx] is guaranteed present.

    By popping x_proj_storage[idx] here, we ensure storage never holds more
    than one layer's tensor simultaneously — peak memory is flat in num_layers.
    """
    def hook(module, input, output):
        fired[idx] = True
        dt_proj_out = output.detach().float()  # (b, L, d_inner), pre-softplus
        x = x_proj_storage.pop(idx).float()   # pop immediately
        _, B_t, C_t = torch.split(x, [dt_rank, d_state, d_state], dim=-1)
        delta = F.softplus(dt_proj_out)        # (b, L, d_inner)
        scores = _fused_scan(delta, B_t, C_t, A, mask_f)
        per_layer_scores[idx] = scores.detach()
    return hook


# ---------------------------------------------------------------------------
# Core: score one query's candidates (full forward pass, hooks, JIT scan)
# ---------------------------------------------------------------------------


def _score_candidates(
    extractor: MambaProjectionExtractor,
    query_text: str,
    candidates: list[tuple[str, str]],
    A_cache: dict[int, torch.Tensor],
    batch_size: int,
) -> dict[str, float]:
    """Score candidates; return {doc_id: rrf_score} via 48-layer RRF."""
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
        mask_f = _doc_mask(b, L, sep_positions, [int(s) for s in seq_lengths],
                           extractor.device)

        x_proj_storage: dict[int, torch.Tensor] = {}
        per_layer_scores: dict[int, torch.Tensor] = {}
        fired: dict[int, bool] = {}

        handles = []
        for idx in layer_indices:
            mixer = extractor.model.backbone.layers[idx].mixer
            handles.append(mixer.x_proj.register_forward_hook(
                _make_xproj_hook(x_proj_storage, idx)
            ))
            handles.append(mixer.dt_proj.register_forward_hook(
                _make_dtproj_hook(
                    x_proj_storage, idx, A_cache[idx],
                    dt_rank, d_state, mask_f,
                    per_layer_scores, fired,
                )
            ))

        try:
            extractor.model(input_ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        if len(fired) < len(layer_indices):
            missing = [idx for idx in layer_indices if idx not in fired]
            raise RuntimeError(
                f"dt_proj hooks did not fire for layers {missing}. "
                "Fused CUDA kernel path may be active — rung 2 requires the "
                "sequential (eager) path."
            )

        for idx in layer_indices:
            scores = per_layer_scores[idx]
            for i, doc_id in enumerate(doc_ids):
                per_layer[idx][doc_id] = float(scores[i].item())

    rankings = {
        str(idx): PerMatrixRanker.rank_by(per_layer[idx])
        for idx in layer_indices
    }
    return ReciprocalRankFusion(k=60).fuse(rankings)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _load_checkpoint(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"real": {}, "null": {}}


def _save_checkpoint(state: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f)


def _migrate_to_shard(shard_path: Path, shard_qids: set[str]) -> dict:
    """Seed a new shard checkpoint from the single-shard checkpoint (if it exists).

    When splitting an existing run into shards, this carries over any already-
    scored queries that belong to this shard so they are not re-scored.
    """
    state: dict = {"real": {}, "null": {}}
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            existing = json.load(f)
        for qid in shard_qids:
            if qid in existing.get("real", {}):
                state["real"][qid] = existing["real"][qid]
            if qid in existing.get("null", {}):
                state["null"][qid] = existing["null"][qid]
        if state["real"]:
            print(f"  Migrated {len(state['real'])} queries from existing checkpoint.")
            _save_checkpoint(state, shard_path)
    return state


def _merge_shard_checkpoints(n_shards: int) -> dict:
    merged: dict = {"real": {}, "null": {}}
    for i in range(n_shards):
        p = _shard_checkpoint(i, n_shards)
        if not p.exists():
            raise FileNotFoundError(f"Shard checkpoint not found: {p}")
        with open(p) as f:
            s = json.load(f)
        merged["real"].update(s.get("real", {}))
        merged["null"].update(s.get("null", {}))
    return merged


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def holm_correct(named_pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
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
            break
    return {
        names[i]: {
            "p_raw": pvals[i],
            "p_holm_threshold": alpha / (n - order.index(i)),
            "reject_H0": reject[i],
        }
        for i in range(n)
    }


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


def _kendall_tau_dict(
    run_a: dict, run_b: dict, qids: list[str]
) -> dict[str, float]:
    tau_per_q: dict[str, float] = {}
    for qid in qids:
        if qid not in run_a or qid not in run_b:
            continue
        shared = sorted(set(run_a[qid]) & set(run_b[qid]))
        if len(shared) < 2:
            continue
        va = [run_a[qid][d] for d in shared]
        vb = [run_b[qid][d] for d in shared]
        tau, _ = kendalltau(va, vb)
        tau_per_q[qid] = float(tau)
    return tau_per_q


def _tau_stats(tau_dict: dict[str, float]) -> dict:
    vals = list(tau_dict.values())
    if not vals:
        return {"median": None, "mean": None, "min": None, "max": None, "per_query": {}}
    return {
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "per_query": tau_dict,
    }


# ---------------------------------------------------------------------------
# Shared evaluation block — called by both single-process and --merge paths
# ---------------------------------------------------------------------------


def _evaluate(
    real_run: dict,
    null_run: dict,
    qrels: dict,
    bm25_run: dict,
) -> None:
    scored_qids = sorted(set(real_run) & set(null_run) & set(qrels) & set(bm25_run))
    if not scored_qids:
        print("No scored queries. Exiting.")
        return
    N = len(scored_qids)
    print(f"\nEvaluating {N} queries.")

    real_run_eval = {q: real_run[q] for q in scored_qids}
    null_run_eval = {q: null_run[q] for q in scored_qids}
    bm25_run_eval = {q: bm25_run[q] for q in scored_qids}
    qrels_eval = {q: qrels[q] for q in scored_qids}

    real_ndcg10 = _per_query_ndcg10(real_run_eval, qrels_eval)
    null_ndcg10 = _per_query_ndcg10(null_run_eval, qrels_eval)
    bm25_ndcg10 = _per_query_ndcg10(bm25_run_eval, qrels_eval)
    real_mrr10 = _per_query_mrr10(real_run_eval, qrels_eval)
    null_mrr10 = _per_query_mrr10(null_run_eval, qrels_eval)
    bm25_mrr10 = _per_query_mrr10(bm25_run_eval, qrels_eval)

    def _mean(d: dict) -> float:
        v = list(d.values())
        return sum(v) / len(v) if v else 0.0

    agg_real_ndcg10 = _mean(real_ndcg10)
    agg_null_ndcg10 = _mean(null_ndcg10)
    agg_bm25_ndcg10 = _mean(bm25_ndcg10)
    agg_real_mrr10 = _mean(real_mrr10)
    agg_null_mrr10 = _mean(null_mrr10)
    agg_bm25_mrr10 = _mean(bm25_mrr10)

    tau_r2_rvn: dict[str, float] = {}
    for qid in scored_qids:
        doc_ids_q = sorted(real_run[qid].keys())
        tau, _ = kendalltau(
            [real_run[qid][d] for d in doc_ids_q],
            [null_run[qid][d] for d in doc_ids_q],
        )
        tau_r2_rvn[qid] = float(tau)

    tau_vals = list(tau_r2_rvn.values())
    tau_median = float(np.median(tau_vals))
    tau_mean = float(np.mean(tau_vals))
    tau_min = float(np.min(tau_vals))
    tau_max = float(np.max(tau_vals))
    null_mrr10_frac = agg_null_mrr10 / agg_real_mrr10 if agg_real_mrr10 > 0 else float("nan")

    qids_list = sorted(scored_qids)

    def _paired(a: dict, b: dict):
        shared = [q for q in qids_list if q in a and q in b]
        return [a[q] for q in shared], [b[q] for q in shared]

    def _wilcoxon_pval(x, y) -> float:
        d = [xi - yi for xi, yi in zip(x, y)]
        if all(v == 0 for v in d):
            return 1.0
        try:
            _, p = wilcoxon(d, alternative="greater", zero_method="wilcox")
            return float(p)
        except Exception:
            return 1.0

    raw_pvals = {
        "implicit_attn_r2>BM25 (NDCG@10)": _wilcoxon_pval(*_paired(real_ndcg10, bm25_ndcg10)),
        "implicit_attn_r2>BM25 (MRR@10)": _wilcoxon_pval(*_paired(real_mrr10, bm25_mrr10)),
        "real>null (NDCG@10)": _wilcoxon_pval(*_paired(real_ndcg10, null_ndcg10)),
        "real>null (MRR@10)": _wilcoxon_pval(*_paired(real_mrr10, null_mrr10)),
    }
    holm_results = holm_correct(raw_pvals)

    rung1_vs_rung2: dict = {}
    if RUNG1_CHECKPOINT.exists():
        print("Loading rung-1 checkpoint for agreement metrics …")
        with open(RUNG1_CHECKPOINT) as f:
            r1_state = json.load(f)
        r1_real = r1_state.get("real", {})
        r1_null = r1_state.get("null", {})
        shared_qids = [q for q in scored_qids if q in r1_real and q in r1_null]
        rung1_vs_rung2 = {
            "n_queries_compared": len(shared_qids),
            "tau_real_r1_vs_r2": _tau_stats(_kendall_tau_dict(r1_real, real_run, shared_qids)),
            "tau_null_r1_vs_r2": _tau_stats(_kendall_tau_dict(r1_null, null_run, shared_qids)),
            "verdict_reproduction": {
                "tau_median_real_vs_null_r2": tau_median,
                "null_mrr10_fraction_of_real_r2": null_mrr10_frac,
                "document_side_bias_reproduces": tau_median > 0.9 and null_mrr10_frac >= 0.90,
            },
        }
    else:
        print(f"[WARN] Rung-1 checkpoint not found at {RUNG1_CHECKPOINT}.")

    print(f"\n{'='*65}")
    print(f"  Rung-2 In-Scan Capture — TREC DL-19  (N={N} queries)")
    print(f"{'='*65}")
    print(f"\n{'System':<30}  {'NDCG@10':>9}  {'MRR@10':>9}")
    print(f"  {'-'*48}")
    print(f"  {'BM25 (first-stage ref)':<28}  {agg_bm25_ndcg10:>9.4f}  {agg_bm25_mrr10:>9.4f}")
    print(f"  {'implicit_attn_r2 (real)':<28}  {agg_real_ndcg10:>9.4f}  {agg_real_mrr10:>9.4f}")
    print(f"  {'implicit_attn_r2 (null=\"N/A\")':<28}  {agg_null_ndcg10:>9.4f}  {agg_null_mrr10:>9.4f}")
    print(f"\nRung-2 real-vs-null τ: median={tau_median:.4f}  mean={tau_mean:.4f}  "
          f"min={tau_min:.4f}  max={tau_max:.4f}")
    print(f"Null MRR@10 / Real MRR@10 = {null_mrr10_frac:.4f}")
    r2_verdict = tau_median > 0.9 and null_mrr10_frac >= 0.90
    print(f"Verdict: {'DOCUMENT_SIDE_BIAS confirmed' if r2_verdict else 'differs — inspect per-query τ'}")

    print(f"\nHolm-corrected Wilcoxon (N={N}, α=0.05):")
    for name, res in holm_results.items():
        star = "✓ reject H0" if res["reject_H0"] else "  retain H0"
        print(f"  {star}  {name:<42}  p={res['p_raw']:.4f}")

    if rung1_vs_rung2:
        n_cmp = rung1_vs_rung2["n_queries_compared"]
        rs = rung1_vs_rung2["tau_real_r1_vs_r2"]
        ns = rung1_vs_rung2["tau_null_r1_vs_r2"]
        print(f"\n{'='*65}")
        print(f"  Rung1-vs-Rung2 agreement  (N={n_cmp})")
        print(f"{'='*65}")
        print(f"  τ(rung1_real, rung2_real): median={rs['median']:.4f}  "
              f"mean={rs['mean']:.4f}  min={rs['min']:.4f}")
        print(f"  τ(rung1_null, rung2_null): median={ns['median']:.4f}  "
              f"mean={ns['mean']:.4f}  min={ns['min']:.4f}")
        repro = rung1_vs_rung2["verdict_reproduction"]["document_side_bias_reproduces"]
        print(f"  Verdict reproduction: {'YES ✓' if repro else 'NO — see spec §5.1 adjudication'}")

    print(f"\nNote: Rung 2 is a methodological control only (spec §0, §7).")
    print(f"{'='*65}\n")

    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "system": "rung2_implicit_attn_inscan",
        "scores": {
            "BM25": {"NDCG@10": agg_bm25_ndcg10, "MRR@10": agg_bm25_mrr10},
            "real": {"NDCG@10": agg_real_ndcg10, "MRR@10": agg_real_mrr10},
            "null": {"NDCG@10": agg_null_ndcg10, "MRR@10": agg_null_mrr10},
        },
        "per_query_ndcg10": {"BM25": bm25_ndcg10, "real": real_ndcg10, "null": null_ndcg10},
        "kendall_tau_real_vs_null": {
            "median": tau_median, "mean": tau_mean,
            "min": tau_min, "max": tau_max, "per_query": tau_r2_rvn,
        },
        "null_mrr10_fraction_of_real": null_mrr10_frac,
        "holm_tests": holm_results,
        "rung1_vs_rung2_agreement": rung1_vs_rung2,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {RESULTS_FILE}")


def _run_merge_and_evaluate(n_shards: int) -> None:
    """Merge all shard checkpoints and run evaluation. No model loading needed."""
    print(f"Merging {n_shards} shard checkpoints …")
    merged = _merge_shard_checkpoints(n_shards)
    real_run = merged["real"]
    null_run = merged["null"]
    print(f"  Merged: {len(real_run)} queries scored.")

    print("Loading ir_datasets for evaluation …")
    import ir_datasets
    dataset = ir_datasets.load(DATASET_ID)

    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    bm25_run: dict[str, dict[str, float]] = {}
    bm25_by_query: dict[str, list[tuple[int, str]]] = {}
    for pos, sd in enumerate(dataset.scoreddocs_iter()):
        bm25_by_query.setdefault(sd.query_id, []).append((pos, sd.doc_id))
    for qid, items in bm25_by_query.items():
        sorted_items = sorted(items, key=lambda x: x[0])
        bm25_run[qid] = {
            doc_id: float(len(sorted_items) - rank)
            for rank, (_, doc_id) in enumerate(sorted_items)
        }

    _evaluate(real_run, null_run, qrels, bm25_run)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--reset", action="store_true", help="Ignore checkpoint and restart.")
    p.add_argument("--shard", type=int, default=0,
                   help="0-based shard index for this process.")
    p.add_argument("--n-shards", type=int, default=1,
                   help="Total number of shards (1 = no sharding).")
    p.add_argument("--merge", action="store_true",
                   help="Merge all shard checkpoints and run evaluation only (no scoring).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.merge:
        _run_merge_and_evaluate(args.n_shards)
        return

    print("Loading ir_datasets …")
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
        sorted_items = sorted(items, key=lambda x: x[0])
        bm25_run[qid] = {
            doc_id: float(len(sorted_items) - rank)
            for rank, (_, doc_id) in enumerate(sorted_items)
        }

    print("Opening docstore …")
    docstore = dataset.docs_store()

    all_query_paths = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if not all_query_paths:
        raise FileNotFoundError(f"No cache files in {CACHE_DIR}. Build cache first.")

    # Interleaved shard assignment: shard i processes indices i, i+N, i+2N, …
    # Interleaving gives balanced load across shards (fast/slow queries are mixed).
    query_ids = all_query_paths[args.shard :: args.n_shards]
    shard_qids = {p.stem for p in query_ids}
    print(f"Shard {args.shard}/{args.n_shards}: {len(query_ids)} of "
          f"{len(all_query_paths)} queries.")

    # Choose checkpoint path: per-shard file when n_shards > 1.
    ckpt_path = (
        _shard_checkpoint(args.shard, args.n_shards)
        if args.n_shards > 1
        else CHECKPOINT_FILE
    )

    if args.reset:
        state: dict = {"real": {}, "null": {}}
    elif args.n_shards > 1 and not ckpt_path.exists():
        # First run of this shard: seed from the single-shard checkpoint if present.
        state = _migrate_to_shard(ckpt_path, shard_qids)
    else:
        state = _load_checkpoint(ckpt_path)

    real_run: dict[str, dict[str, float]] = state.get("real", {})
    null_run: dict[str, dict[str, float]] = state.get("null", {})
    resumed = len(real_run)
    if resumed:
        print(f"  Resuming: {resumed} queries already in shard checkpoint.")

    print("Loading model …")
    extractor = MambaProjectionExtractor.from_pretrained(
        "state-spaces/mamba-370m-hf",
        max_length=512,
        separator="<|endoftext|>",
        device=args.device,
        dtype="float32",
        batch_size=args.batch_size,
    )
    A_cache = _build_A_cache(extractor.model, extractor.layer_indices, extractor.device)

    print("JIT warmup …")
    dev = extractor.device
    _d_inner = extractor.model.backbone.layers[0].mixer.dt_proj.out_features
    _A0 = A_cache[extractor.layer_indices[0]]
    _fused_scan(
        torch.zeros(1, 8, _d_inner, device=dev),
        torch.zeros(1, 8, extractor.d_state, device=dev),
        torch.zeros(1, 8, extractor.d_state, device=dev),
        _A0,
        torch.ones(1, 8, device=dev),
    )
    print("JIT compiled.")

    for cache_path in query_ids:
        qid = cache_path.stem
        if qid in real_run and qid in null_run:
            continue

        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue

        cache_data = np.load(cache_path, allow_pickle=True)
        doc_ids_cached = [str(d) for d in cache_data["doc_ids"]]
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
                    extractor, query_text, candidates, A_cache, args.batch_size
                )
            if qid not in null_run:
                null_run[qid] = _score_candidates(
                    extractor, NULL_TEXT, candidates, A_cache, args.batch_size
                )

        _save_checkpoint({"real": real_run, "null": null_run}, ckpt_path)
        n_done = sum(1 for p in all_query_paths if p.stem in real_run)
        print(f"    → checkpoint saved ({len(real_run)}/{len(query_ids)} shard done, "
              f"{n_done}/{len(all_query_paths)} total).", flush=True)

    if args.n_shards > 1:
        print(f"\nShard {args.shard} finished. Run remaining shards, then "
              f"'python scripts/run_rung2_dl19.py --merge --n-shards {args.n_shards}' "
              f"to produce final results.")
        return

    # Single-process path: evaluate immediately.
    _evaluate(real_run, null_run, qrels, bm25_run)


if __name__ == "__main__":
    main()

"""Experiment R — Reversal test (causal_mechanism_spec.md §Experiment R).

Config A: {query} <eos> {document}, pool document span, null = null-query ("N/A")
Config B: {document} <eos> {query},  pool query span,   null = null-document (LM-matched)

Decision logic
  τ_B_lm ≈ τ_A ≈ 1.0  → architectural / recurrence-intrinsic
  τ_B_lm ≪ τ_A         → positional / causal-masking artifact

Config A results are loaded from the rung-2 checkpoint (bit-identical to rung-1).
Config B is scored fresh; results are checkpointed per query.

Length-matched null (Config B):
  For each query, N_REF=100 reference documents are sampled from other queries'
  BM25 pools and scored as ``{ref_doc} <eos> {query}``.  The null score for
  candidate doc_i = mean raw score of the K_MATCH=10 reference docs whose
  standalone token count is closest to doc_i's standalone token count.
  This controls for the "short context" confound introduced by "N/A" (2-3 tokens).

Usage::
    python scripts/run_experiment_r.py [--batch-size 32] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import random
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
CONFIG_A_CHECKPOINT = Path("results/rung2_dl19_checkpoint_merged.json")
CHECKPOINT_FILE = Path("results/experiment_r_checkpoint.json")
RESULTS_FILE = Path("results/experiment_r.json")
NULL_TEXT = "N/A"
N_REF = 100    # reference docs sampled from other queries' pools per query
K_MATCH = 10   # nearest-length reference docs averaged for each candidate's null score
RAND_SEED = 42


# ---------------------------------------------------------------------------
# JIT-compiled fused scan (identical to rung-1/rung-2)
# ---------------------------------------------------------------------------

@torch.jit.script
def _fused_scan(
    delta: torch.Tensor,   # (b, L, d_inner) float32
    B_t: torch.Tensor,     # (b, L, d_state) float32
    C_t: torch.Tensor,     # (b, L, d_state) float32
    A: torch.Tensor,       # (d_inner, d_state) float32, A < 0
    mask_f: torch.Tensor,  # (b, L) float32
) -> torch.Tensor:         # (b,) float32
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
# Per-layer static cache
# ---------------------------------------------------------------------------

def _build_layer_static(
    model: Any, layer_indices: list[int], device: torch.device
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
    static = {}
    for idx in layer_indices:
        mixer = model.backbone.layers[idx].mixer
        A = (-torch.exp(mixer.A_log)).float().to(device)
        w = mixer.dt_proj.weight.float().to(device)
        b = mixer.dt_proj.bias
        static[idx] = (A, w, b.float().to(device) if b is not None else None)
    return static


# ---------------------------------------------------------------------------
# Second-segment mask (works for both Config A and B — always masks after sep)
# ---------------------------------------------------------------------------

def _second_segment_mask(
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
# Tokenization helpers
# ---------------------------------------------------------------------------

def _tokenize_config_a(extractor: MambaProjectionExtractor,
                       query_text: str, docs: list[str]):
    """Standard format: {query} <eos> {doc_i}."""
    return extractor.tokenize_batch(query_text, docs)


def _tokenize_config_b(extractor: MambaProjectionExtractor,
                       docs: list[str], query_text: str):
    """Reversed format: {doc_i} <eos> {query}."""
    texts = [f"{doc} {extractor.separator} {query_text}" for doc in docs]
    encoded = extractor.tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=extractor.max_length,
        return_tensors="pt",
    )
    return encoded["input_ids"], encoded["attention_mask"]


# ---------------------------------------------------------------------------
# Core scorer — parameterised on tokenization function
# ---------------------------------------------------------------------------

def _score_with_format(
    extractor: MambaProjectionExtractor,
    tokenize_fn,   # callable(extractor, first_texts, second_text) → (input_ids, attn_mask)
    first_texts: list[str],
    second_text: str,
    layer_static: dict,
    batch_size: int,
    doc_ids: list[str],
) -> dict[int, dict[str, float]]:
    """Run forward hooks + fused scan for one batch; return per-layer raw scores."""
    layer_indices = extractor.layer_indices
    dt_rank = extractor.dt_rank
    d_state = extractor.d_state
    per_layer: dict[int, dict[str, float]] = {idx: {} for idx in layer_indices}

    for start in range(0, len(first_texts), batch_size):
        chunk_firsts = first_texts[start : start + batch_size]
        chunk_ids = doc_ids[start : start + batch_size]

        input_ids, attn_mask = tokenize_fn(extractor, chunk_firsts, second_text)
        input_ids = input_ids.to(extractor.device)
        attn_mask = attn_mask.to(extractor.device)

        sep_positions = extractor._find_sep_batch(input_ids)
        seq_lengths = attn_mask.sum(dim=1).tolist()
        b, L = input_ids.shape
        mask_f = _second_segment_mask(
            b, L, sep_positions, [int(s) for s in seq_lengths], extractor.device
        )

        storage = extractor._capture(input_ids)

        for idx in layer_indices:
            x = storage[idx].float()
            dt_raw, B_t, C_t = torch.split(x, [dt_rank, d_state, d_state], dim=-1)
            A, weight, bias = layer_static[idx]
            delta = F.softplus(
                F.linear(dt_raw.view(-1, dt_rank), weight, bias).view(b, L, -1)
            )
            scores = _fused_scan(delta, B_t.float(), C_t.float(), A, mask_f)
            for i, did in enumerate(chunk_ids):
                per_layer[idx][did] = float(scores[i].item())

    return per_layer


def _rrf_from_per_layer(per_layer: dict[int, dict[str, float]]) -> dict[str, float]:
    rankings = {str(idx): PerMatrixRanker.rank_by(per_layer[idx]) for idx in per_layer}
    return ReciprocalRankFusion(k=60).fuse(rankings)


def _score_candidates_config_b(
    extractor: MambaProjectionExtractor,
    query_text: str,
    candidates: list[tuple[str, str]],
    layer_static: dict,
    batch_size: int,
) -> dict[str, float]:
    """Config B: {doc_i} <eos> {query}, pool query span, RRF over layers."""
    doc_ids = [d for d, _ in candidates]
    doc_texts = [t for _, t in candidates]

    def _tok(ext, firsts, second):
        return _tokenize_config_b(ext, firsts, second)

    per_layer = _score_with_format(
        extractor, _tok, doc_texts, query_text, layer_static, batch_size, doc_ids
    )
    return _rrf_from_per_layer(per_layer)


# ---------------------------------------------------------------------------
# Length-matched null scoring
# ---------------------------------------------------------------------------

def _token_lengths(extractor: MambaProjectionExtractor, texts: list[str]) -> list[int]:
    """Return standalone token counts (no padding, no truncation)."""
    return [len(extractor.tokenizer.encode(t, add_special_tokens=False)) for t in texts]


def _score_ref_docs_raw(
    extractor: MambaProjectionExtractor,
    ref_texts: list[str],
    query_text: str,
    layer_static: dict,
    batch_size: int,
) -> list[float]:
    """Score ref docs as {ref_doc} <eos> {query}, pool query span.

    Returns one scalar per ref doc: mean raw scan score over all layers.
    """
    ref_ids = [f"ref_{i}" for i in range(len(ref_texts))]

    def _tok(ext, firsts, second):
        return _tokenize_config_b(ext, firsts, second)

    per_layer = _score_with_format(
        extractor, _tok, ref_texts, query_text, layer_static, batch_size, ref_ids
    )
    # Average raw scores over layers → scalar per ref doc.
    n_layers = len(per_layer)
    scores_agg: dict[str, float] = {}
    for ref_id in ref_ids:
        scores_agg[ref_id] = sum(per_layer[idx][ref_id] for idx in per_layer) / n_layers
    return [scores_agg[f"ref_{i}"] for i in range(len(ref_texts))]


def _null_lm_scores(
    extractor: MambaProjectionExtractor,
    query_text: str,
    candidates: list[tuple[str, str]],
    other_pool: list[tuple[str, str]],   # (doc_id, doc_text) from other queries
    layer_static: dict,
    batch_size: int,
    rng: random.Random,
) -> dict[str, float]:
    """Return {doc_id: null_lm_score} for each candidate.

    Procedure:
    1. Sample N_REF reference docs from other_pool.
    2. Score each: {ref_doc} <eos> {query}, pool query span → scalar per ref.
    3. Get standalone token lengths of candidates and reference docs.
    4. For each candidate i: null_score[i] = mean score of K_MATCH closest-length ref docs.
    """
    doc_ids = [d for d, _ in candidates]
    doc_texts = [t for _, t in candidates]

    # Sample reference docs.
    sampled = rng.sample(other_pool, min(N_REF, len(other_pool)))
    ref_texts = [t for _, t in sampled]

    # Score reference docs.
    with torch.no_grad():
        ref_scores = _score_ref_docs_raw(
            extractor, ref_texts, query_text, layer_static, batch_size
        )

    # Standalone token lengths.
    cand_lengths = _token_lengths(extractor, doc_texts)
    ref_lengths = _token_lengths(extractor, ref_texts)

    # Assign null score per candidate: mean of K_MATCH closest-length ref scores.
    null: dict[str, float] = {}
    for i, did in enumerate(doc_ids):
        L_i = cand_lengths[i]
        dists = [abs(ref_lengths[j] - L_i) for j in range(len(ref_texts))]
        order = sorted(range(len(ref_texts)), key=lambda j: dists[j])
        top_k = order[:K_MATCH]
        null[did] = float(np.mean([ref_scores[j] for j in top_k]))
    return null


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _load_checkpoint() -> dict:
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE) as f:
            return json.load(f)
    return {"real_b": {}, "null_lm": {}}


def _save_checkpoint(state: dict) -> None:
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(state, f)


# ---------------------------------------------------------------------------
# Metric helpers (copied from run_rung1_dl19.py)
# ---------------------------------------------------------------------------

def holm_correct(named_pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    names = list(named_pvals.keys())
    pvals = [named_pvals[n] for n in names]
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    reject = [False] * n
    for rank, idx in enumerate(order):
        if pvals[idx] <= alpha / (n - rank):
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


def _tau_stats(per_query: dict[str, float]) -> dict:
    vals = list(per_query.values())
    if not vals:
        return {"median": None, "mean": None, "q25": None, "q75": None}
    return {
        "median": float(np.median(vals)),
        "mean": float(np.mean(vals)),
        "q25": float(np.percentile(vals, 25)),
        "q75": float(np.percentile(vals, 75)),
        "per_query": per_query,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--reset", action="store_true", help="Ignore checkpoint and restart.")
    p.add_argument("--seed", type=int, default=RAND_SEED,
                   help="RNG seed for reference-doc sampling.")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip model loading and scoring; evaluate from existing checkpoint.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    # ---- Dataset ----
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
        bm25_run[qid] = {did: float(len(sorted_items) - r)
                         for r, (_, did) in enumerate(sorted_items)}

    # ---- Load Config A results ----
    if not CONFIG_A_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Config A checkpoint not found: {CONFIG_A_CHECKPOINT}. "
            "Run run_rung2_dl19.py first."
        )
    with open(CONFIG_A_CHECKPOINT) as f:
        ckpt_a = json.load(f)
    real_a: dict[str, dict[str, float]] = ckpt_a.get("real", {})
    null_a: dict[str, dict[str, float]] = ckpt_a.get("null", {})
    print(f"Loaded Config A: {len(real_a)} queries from {CONFIG_A_CHECKPOINT}.")

    # ---- Load Config B checkpoint ----
    state = {} if args.reset else _load_checkpoint()
    real_b: dict[str, dict[str, float]] = state.get("real_b", {})
    null_lm: dict[str, dict[str, float]] = state.get("null_lm", {})
    print(f"Loaded Config B checkpoint: {len(real_b)} real_b, {len(null_lm)} null_lm queries.")

    if not args.eval_only:
        print("Opening docstore …")
        docstore = dataset.docs_store()

        # ---- Cache paths ----
        all_query_paths = sorted(CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
        if not all_query_paths:
            raise FileNotFoundError(f"No cache files in {CACHE_DIR}.")
        print(f"Found {len(all_query_paths)} cached queries.")

        # ---- Model ----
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

        # JIT warmup.
        print("JIT warmup …")
        dev = extractor.device
        _d_inner = extractor.model.backbone.layers[0].mixer.dt_proj.out_features
        _A, _w, _b = layer_static[extractor.layer_indices[0]]
        _delta = F.softplus(
            F.linear(
                torch.zeros(8, extractor.dt_rank, device=dev),
                _w, _b,
            ).view(1, 8, _d_inner)
        )
        _fused_scan(
            _delta,
            torch.zeros(1, 8, extractor.d_state, device=dev),
            torch.zeros(1, 8, extractor.d_state, device=dev),
            _A,
            torch.ones(1, 8, device=dev),
        )
        print("JIT compiled.")

        # ---- Build reference pool (candidates across ALL queries) ----
        print("Building reference pool (tokenizing all candidates) …")
        all_candidates: dict[str, list[tuple[str, str]]] = {}  # {qid: [(doc_id, doc_text)]}
        for cache_path in all_query_paths:
            qid = cache_path.stem
            cache_data = np.load(cache_path, allow_pickle=True)
            doc_ids_cached = [str(d) for d in cache_data["doc_ids"]]
            pool: list[tuple[str, str]] = []
            for doc_id in doc_ids_cached:
                try:
                    pool.append((doc_id, docstore.get(doc_id).text))
                except KeyError:
                    pass
            all_candidates[qid] = pool
        print(f"  Pool built: {sum(len(v) for v in all_candidates.values())} docs across "
              f"{len(all_candidates)} queries.")

        if real_b:
            print(f"Resuming Config B: {len(real_b)} queries already scored.")

        for cache_path in all_query_paths:
            qid = cache_path.stem
            if qid in real_b and qid in null_lm:
                continue

            query_text = queries.get(qid, "")
            if not query_text:
                print(f"  [SKIP] {qid}: no query text.")
                continue

            candidates = all_candidates.get(qid, [])
            if not candidates:
                print(f"  [SKIP] {qid}: no candidates.")
                continue

            # Reference docs from all OTHER queries.
            other_pool: list[tuple[str, str]] = [
                doc for other_qid, docs in all_candidates.items()
                if other_qid != qid
                for doc in docs
            ]

            print(f"  Config B qid={qid} ({len(candidates)} docs) …", flush=True)
            with torch.no_grad():
                if qid not in real_b:
                    real_b[qid] = _score_candidates_config_b(
                        extractor, query_text, candidates, layer_static, args.batch_size
                    )
                if qid not in null_lm:
                    null_lm[qid] = _null_lm_scores(
                        extractor, query_text, candidates, other_pool,
                        layer_static, args.batch_size, rng,
                    )

            _save_checkpoint({"real_b": real_b, "null_lm": null_lm})
            print(f"    → saved ({len(real_b)}/{len(all_query_paths)} done).", flush=True)

    # ---- Evaluate ----
    scored_qids = sorted(
        set(real_a) & set(null_a) & set(real_b) & set(null_lm) & set(qrels)
    )
    if not scored_qids:
        print("No fully-scored queries. Exiting.")
        return
    N = len(scored_qids)
    print(f"\nEvaluating {N} queries.")

    # Config A τ (real vs null-query).
    tau_a: dict[str, float] = {}
    for qid in scored_qids:
        docs_q = sorted(real_a[qid].keys())
        if len(docs_q) < 2:
            continue
        t, _ = kendalltau([real_a[qid][d] for d in docs_q],
                          [null_a[qid][d] for d in docs_q])
        tau_a[qid] = float(t)

    # Config B τ (real vs null-N/A): all null scores identical → trivially 0.0.
    # We score {N/A} <eos> {query} ONCE and report τ = 0.0 for all queries.
    tau_b_na: dict[str, float] = {qid: 0.0 for qid in scored_qids}

    # Config B τ (real vs null-LM).
    tau_b_lm: dict[str, float] = {}
    for qid in scored_qids:
        docs_q = sorted(real_b[qid].keys() & null_lm[qid].keys())
        if len(docs_q) < 2:
            continue
        t, _ = kendalltau([real_b[qid][d] for d in docs_q],
                          [null_lm[qid][d] for d in docs_q])
        tau_b_lm[qid] = float(t)

    # NDCG@10 for Config B real.
    real_b_eval = {q: real_b[q] for q in scored_qids}
    qrels_eval = {q: qrels[q] for q in scored_qids}
    ndcg_b = _per_query_ndcg10(real_b_eval, qrels_eval)

    # Wilcoxon: τ_B_lm vs τ_A (is τ_A significantly higher?).
    shared = [q for q in scored_qids if q in tau_a and q in tau_b_lm]
    diff = [tau_a[q] - tau_b_lm[q] for q in shared]
    try:
        if all(d == 0 for d in diff):
            p_lm_vs_a = 1.0
        else:
            _, p_lm_vs_a = wilcoxon(diff, alternative="greater", zero_method="wilcox")
            p_lm_vs_a = float(p_lm_vs_a)
    except Exception:
        p_lm_vs_a = 1.0

    holm = holm_correct({"τ_A > τ_B_lm (architectural vs positional)": p_lm_vs_a})

    # ---- Print report ----
    s_a = _tau_stats(tau_a)
    s_b_lm = _tau_stats(tau_b_lm)

    print(f"\n{'='*70}")
    print(f"  Experiment R — Reversal Test  (TREC DL-19, N={N})")
    print(f"{'='*70}")
    print(f"\n{'Config':<10}  {'Null':<22}  {'τ median':>9}  {'τ mean':>9}  "
          f"{'Q25':>8}  {'Q75':>8}")
    print(f"  {'-'*66}")
    print(f"  {'A':<8}  {'null-query (\"N/A\")':<22}  {s_a['median']:>9.4f}  "
          f"{s_a['mean']:>9.4f}  {s_a['q25']:>8.4f}  {s_a['q75']:>8.4f}")
    print(f"  {'B':<8}  {'null-doc (\"N/A\") [trivial]':<22}  {'0.0000':>9}  "
          f"{'0.0000':>9}  {'0.0000':>8}  {'0.0000':>8}  ← all scores tied")
    print(f"  {'B':<8}  {'null-doc (LM-matched)':<22}  {s_b_lm['median']:>9.4f}  "
          f"{s_b_lm['mean']:>9.4f}  {s_b_lm['q25']:>8.4f}  {s_b_lm['q75']:>8.4f}")

    tau_diff_median = (s_a["median"] or 0) - (s_b_lm["median"] or 0)
    print(f"\nτ_A − τ_B_lm  =  {(s_a['median'] or 0):.4f} − {(s_b_lm['median'] or 0):.4f}"
          f"  =  {tau_diff_median:.4f}")

    if tau_diff_median < 0.05:
        verdict = "ARCHITECTURAL / recurrence-intrinsic  (τ_B_lm ≈ τ_A)"
    elif tau_diff_median < 0.20:
        verdict = "AMBIGUOUS  (modest gap; inspect IQR and per-query distribution)"
    else:
        verdict = "POSITIONAL / causal-masking artifact  (τ_B_lm ≪ τ_A)"
    print(f"Verdict: {verdict}")

    print(f"\nHolm-corrected Wilcoxon (N={len(shared)}, α=0.05):")
    for name, res in holm.items():
        star = "✓ reject H0" if res["reject_H0"] else "  retain H0"
        print(f"  {star}  {name}  p={res['p_raw']:.4f}")

    ndcg_b_mean = float(np.mean(list(ndcg_b.values()))) if ndcg_b else float("nan")
    print(f"\nConfig B real NDCG@10 = {ndcg_b_mean:.4f}  "
          f"(informationally; not the primary metric for Experiment R)")

    print(f"\nNote: all conclusions scoped to this prompting/probing setup "
          f"(spec §Claim-hygiene).")
    print(f"{'='*70}\n")

    # ---- Write results ----
    results = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "config_a_tau": _tau_stats(tau_a),
        "config_b_tau_na_trivial": {"median": 0.0, "mean": 0.0, "note": "all null scores tied"},
        "config_b_tau_lm": _tau_stats(tau_b_lm),
        "tau_diff_median_a_minus_b_lm": tau_diff_median,
        "verdict": verdict,
        "holm_tests": holm,
        "config_b_ndcg10_mean": ndcg_b_mean,
        "per_query_ndcg10_b": ndcg_b,
        "n_ref_docs": N_REF,
        "k_match": K_MATCH,
        "rand_seed": args.seed,
    }

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {RESULTS_FILE}")

    # ---- Write ch6_reversal_results.md ----
    _write_md_report(results, N, s_a, s_b_lm, tau_diff_median, verdict, holm, shared)


def _write_md_report(
    results: dict, N: int,
    s_a: dict, s_b_lm: dict,
    tau_diff_median: float,
    verdict: str,
    holm: dict,
    shared: list,
) -> None:
    md = Path("results/ch6_reversal_results.md")
    lines = [
        "# Experiment R — Reversal Test Results",
        "",
        f"Dataset: TREC DL-19 ({N} queries)",
        f"Model: `state-spaces/mamba-370m-hf` (48 layers, all layers, RRF k=60)",
        f"Matrix: B (via fused SSM scan, identical to rung-1/rung-2)",
        f"Normalization: none (raw RRF scores for Config B real; "
        "mean-of-K-raw for null-LM)",
        f"Reference docs: N_REF={N_REF}, K_MATCH={K_MATCH}, seed={results['rand_seed']}",
        "",
        "## Results",
        "",
        "| Config | Null | τ median | τ mean | IQR |",
        "|--------|------|----------|--------|-----|",
        f"| A: {{query}} \\<eos\\> {{doc}}, pool doc | null-query (\"N/A\") "
        f"| {s_a['median']:.4f} | {s_a['mean']:.4f} "
        f"| [{s_a['q25']:.4f}, {s_a['q75']:.4f}] |",
        f"| B: {{doc}} \\<eos\\> {{query}}, pool query | null-doc (\"N/A\") [trivial] "
        f"| 0.0000 | 0.0000 | — |",
        f"| B: {{doc}} \\<eos\\> {{query}}, pool query | null-doc (LM-matched) "
        f"| {s_b_lm['median']:.4f} | {s_b_lm['mean']:.4f} "
        f"| [{s_b_lm['q25']:.4f}, {s_b_lm['q75']:.4f}] |",
        "",
        f"τ_A − τ_B_lm = {tau_diff_median:.4f}",
        "",
        "## Verdict",
        "",
        f"**{verdict}**",
        "",
        "## Statistical test",
        "",
        f"Holm-corrected Wilcoxon signed-rank (N={len(shared)}, α=0.05):",
        "",
    ]
    for name, res in holm.items():
        star = "reject H0" if res["reject_H0"] else "retain H0"
        lines.append(f"- {star}: {name} — p={res['p_raw']:.4f}")
    lines += [
        "",
        "## Scope caveat",
        "",
        "All conclusions are scoped to this prompting-and-probing setup "
        "(`{query} <eos> {doc}` / `{doc} <eos> {query}`, pool second segment, "
        "mamba-370m-hf eager path). "
        "See `docs/causal_mechanism_spec.md` §Claim-hygiene for full scope statement.",
    ]
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines) + "\n")
    print(f"Wrote {md}")


if __name__ == "__main__":
    main()

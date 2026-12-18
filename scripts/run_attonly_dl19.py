"""att-only ablation of LaTIM on TREC DL-19 (docs/attn_only_spec.md).

Scores the **raw implicit-attention** block directly (``cij_att = ‖att‖₂`` over ``d_inner``,
skipping the ``Z/Φ/W_o`` contribution wrapping — ``scorer="attonly"``) and reports the
focused footprint pre-registered in §4 — **not** a full 48-layer sweep (§6):

  * §4a Primary (decisive): **layer 7, real + null ("N/A")** → NDCG@10, MRR@10, Kendall τ
    (real vs null), compared against the LaTIM layer-7 row already in hand
    (NDCG@10=0.0882, MRR@10=0.2554, τ=0.695).
  * §4b Geometry spot-check: **layers {7, 16, 23, 40}, real only** → NDCG@10 only, to verify
    att-only's layerwise signal shape tracks LaTIM's (peak/secondary/trough/peak).

A plain-language verdict is mapped to the §5 outcome table with the thresholds fixed there
(do not move them after seeing results, §7). Every number is reported against its reference
floors: doc-id-random NDCG@10 = 0.0704 (**not** BM25) and Anserini BM25 ≈ 0.506 (§7).

§4c (MS MARCO confirmation) is **gated** — run it only if 4a's τ differs materially from
LaTIM's; this driver prints whether that gate is open but does not run MS MARCO itself.

Reuses the DL-19 data loader, candidate cache, per-query metric helpers, and the
``scorer``-threaded ``score_candidates_per_layer`` from :mod:`scripts.run_latim_dl19`
(no second capture path, no duplicated BM25 reference — §7 hygiene).

Usage::
    python scripts/run_attonly_dl19.py
    python scripts/run_attonly_dl19.py --limit 5            # debug on a few queries
    python scripts/run_attonly_dl19.py --reset --no-null    # geometry-only, fresh

    # Two-GPU sharding (interleaved queries; shard INDEX -> cuda:INDEX under --device auto):
    python scripts/run_attonly_dl19.py --shard 0 2
    python scripts/run_attonly_dl19.py --shard 1 2
    python scripts/run_attonly_dl19.py --merge-shards 2     # combine + evaluate, no model
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scipy.stats import kendalltau

from scripts.run_latim_dl19 import (
    CACHE_DIR,
    DATASET_ID,
    MODEL_NAME,
    NULL_TEXT,
    build_run_for_layers,
    load_dl19_eval_data,
    mean,
    per_query_ndcg10,
    per_query_mrr10,
    score_candidates_per_layer,
)

# §4a/§4b: layer 7 carries the primary comparison + null; {16,23,40} add the geometry check.
PRIMARY_LAYER = 7
GEOMETRY_LAYERS = [7, 16, 23, 40]

RESULTS_FILE = Path("results/latim_attonly_dl19.json")
CHECKPOINT_FILE = Path("results/latim_attonly_dl19_checkpoint.json")

# Reference numbers (§4a / §7), committed before running — never edited post-hoc.
LATIM_L7 = {"NDCG@10": 0.0882, "MRR@10": 0.2554, "tau": 0.695}
DOC_ID_RANDOM_NDCG10 = 0.0704          # the floor to beat (NOT BM25)
BM25_NDCG10 = 0.506                     # Anserini BM25, literature (§7)


# ---------------------------------------------------------------------------
# §5 verdict table — thresholds fixed here, not after seeing results (§7).
# ---------------------------------------------------------------------------


def attonly_verdict(ndcg10: float, tau: float) -> str:
    """Map (att-only layer-7 NDCG@10, τ real-vs-null) to the §5 pre-registered outcome."""
    if ndcg10 <= DOC_ID_RANDOM_NDCG10 + 1e-3:
        return (
            "att matrix carries NO usable relevance signal — NDCG@10 at/below the "
            "doc-id-random floor (0.0704); LaTIM's weak signal is entirely post-att (§5 row 4)."
        )
    if tau < 0.70:
        return (
            "τ matches LaTIM (≈0.695): query signal lives in the att matrix (C·Ā·B̄); the "
            "Z/Φ/W_o contribution wrapping is inert for ranking (§5 row 1 — strongest result)."
        )
    if tau >= 0.95:
        return (
            "τ reverts toward the gate baseline (≈0.95): query sensitivity is CREATED by the "
            "contribution wrapping, not the att matrix (§5 row 2)."
        )
    return (
        "τ between 0.70 and 0.95: query sensitivity is partially in the att matrix, partially "
        "in the wrapping — report the split (§5 row 3)."
    )


# ---------------------------------------------------------------------------
# Checkpoint I/O (att-only has its own checkpoint; no sharding — small footprint)
# ---------------------------------------------------------------------------


def _checkpoint_path(shard: tuple[int, int] | None) -> Path:
    if shard is None:
        return CHECKPOINT_FILE
    idx, total = shard
    return CHECKPOINT_FILE.parent / f"{CHECKPOINT_FILE.stem}_s{idx}of{total}.json"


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


def _tau_real_vs_null(
    real_run: dict, null_run: dict, qids: list[str]
) -> float:
    """Median Kendall τ between the real and null per-doc score vectors (spec §6.2)."""
    taus: list[float] = []
    for qid in qids:
        doc_ids_q = sorted(real_run[qid].keys())
        r = [real_run[qid][d] for d in doc_ids_q]
        nz = [null_run[qid][d] for d in doc_ids_q]
        tau, _ = kendalltau(r, nz)
        if tau == tau:  # drop NaN (constant vectors)
            taus.append(float(tau))
    return float(np.median(taus)) if taus else float("nan")


def evaluate(real: dict, null: dict | None, qrels: dict, bm25_run: dict) -> dict:
    """Compute the §4a/§4b att-only report and write RESULTS_FILE."""
    score_null = null is not None
    scored_qids = sorted(set(real) & set(qrels) & set(bm25_run))
    if score_null:
        scored_qids = sorted(set(scored_qids) & set(null))
    if not scored_qids:
        print("No scored queries. Exiting.")
        return {}
    qrels_eval = {q: qrels[q] for q in scored_qids}
    bm25_eval = {q: bm25_run[q] for q in scored_qids}
    real_eval = {q: real[q] for q in scored_qids}
    N = len(scored_qids)

    results: dict = {
        "dataset": DATASET_ID,
        "n_queries": N,
        "system": "attonly",
        "scorer": "attonly",
        "config": {
            "primary_layer": PRIMARY_LAYER,
            "geometry_layers": GEOMETRY_LAYERS,
            "cij": "att_l2",  # ℓ₂ over d_inner of the raw att block (not c2 over yij)
            "block": "mean",
            "format": "{query} <eos> {document}",
            "rrf": False,
        },
        "floors": {"doc_id_random_ndcg10": DOC_ID_RANDOM_NDCG10, "bm25_ndcg10": BM25_NDCG10},
        "latim_layer7_reference": LATIM_L7,
    }

    bm25_ndcg = mean(per_query_ndcg10(bm25_eval, qrels_eval))

    # ---- §4a primary comparison at layer 7 (real + null) ----
    real_l7 = build_run_for_layers(real_eval, [PRIMARY_LAYER], "single")
    l7_ndcg = mean(per_query_ndcg10(real_l7, qrels_eval))
    l7_mrr = mean(per_query_mrr10(real_l7, qrels_eval))

    print(f"\n{'='*64}\n  att-only (raw Hidden-Attention) — TREC DL-19 (N={N})\n{'='*64}")
    print(f"\n  Reference floors:  doc-id-random NDCG@10 = {DOC_ID_RANDOM_NDCG10:.4f}   "
          f"BM25 ≈ {BM25_NDCG10:.3f}")
    print(f"  (script BM25 ref on this set: {bm25_ndcg:.4f})\n")
    print(f"  §4a Primary comparison @ layer {PRIMARY_LAYER}")
    print(f"  {'System':<26}  {'NDCG@10':>9}  {'MRR@10':>9}  {'τ(real-null)':>13}")
    print(f"  {'-'*62}")
    print(f"  {'LaTIM (in hand)':<26}  {LATIM_L7['NDCG@10']:>9.4f}  "
          f"{LATIM_L7['MRR@10']:>9.4f}  {LATIM_L7['tau']:>13.4f}")

    results["primary_layer7"] = {
        "real": {"NDCG@10": l7_ndcg, "MRR@10": l7_mrr},
        "bm25_ndcg10_on_set": bm25_ndcg,
    }

    tau_l7 = float("nan")
    if score_null:
        null_eval = {q: null[q] for q in scored_qids}
        null_l7 = build_run_for_layers(null_eval, [PRIMARY_LAYER], "single")
        null_ndcg = mean(per_query_ndcg10(null_l7, qrels_eval))
        null_mrr = mean(per_query_mrr10(null_l7, qrels_eval))
        tau_l7 = _tau_real_vs_null(real_l7, null_l7, scored_qids)
        null_frac = null_mrr / l7_mrr if l7_mrr > 0 else float("nan")

        print(f"  {'att-only (real query)':<26}  {l7_ndcg:>9.4f}  {l7_mrr:>9.4f}  "
              f"{tau_l7:>13.4f}")
        print(f"  {'att-only (null=\"' + NULL_TEXT + '\")':<26}  {null_ndcg:>9.4f}  "
              f"{null_mrr:>9.4f}  {'—':>13}")
        results["primary_layer7"]["null"] = {"NDCG@10": null_ndcg, "MRR@10": null_mrr}
        results["primary_layer7"]["tau_median_real_vs_null"] = tau_l7
        results["primary_layer7"]["null_mrr_frac"] = null_frac
    else:
        print(f"  {'att-only (real query)':<26}  {l7_ndcg:>9.4f}  {l7_mrr:>9.4f}  "
              f"{'(no null)':>13}")
        print("\n  [--no-null] τ not computed; §4a verdict needs the null control.")

    # ---- §4b geometry spot-check (real only, NDCG@10 across {7,16,23,40}) ----
    print(f"\n  §4b Geometry spot-check (real, NDCG@10) — tracks LaTIM's layer shape?")
    geometry: dict[str, float] = {}
    for ell in GEOMETRY_LAYERS:
        run = build_run_for_layers(real_eval, [ell], "single")
        geometry[str(ell)] = mean(per_query_ndcg10(run, qrels_eval))
    best_layer = max(geometry, key=geometry.get)
    for ell in GEOMETRY_LAYERS:
        mark = "  <- att-only peak" if str(ell) == best_layer else ""
        print(f"    layer {ell:>2}:  NDCG@10 = {geometry[str(ell)]:.4f}{mark}")
    print("    (LaTIM shape: 7 strong peak, 16 secondary peak, 23 trough, 40 high peak)")
    results["geometry_ndcg10"] = geometry
    results["geometry_best_layer"] = int(best_layer)

    # ---- §5 verdict + §4c gate ----
    if score_null:
        verdict = attonly_verdict(l7_ndcg, tau_l7)
        print(f"\n  Verdict (§5 table): {verdict}")
        # §4c gate: MS MARCO only if τ differs materially from LaTIM (changes the verdict).
        gate_open = abs(tau_l7 - LATIM_L7["tau"]) >= 0.10
        gate_msg = (
            "OPEN — att-only τ differs materially from LaTIM; §4c MS MARCO confirmation warranted."
            if gate_open
            else "CLOSED — att-only τ reproduces LaTIM (≈0.695); §4c MS MARCO adds nothing (§4c)."
        )
        print(f"  §4c MS MARCO gate: {gate_msg}")
        results["verdict"] = verdict
        results["msmarco_gate_open"] = bool(gate_open)

    print(f"\n  Scope: mamba-370m-hf, eager, {{query}} <eos> {{document}}, ℓ₂(att), mean "
          f"block, no RRF, DL-19 {N}q. Do not overgeneralise (§7).\n{'='*64}\n")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {RESULTS_FILE}")
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--limit", type=int, default=None, help="Cap number of queries (debug).")
    p.add_argument("--no-null", action="store_true",
                   help="Skip the null-query control (geometry-only; no §4a τ verdict).")
    p.add_argument("--reset", action="store_true", help="Ignore checkpoint and restart.")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip scoring; evaluate the existing (merged) checkpoint (no model loaded).")
    p.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "TOTAL"),
                   help="Process shard INDEX of TOTAL (0-based) by interleaving queries. "
                        "Writes to a per-shard checkpoint. With --device auto, shard INDEX "
                        "maps to cuda:INDEX. Run all shards, then --merge-shards TOTAL.")
    p.add_argument("--merge-shards", type=int, metavar="TOTAL",
                   help="Merge TOTAL shard checkpoints and run evaluation. No model is "
                        "loaded; run the scoring shards first.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    score_null = not args.no_null
    shard = tuple(args.shard) if args.shard is not None else None

    print("Loading ir_datasets …")
    dataset, queries, qrels, bm25_run = load_dl19_eval_data()

    # ---- Eval-only: evaluate the (merged) checkpoint without loading the model ----
    if args.eval_only:
        state = load_checkpoint()
        real = state.get("real", {})
        null = state.get("null", {})
        print(f"Eval-only: {len(real)} real / {len(null)} null queries from checkpoint.")
        evaluate(real, null if null else None, qrels, bm25_run)
        return

    # ---- Merge-only: combine shard checkpoints + evaluate (no model) ----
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
        evaluate(real, null if n_null else None, qrels, bm25_run)
        return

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
    print(f"Scoring att-only on {device}: real layers {GEOMETRY_LAYERS}, "
          f"null layer {PRIMARY_LAYER} ({'with' if score_null else 'no'} null control).")

    state = {} if args.reset else load_checkpoint(shard)
    real = state.get("real", {})
    null = state.get("null", {})
    if real:
        print(f"Resuming: {len(real)} queries already scored.")

    def _fetch(qid: str):
        cache_data = np.load(CACHE_DIR / f"{qid}.npz", allow_pickle=True)
        cands: list[tuple[str, str]] = []
        for doc_id in (str(d) for d in cache_data["doc_ids"]):
            try:
                cands.append((doc_id, docstore.get(doc_id).text))
            except KeyError:
                pass
        return cands

    for cache_path in cache_files:
        qid = cache_path.stem
        if qid in real and (not score_null or qid in null):
            continue
        query_text = queries.get(qid, "")
        if not query_text:
            print(f"  [SKIP] {qid}: no query text.")
            continue
        candidates = _fetch(qid)
        if not candidates:
            print(f"  [SKIP] {qid}: no docs fetched.")
            continue

        print(f"  Scoring qid={qid} ({len(candidates)} docs) …", flush=True)
        if qid not in real:
            real[qid] = score_candidates_per_layer(
                model, tokenizer, query_text, candidates, GEOMETRY_LAYERS,
                cij_method="c2", block_mode="mean", topk=5,
                max_length=args.max_length, document_first=False, device=device,
                scorer="attonly",
            )
        if score_null and qid not in null:
            # Null only needs the primary layer for the §4a τ control.
            null[qid] = score_candidates_per_layer(
                model, tokenizer, NULL_TEXT, candidates, [PRIMARY_LAYER],
                cij_method="c2", block_mode="mean", topk=5,
                max_length=args.max_length, document_first=False, device=device,
                scorer="attonly",
            )
        save_checkpoint({"real": real, "null": null}, shard)

    # ---- Evaluate (single-process / no-shard run only) ----
    if shard is not None:
        print(f"\nShard {shard[0]}/{shard[1]} done. "
              f"Run with --merge-shards {shard[1]} to evaluate.")
        return
    evaluate(real, null if score_null else None, qrels, bm25_run)


if __name__ == "__main__":
    main()

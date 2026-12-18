"""Experiment R — Config B null-query row.

Config B with the query replaced by "N/A":  {document} <eos> N/A, pool the "N/A" span.
Unlike the trivial null-doc ("N/A" <eos> {query}), this varies per document, so it
tests whether the reversed-order ranking depends on the query at all.

Scoring reuses run_experiment_r.py verbatim (same tokenization, fused scan, RRF k=60
over all 48 layers); only the second-segment text changes.

Usage::
    python scripts/run_experiment_r_nullquery.py [--batch-size 32] [--device cuda:0]
    # 2-GPU: --shard 0 --n-shards 2 / --shard 1 --n-shards 2, then --eval-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytrec_eval
import torch
from scipy.stats import kendalltau, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_experiment_r as R  # noqa: E402
from mamba_reranker.extractor import MambaProjectionExtractor  # noqa: E402

CHECKPOINT_FMT = "results/experiment_r_nullquery_checkpoint{suffix}.json"
RESULTS_FILE = Path("results/experiment_r_nullquery.json")


def _ckpt_path(shard: int | None) -> Path:
    return Path(CHECKPOINT_FMT.format(suffix="" if shard is None else f"_shard{shard}"))


def _load_all_checkpoints() -> dict[str, dict[str, float]]:
    merged: dict[str, dict[str, float]] = {}
    for p in sorted(Path("results").glob("experiment_r_nullquery_checkpoint*.json")):
        with open(p) as f:
            merged.update(json.load(f))
    return merged


def _metrics(run: dict, qrels: dict, qids: list[str]) -> dict[str, dict[str, float]]:
    """Per-query NDCG@10, MRR@10 (rel>=1) and MRR@10 (rel>=2)."""
    run = {q: run[q] for q in qids}
    top10 = {q: dict(sorted(run[q].items(), key=lambda x: -x[1])[:10]) for q in qids}
    graded = {q: qrels[q] for q in qids}
    binary2 = {q: {d: int(v >= 2) for d, v in qrels[q].items()} for q in qids}
    nd = pytrec_eval.RelevanceEvaluator(graded, {"ndcg_cut.10"}).evaluate(run)
    m1 = pytrec_eval.RelevanceEvaluator(graded, {"recip_rank"}).evaluate(top10)
    m2 = pytrec_eval.RelevanceEvaluator(binary2, {"recip_rank"}).evaluate(top10)
    return {
        "ndcg10": {q: nd[q]["ndcg_cut_10"] for q in qids},
        "mrr10_rel1": {q: m1[q]["recip_rank"] for q in qids},
        "mrr10_rel2": {q: m2[q]["recip_rank"] for q in qids},
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", default="auto")
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def score(args: argparse.Namespace, dataset) -> None:
    ckpt = _ckpt_path(args.shard)
    null_q: dict[str, dict[str, float]] = {}
    if ckpt.exists():
        with open(ckpt) as f:
            null_q = json.load(f)

    paths = sorted(R.CACHE_DIR.glob("*.npz"), key=lambda p: p.name)
    if args.shard is not None:
        paths = paths[args.shard :: args.n_shards]
    print(f"{len(paths)} queries in this shard, {len(null_q)} already scored.", flush=True)

    docstore = dataset.docs_store()
    extractor = MambaProjectionExtractor.from_pretrained(
        "state-spaces/mamba-370m-hf",
        max_length=512,
        separator="<|endoftext|>",
        device=args.device,
        dtype="float32",
        batch_size=args.batch_size,
    )
    layer_static = R._build_layer_static(
        extractor.model, extractor.layer_indices, extractor.device
    )

    for path in paths:
        qid = path.stem
        if qid in null_q:
            continue
        doc_ids = [str(d) for d in np.load(path, allow_pickle=True)["doc_ids"]]
        candidates = []
        for did in doc_ids:
            try:
                candidates.append((did, docstore.get(did).text))
            except KeyError:
                pass
        print(f"  qid={qid} ({len(candidates)} docs) …", flush=True)
        with torch.no_grad():
            null_q[qid] = R._score_candidates_config_b(
                extractor, R.NULL_TEXT, candidates, layer_static, args.batch_size
            )
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        with open(ckpt, "w") as f:
            json.dump(null_q, f)
        print(f"    → saved ({len(null_q)}/{len(paths)}).", flush=True)


def evaluate(dataset) -> None:
    qrels: dict[str, dict[str, int]] = {}
    for qr in dataset.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)

    with open(R.CONFIG_A_CHECKPOINT) as f:
        ckpt_a = json.load(f)
    with open(R.CHECKPOINT_FILE) as f:
        ckpt_b = json.load(f)
    null_q = _load_all_checkpoints()

    runs = {
        "A real  {query}<eos>{doc}": ckpt_a["real"],
        "A null-query {N/A}<eos>{doc}": ckpt_a["null"],
        "B real  {doc}<eos>{query}": ckpt_b["real_b"],
        "B null-doc (LM-matched)": ckpt_b["null_lm"],
        "B null-query {doc}<eos>{N/A}": null_q,
    }
    qids = sorted(set.intersection(*[set(r) for r in runs.values()]) & set(qrels))
    if not qids:
        print("No fully-scored queries yet.")
        return
    print(f"\nEvaluating {len(qids)} queries.\n")

    per_run = {name: _metrics(r, qrels, qids) for name, r in runs.items()}
    print(f"{'Config':32s} {'NDCG@10':>8s} {'MRR@10(r>=1)':>13s} {'MRR@10(r>=2)':>13s}")
    for name, m in per_run.items():
        print(f"{name:32s} {np.mean(list(m['ndcg10'].values())):8.4f} "
              f"{np.mean(list(m['mrr10_rel1'].values())):13.4f} "
              f"{np.mean(list(m['mrr10_rel2'].values())):13.4f}")

    # τ(real B vs null-query B) — the Config B analogue of Config A's τ = 0.9594.
    real_b = ckpt_b["real_b"]
    tau_b_q: dict[str, float] = {}
    for q in qids:
        docs_q = sorted(real_b[q].keys() & null_q[q].keys())
        t, _ = kendalltau([real_b[q][d] for d in docs_q], [null_q[q][d] for d in docs_q])
        tau_b_q[q] = float(t)
    tau_stats = R._tau_stats(tau_b_q)
    print(f"\nτ(B real vs B null-query): median={tau_stats['median']:.4f} "
          f"mean={tau_stats['mean']:.4f} IQR=[{tau_stats['q25']:.4f}, {tau_stats['q75']:.4f}]")

    # Does the real query help in Config B? Paired Wilcoxon on NDCG@10.
    real_nd = per_run["B real  {doc}<eos>{query}"]["ndcg10"]
    null_nd = per_run["B null-query {doc}<eos>{N/A}"]["ndcg10"]
    diffs = [real_nd[q] - null_nd[q] for q in qids]
    p = float(wilcoxon(diffs).pvalue) if any(diffs) else float("nan")
    print(f"NDCG@10 B real − B null-query: mean Δ={np.mean(diffs):+.4f}, Wilcoxon p={p:.4f}")

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump({
            "dataset": R.DATASET_ID,
            "n_queries": len(qids),
            "null_text": R.NULL_TEXT,
            "means": {name: {k: float(np.mean(list(v.values()))) for k, v in m.items()}
                      for name, m in per_run.items()},
            "per_query": per_run,
            "tau_b_real_vs_null_query": tau_stats,
            "ndcg10_real_minus_null_query": {"mean": float(np.mean(diffs)), "wilcoxon_p": p},
        }, f, indent=2)
    print(f"Saved → {RESULTS_FILE}")


def main() -> None:
    args = parse_args()
    import ir_datasets
    dataset = ir_datasets.load(R.DATASET_ID)
    if not args.eval_only:
        score(args, dataset)
    evaluate(dataset)


if __name__ == "__main__":
    main()

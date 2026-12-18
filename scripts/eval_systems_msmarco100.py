"""Evaluate LaTIM, linear probe and SSM-RRF on the 100-query MS MARCO subsample.

Puts every system on the same query set as the BM25 reference in
``docs/bm25_msmarco100_reference.md`` (first 100 files of ``cache/msmarco-dev/``):

  LaTIM   — single layer 7 / 33, scores from ``results/latim_msmarco_checkpoint.json``
  Probe   — layer 7 / 33 held-out 5-fold CV, from ``results/probe_msmarco.json`` and
            ``results/probe_layer33_results.json``.  Those average over the 83 queries with a
            relevant doc in the pool; the other 17 score 0, so the 100-query value is × 83/100.
  RRF     — identity normalizer, k=60, layers [16, 24, 32] (as in eval_mrr100_identity.py),
            for delta_only / C_only / delta_C, on MS MARCO (100 q) and TREC DL-19 (43 q).

Usage::
    python scripts/eval_systems_msmarco100.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ir_datasets

from latim.rerank import combine_layers
from mamba_reranker.evaluator import Evaluator
from mamba_reranker.runner import ScoringRunner

MS_CACHE   = Path("cache/msmarco-dev")
DL19_CACHE = Path("cache/trec-dl-19")
MS_ID      = "msmarco-passage/dev/small"
DL19_ID    = "msmarco-passage/trec-dl-2019/judged"
N_QUERIES  = 100
RRF_LAYERS = [16, 24, 32]
REDUCE     = {"delta": "mean", "B": "l2norm", "C": "l2norm"}
OUT_FILE   = Path("results/systems_msmarco100.json")


def load_qrels(dataset_id: str) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for qr in ir_datasets.load(dataset_id).qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = int(qr.relevance)
    return qrels


def rrf_run(matrices: list[str], cache_dir: Path, qids: list[str]) -> dict:
    cfg = {
        "config_id":    f"id_{'_'.join(matrices)}_16_24_32",
        "matrices":     matrices,
        "reduce":       REDUCE,
        "normalize":    "identity",
        "log_matrices": ["B", "C"],
        "aggregate":    "arithmetic_mean",
        "layers":       RRF_LAYERS,
        "rrf_k":        60,
    }
    return ScoringRunner(cfg, cache_dir).run(qids)


def main() -> None:
    evaluator = Evaluator(mrr_cutoffs=(10, 100), ndcg_cutoffs=(10,))
    ms_qrels = load_qrels(MS_ID)
    qids = [p.stem for p in sorted(MS_CACHE.glob("*.npz"), key=lambda p: p.name)[:N_QUERIES]]
    ms_eval = {q: ms_qrels[q] for q in qids}
    rows: list[dict] = []

    def add(system: str, dataset: str, n: int, agg: dict, note: str = "") -> None:
        row = {"system": system, "dataset": dataset, "n_queries": n,
               **{k: round(float(agg[k]), 4) for k in ("MRR@10", "MRR@100", "NDCG@10") if k in agg},
               "note": note}
        rows.append(row)
        print(f"  {system:<26} {dataset:<10} n={n:<4} " +
              "  ".join(f"{k}={row[k]:.4f}" for k in ("MRR@10", "MRR@100", "NDCG@10") if k in row))

    # ---- LaTIM single layer ----
    real = json.load(open("results/latim_msmarco_checkpoint.json"))["real"]
    missing = [q for q in qids if q not in real]
    assert not missing, f"LaTIM checkpoint lacks {len(missing)} of the 100 queries"
    for ell in (7, 33):
        run = {q: {d: combine_layers({int(k): v for k, v in ls.items()}, [ell], "single")
                   for d, ls in real[q].items()} for q in qids}
        add(f"LaTIM layer {ell}", "MS MARCO", len(qids), evaluator.evaluate(ms_eval, run))

    # ---- Linear probe (reported held-out CV means, rescaled to 100 queries) ----
    p7 = json.load(open("results/probe_layer33_results.json"))
    probe = {
        7:  {"MRR@10": p7["layer_7_mrr100_rerun"]["msmarco"]["mrr10"],
             "MRR@100": p7["layer_7_mrr100_rerun"]["msmarco"]["mrr100"]},
        33: {"MRR@10": p7["layer_33"]["msmarco"]["mrr10"],
             "MRR@100": p7["layer_33"]["msmarco"]["mrr100"]},
    }
    assert abs(probe[7]["MRR@10"] - json.load(open("results/probe_msmarco.json"))
               ["layers"]["7"]["heldout_mrr10_mean"]) < 1e-9
    n_pos = sum(any(ms_qrels[q].get(str(d), 0) >= 1
                    for d in np.load(MS_CACHE / f"{q}.npz", allow_pickle=True)["doc_ids"])
                for q in qids)
    for ell, m in probe.items():
        add(f"Linear probe layer {ell}", "MS MARCO", n_pos, m, "as reported (queries with a positive in pool)")
        add(f"Linear probe layer {ell}", "MS MARCO", len(qids),
            {k: v * n_pos / len(qids) for k, v in m.items()}, f"rescaled: × {n_pos}/{len(qids)}")

    # ---- SSM-RRF, layers [16, 24, 32] ----
    dl19_qrels = load_qrels(DL19_ID)
    dl19_qids = sorted(q for q in dl19_qrels if (DL19_CACHE / f"{q}.npz").exists())
    for matrices in (["delta"], ["C"], ["delta", "C"]):
        name = f"RRF {'+'.join(matrices)} [16,24,32]"
        add(name, "MS MARCO", len(qids), evaluator.evaluate(ms_eval, rrf_run(matrices, MS_CACHE, qids)))
        add(name, "DL-19", len(dl19_qids), evaluator.evaluate(
            {q: dl19_qrels[q] for q in dl19_qids}, rrf_run(matrices, DL19_CACHE, dl19_qids)))

    OUT_FILE.write_text(json.dumps({"ms_qids": qids, "rrf_layers": RRF_LAYERS, "rows": rows}, indent=2))
    print(f"Saved {OUT_FILE}")


if __name__ == "__main__":
    main()

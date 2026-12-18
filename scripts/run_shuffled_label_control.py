"""Shuffled-label control for the linear probe — the null baseline for linear decodability.

The probe reports carry three reference floors (LaTIM, doc-id-random, BM25) and none of them
is the right null for the claim being made. All three are *untrained* references; the probe is
a d_model=1024 readout fit on ~34 (DL-19) / ~80 (MS MARCO) training queries. What that
capacity plus the fold structure buy for free — before any relevance signal enters — is
exactly what an identically-trained probe on permuted labels measures, and nothing else here
measures it.

This matters most on MS MARCO. Its held-out pairwise loss (≈0.49–0.54) sits far below the
chance line ln 2 ≈ 0.693, i.e. the probe *is* linearly decoding something, even though held-out
MRR@10 (≈0.045) is far under BM25's 0.184 — ranking a positive above ~65-70% of a 1000-doc
pool still leaves it near rank 300, nowhere near top-10. So "weak but real signal" and
"artifact of capacity/folds" both predict the observed numbers, and only the shuffled control
separates them. DL-19's held-out loss (≈0.664–0.686) is already at chance, so it is reported
for consistency only — at N=43 it is underpowered and no verdict is drawn from it alone.

Design (docs/shuffled_label_experiment.md §3), all of it aimed at "identical except the labels":

  * **Shuffle within query, training folds only.** :mod:`probe.shuffle` permutes each query's
    label multiset in place of a global permutation, preserving per-query base rate and pair
    count. Held-out folds keep true labels — the question is whether a probe trained on
    destroyed labels can still predict *real* relevance.
  * **Same folds.** ``query_level_folds(qids, n_folds, seed=0)`` — the identical call, on the
    identical qid list, that ``cross_validate`` makes in the real drivers.
  * **Same λ *procedure*, not the same λ.** ``select_l2`` is re-run on the shuffled training
    fold. Freezing the true-label λ would leak true-label information into the null; the
    control must hold the procedure constant, not its output. Inner-CV validation labels are
    shuffled too, which is correct — the inner CV lives entirely inside the training fold.
  * **Same everything else.** Frozen ``mamba-370m-hf`` features straight from the probe cache
    (no model is loaded here), same layers, pooling, probe, optimizer, lr, epochs, probe-init
    seed 0, and the same ``heldout_pairwise_loss``/MRR@10/NDCG@10 functions the real drivers
    call. Permutation seeds are separate from the probe-init seed and are logged.

:func:`cross_validate_condition` re-implements ``probe.cv.cross_validate``'s outer loop rather
than calling it, because ``cross_validate`` derives its held-out loss set from the same
``queries`` map it trains on (``cv.py:234``) — passing shuffled data in would shuffle the
held-out labels too. It reuses ``select_l2``/``train_probe``/``heldout_pairwise_loss``
unchanged, and ``test_shuffled_control_identity_matches_cross_validate`` pins it to
``cross_validate`` bit-for-bit under the identity permutation so the two cannot drift.

No existing probe code path is modified; no existing run changes behaviour.

Usage::
    python scripts/run_shuffled_label_control.py --dataset msmarco            # primary
    python scripts/run_shuffled_label_control.py --dataset msmarco --n-seeds 1 --layers 7
    python scripts/run_shuffled_label_control.py --dataset dl19               # consistency only
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from probe.cv import L2_GRID, FoldResult, query_level_folds, select_l2
from probe.linear_probe import QueryData, heldout_pairwise_loss, train_probe
from probe.shuffle import shuffle_query_map

N_FOLDS = 5
INNER_FOLDS = 4
N_SEEDS = 5          # spec §3: N ≥ 5 independent permutation seeds, report the distribution
PROBE_SEED = 0       # probe init / fold seed — held constant across conditions

# Chance level for the per-query-normalized pairwise logistic loss. At score ties the loss is
# softplus(0) = ln 2; softplus is convex, so by Jensen any zero-mean score spread scores ≥ this.
# ln 2 is therefore a *lower* bound on the chance loss, and the honest reference line for
# "decoded nothing".
CHANCE_PAIRWISE_LOSS = math.log(2.0)

TRUE = "true_labels"
SHUFFLED = "shuffled_labels"


# ---------------------------------------------------------------------------
# Dataset adapters — the two drivers differ in qrels semantics and primary metric.
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    """Everything the control needs to run one dataset through the existing driver code.

    Attributes:
        name: ``"msmarco"`` or ``"dl19"``.
        metric_name: Primary held-out metric key (``mrr10`` / ``ndcg10``).
        floors: The driver's pre-registered reference floors, carried through for magnitude
            context only — they are NOT the criterion for this control.
        results_stem: Output path stem under ``results/``.
    """

    name: str
    metric_name: str
    floors: dict
    results_stem: str


def load_dataset(name: str, limit: int | None):
    """Build ``(train_by_layer, eval_by_layer, per_fold_metric, spec, config)`` for ``name``.

    Reuses each driver's own ``build_query_data`` and metric helpers verbatim, so the control's
    features, labels, training set, and metric code path are the real run's by construction.
    """
    if name == "msmarco":
        from scripts.run_latim_msmarco import mean, per_query_mrr10
        from scripts.run_probe_msmarco import (
            FLOORS,
            build_query_data,
            load_msmarco_eval_data,
        )
        from probe.features import default_config

        _, _, qrels = load_msmarco_eval_data()
        config = default_config(max_length=512)
        eval_by_layer, train_by_layer = build_query_data(qrels, config, limit)

        def per_fold_metric(run: dict) -> float:
            qrels_fold = {q: qrels[q] for q in run if q in qrels}
            return mean(per_query_mrr10(run, qrels_fold))

        spec = DatasetSpec("msmarco", "mrr10", FLOORS, "probe_shuffled_control_msmarco")
        return train_by_layer, eval_by_layer, per_fold_metric, spec, config

    if name == "dl19":
        from scripts.run_latim_dl19 import load_dl19_eval_data, mean, per_query_ndcg10
        from scripts.run_probe_dl19 import FLOORS, build_query_data
        from probe.features import default_config

        _, _, qrels, _ = load_dl19_eval_data()  # (dataset, queries, qrels, bm25_run)
        config = default_config(max_length=512)
        eval_by_layer, train_by_layer = build_query_data(qrels, config)

        def per_fold_metric(run: dict) -> float:
            qrels_fold = {q: qrels[q] for q in run if q in qrels}
            return mean(per_query_ndcg10(run, qrels_fold))

        spec = DatasetSpec("dl19", "ndcg10", FLOORS, "probe_shuffled_control_dl19")
        return train_by_layer, eval_by_layer, per_fold_metric, spec, config

    raise ValueError(f"Unknown dataset {name!r} (expected 'msmarco' or 'dl19').")


# ---------------------------------------------------------------------------
# The control's outer CV loop (mirrors probe.cv.cross_validate; see module docstring).
# ---------------------------------------------------------------------------


def _subset(queries: dict[str, QueryData], qids: list[str]) -> list[QueryData]:
    """``probe.cv._subset`` — order follows ``qids``, missing qids dropped."""
    return [queries[q] for q in qids if q in queries]


def cross_validate_condition(
    train_true: dict[str, QueryData],
    eval_queries: dict[str, QueryData],
    layer: int,
    folds: list[tuple[list[str], list[str]]],
    *,
    train_labels: dict[str, QueryData] | None = None,
    l2_grid: tuple[float, ...] = L2_GRID,
    inner_folds: int = INNER_FOLDS,
    lr: float = 1e-2,
    epochs: int = 200,
    seed: int = PROBE_SEED,
    device: str = "cpu",
) -> list[FoldResult]:
    """Outer CV for one layer under one label condition (spec §3 constraints).

    Identical to ``probe.cv.cross_validate`` except that the labels used for **training** may
    come from ``train_labels`` while the held-out loss/metric always use ``train_true`` /
    ``eval_queries`` (true labels). With ``train_labels is None`` this reproduces
    ``cross_validate`` exactly — the property ``test_shuffled_control_identity_matches_
    cross_validate`` asserts.

    Args:
        train_true: ``{qid: QueryData}`` with TRUE labels — the held-out loss set, and the
            training set when ``train_labels`` is None.
        eval_queries: ``{qid: QueryData}`` with TRUE labels — held-out metric scoring set
            (full BM25 pool).
        layer: Layer index (reporting only).
        folds: Precomputed ``[(train_qids, test_qids)]`` — the real run's fold assignment.
        train_labels: ``{qid: QueryData}`` with PERMUTED labels for the shuffled condition;
            consulted only for training-fold queries. ``None`` ⇒ true-label condition.
        l2_grid, inner_folds, lr, epochs, seed, device: Held constant across conditions.

    Returns:
        One :class:`~probe.cv.FoldResult` per fold. ``train_loss`` is the fit to whatever
        labels the probe trained on; ``heldout_loss`` is always against true labels.
    """
    train_src = train_true if train_labels is None else train_labels
    out: list[FoldResult] = []
    for train_qids, test_qids in folds:
        train = _subset(train_src, train_qids)        # shuffled in the control condition
        test_loss = _subset(train_true, test_qids)    # TRUE labels — spec §3
        test_eval = _subset(eval_queries, test_qids)  # TRUE labels — spec §3

        best_l2, inner_loss = select_l2(
            train, l2_grid=l2_grid, inner_folds=inner_folds, lr=lr, epochs=epochs,
            seed=seed, device=device,
        )
        probe = train_probe(train, l2=best_l2, lr=lr, epochs=epochs, seed=seed, device=device)

        out.append(
            FoldResult(
                test_qids=list(test_qids),
                l2_selected=best_l2,
                inner_loss_by_l2=inner_loss,
                heldout_scores={q.qid: probe.score_query(q) for q in test_eval},
                train_loss=heldout_pairwise_loss(probe, train),
                heldout_loss=heldout_pairwise_loss(probe, test_loss),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Row emission (§4 table schema) + summary.
# ---------------------------------------------------------------------------


def rows_for_condition(
    folds_result: list[FoldResult],
    per_fold_metric,
    *,
    condition: str,
    layer: int,
    seed: int,
) -> list[dict]:
    """One §4 table row per fold: condition | layer | fold | losses | metric | seed."""
    return [
        {
            "condition": condition,
            "layer": layer,
            "fold": i,
            "train_pairwise_loss": float(f.train_loss),
            "heldout_pairwise_loss": float(f.heldout_loss),
            "heldout_metric": float(per_fold_metric(f.heldout_scores)),
            "l2_selected": f.l2_selected,
            "seed": seed,
        }
        for i, f in enumerate(folds_result)
    ]


def _agg(rows: list[dict]) -> dict:
    """Mean train/held-out loss and held-out metric over a row set (one condition-seed-layer)."""
    return {
        "train_pairwise_loss": float(np.nanmean([r["train_pairwise_loss"] for r in rows])),
        "heldout_pairwise_loss": float(np.nanmean([r["heldout_pairwise_loss"] for r in rows])),
        "heldout_metric": float(np.nanmean([r["heldout_metric"] for r in rows])),
    }


def summarize(rows: list[dict], layers: list[int], spec: DatasetSpec, seeds: list[int]) -> dict:
    """Per-layer comparison: true vs shuffled (mean ± SD across permutation seeds), + gaps.

    The shuffled condition is aggregated **within seed first, then across seeds**, so the
    reported spread is the seed-to-seed spread of the null — the quantity the §4 summary asks
    for — not a pooled fold+seed variance that would understate it.
    """
    summary: dict[str, dict] = {}
    for ell in layers:
        t_rows = [r for r in rows if r["layer"] == ell and r["condition"] == TRUE]
        true_agg = _agg(t_rows)

        per_seed = [
            _agg([r for r in rows if r["layer"] == ell and r["condition"] == SHUFFLED
                  and r["seed"] == s])
            for s in seeds
        ]
        def spread(key: str) -> tuple[float, float]:
            vals = [p[key] for p in per_seed]
            return float(np.mean(vals)), float(np.std(vals))

        sh_metric_mean, sh_metric_sd = spread("heldout_metric")
        sh_hl_mean, sh_hl_sd = spread("heldout_pairwise_loss")
        sh_tl_mean, sh_tl_sd = spread("train_pairwise_loss")

        summary[str(ell)] = {
            "layer": ell,
            "true": {
                **true_agg,
                "train_heldout_gap": true_agg["heldout_pairwise_loss"]
                - true_agg["train_pairwise_loss"],
            },
            "shuffled": {
                "heldout_metric_mean": sh_metric_mean,
                "heldout_metric_sd": sh_metric_sd,
                "heldout_pairwise_loss_mean": sh_hl_mean,
                "heldout_pairwise_loss_sd": sh_hl_sd,
                "train_pairwise_loss_mean": sh_tl_mean,
                "train_pairwise_loss_sd": sh_tl_sd,
                "train_heldout_gap": sh_hl_mean - sh_tl_mean,
                "per_seed_heldout_metric": [p["heldout_metric"] for p in per_seed],
                "per_seed_heldout_pairwise_loss": [p["heldout_pairwise_loss"] for p in per_seed],
            },
            "separation": {
                "heldout_metric_true_minus_shuffled": true_agg["heldout_metric"] - sh_metric_mean,
                "heldout_metric_z_vs_shuffled": (
                    float((true_agg["heldout_metric"] - sh_metric_mean) / sh_metric_sd)
                    if sh_metric_sd > 0 else None
                ),
                "heldout_loss_shuffled_minus_true": sh_hl_mean
                - true_agg["heldout_pairwise_loss"],
                "heldout_loss_z_vs_shuffled": (
                    float((sh_hl_mean - true_agg["heldout_pairwise_loss"]) / sh_hl_sd)
                    if sh_hl_sd > 0 else None
                ),
            },
        }
    return summary


def render_markdown(report: dict) -> str:
    """The §4 deliverable: full row table + per-layer summary, with references labelled."""
    spec_name = report["dataset"]
    metric = report["metric"]
    rows, summ = report["rows"], report["summary"]
    L: list[str] = []
    L.append(f"# Shuffled-label control — {spec_name} (linear probe)\n")
    L.append(f"Permutation seeds: {report['permutation_seeds']}  ·  probe-init seed: "
             f"{report['probe_seed']}  ·  folds: {report['n_folds']}  ·  "
             f"layers: {report['layers']}\n")
    L.append(f"Chance pairwise loss = ln 2 = {CHANCE_PAIRWISE_LOSS:.4f}. "
             f"Reference floors (magnitude context only, NOT this control's criterion): "
             f"{report['floors']}\n")

    L.append("\n## Rows\n")
    L.append(f"| condition | layer | fold | train_pairwise_loss | heldout_pairwise_loss "
             f"| heldout_{metric.upper()} | l2 | seed |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append(
            f"| {r['condition']} | {r['layer']} | {r['fold']} | {r['train_pairwise_loss']:.4f} "
            f"| {r['heldout_pairwise_loss']:.4f} | {r['heldout_metric']:.4f} "
            f"| {r['l2_selected']:g} | {r['seed']} |"
        )

    L.append("\n## Summary (per layer)\n")
    L.append(f"| layer | condition | heldout {metric.upper()} | heldout loss | train loss "
             f"| train→heldout gap |")
    L.append("|---|---|---|---|---|---|")
    for ell in report["layers"]:
        b = summ[str(ell)]
        t = b["true"]
        s = b["shuffled"]
        L.append(
            f"| {ell} | true_labels | {t['heldout_metric']:.4f} "
            f"| {t['heldout_pairwise_loss']:.4f} | {t['train_pairwise_loss']:.4f} "
            f"| {t['train_heldout_gap']:+.4f} |"
        )
        L.append(
            f"| {ell} | shuffled_labels | {s['heldout_metric_mean']:.4f} ± "
            f"{s['heldout_metric_sd']:.4f} | {s['heldout_pairwise_loss_mean']:.4f} ± "
            f"{s['heldout_pairwise_loss_sd']:.4f} | {s['train_pairwise_loss_mean']:.4f} ± "
            f"{s['train_pairwise_loss_sd']:.4f} | {s['train_heldout_gap']:+.4f} |"
        )

    L.append("\n## Separation (true vs its own null)\n")
    L.append(f"| layer | Δ heldout {metric.upper()} | z | Δ heldout loss (shuf−true) | z |")
    L.append("|---|---|---|---|---|")
    for ell in report["layers"]:
        sep = summ[str(ell)]["separation"]
        def fz(v):
            return f"{v:.2f}" if v is not None else "n/a"
        L.append(
            f"| {ell} | {sep['heldout_metric_true_minus_shuffled']:+.4f} "
            f"| {fz(sep['heldout_metric_z_vs_shuffled'])} "
            f"| {sep['heldout_loss_shuffled_minus_true']:+.4f} "
            f"| {fz(sep['heldout_loss_z_vs_shuffled'])} |"
        )
    L.append(f"\n{report['scope_limit']}\n")
    return "\n".join(L)


SCOPE_LIMIT = (
    "**Scope.** This control bounds *linear readout under this experiment's pooling scheme and "
    "probe capacity* — it says nothing about weight-level storage, and a failure to separate "
    "from the null does not license 'the signal is absent from the representation'. If the "
    "true-label probe does not separate from the shuffled control, or if the train→held-out gap "
    "is large in BOTH conditions, the result is a capacity/fold-structure result, not a "
    "representation result. DL-19 (N=43) is underpowered on its own and is reported for "
    "consistency only."
)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(args) -> dict:
    """Run true + shuffled conditions across layers and seeds; write JSON + markdown."""
    import torch

    train_by_layer, eval_by_layer, per_fold_metric, spec, config = load_dataset(
        args.dataset, args.limit
    )
    layers = args.layers if args.layers else list(config.layers)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # The identical fold call the real drivers make, on the identical qid list.
    qids = list(train_by_layer[layers[0]].keys())
    folds = query_level_folds(qids, args.n_folds, seed=PROBE_SEED)
    seeds = list(range(args.n_seeds))

    print(f"\n{'='*72}\n  Shuffled-label control — {spec.name} "
          f"(N={len(eval_by_layer[layers[0]])} queries, {len(qids)} trainable)\n{'='*72}")
    print(f"  Layers {layers} · {args.n_folds} folds · permutation seeds {seeds} "
          f"· probe seed {PROBE_SEED} · device {device}")
    print(f"  Chance pairwise loss = ln 2 = {CHANCE_PAIRWISE_LOSS:.4f}\n")

    rows: list[dict] = []
    for ell in layers:
        print(f"  Layer {ell}: true labels …", flush=True)
        fr = cross_validate_condition(
            train_by_layer[ell], eval_by_layer[ell], ell, folds,
            train_labels=None, lr=args.lr, epochs=args.epochs, device=device,
        )
        rows += rows_for_condition(fr, per_fold_metric, condition=TRUE, layer=ell,
                                   seed=PROBE_SEED)

        for s in seeds:
            print(f"  Layer {ell}: shuffled labels, permutation seed {s} …", flush=True)
            shuffled = shuffle_query_map(train_by_layer[ell], seed=s)
            fr = cross_validate_condition(
                train_by_layer[ell], eval_by_layer[ell], ell, folds,
                train_labels=shuffled, lr=args.lr, epochs=args.epochs, device=device,
            )
            rows += rows_for_condition(fr, per_fold_metric, condition=SHUFFLED, layer=ell,
                                       seed=s)

    report = {
        "dataset": spec.name,
        "system": "linear_probe_shuffled_label_control",
        "metric": spec.metric_name,
        "config": {
            "layers": layers,
            "n_folds": args.n_folds,
            "inner_folds": INNER_FOLDS,
            "l2_grid": list(L2_GRID),
            "lr": args.lr,
            "epochs": args.epochs,
            "probe_seed": PROBE_SEED,
            "permutation_seeds": seeds,
            "shuffle": "within_query_training_folds_only",
            "l2_selection": "re-run per condition (procedure held constant, not lambda)",
            "pooling": config.pooling,
            "post_norm": config.post_norm,
            "n_queries": len(eval_by_layer[layers[0]]),
            "n_trainable_queries": len(qids),
        },
        "layers": layers,
        "n_folds": args.n_folds,
        "probe_seed": PROBE_SEED,
        "permutation_seeds": seeds,
        "chance_pairwise_loss": CHANCE_PAIRWISE_LOSS,
        "floors": spec.floors,
        "rows": rows,
        "summary": summarize(rows, layers, spec, seeds),
        "scope_limit": SCOPE_LIMIT,
    }

    out_json = Path("results") / f"{spec.results_stem}.json"
    out_md = Path("results") / f"{spec.results_stem}.md"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write(render_markdown(report))

    m = spec.metric_name.upper()
    print(f"\n  {'Layer':>5}  {'condition':>16}  {'heldout '+m:>18}  {'heldout loss':>13}  "
          f"{'train loss':>11}")
    print(f"  {'-'*72}")
    for ell in layers:
        b = report["summary"][str(ell)]
        t, s = b["true"], b["shuffled"]
        print(f"  {ell:>5}  {'true_labels':>16}  {t['heldout_metric']:>18.4f}  "
              f"{t['heldout_pairwise_loss']:>13.4f}  {t['train_pairwise_loss']:>11.4f}")
        print(f"  {ell:>5}  {'shuffled_labels':>16}  "
              f"{s['heldout_metric_mean']:>11.4f} ± {s['heldout_metric_sd']:<4.4f}  "
              f"{s['heldout_pairwise_loss_mean']:>13.4f}  {s['train_pairwise_loss_mean']:>11.4f}")
    print(f"\nWrote {out_json}\nWrote {out_md}\n{'='*72}\n")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("msmarco", "dl19"), default="msmarco",
                   help="MS MARCO is primary (spec §4); DL-19 is consistency-only (N=43).")
    p.add_argument("--layers", type=int, nargs="*", default=None,
                   help="Layers to run (default: the pre-declared extraction layers).")
    p.add_argument("--n-seeds", type=int, default=N_SEEDS,
                   help="Permutation seeds (spec §3 requires ≥5).")
    p.add_argument("--n-folds", type=int, default=N_FOLDS)
    p.add_argument("--limit", type=int, default=100, help="MS MARCO query count (spec §4c=100).")
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_seeds < 5:
        print(f"  [WARN] --n-seeds {args.n_seeds} < 5; spec §3 requires ≥5 for a reportable "
              f"null distribution. Use only for smoke runs.")
    run(args)


if __name__ == "__main__":
    main()

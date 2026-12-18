"""Query-level cross-validation + nested-CV L2 selection (spec §4c, makes 43 queries honest).

The probe has d_model=1024 parameters and ~34 training queries per outer fold — heavy
overfit territory. The CV protocol is what lets a positive result mean "linearly accessible
signal" rather than "43-query memorization":

  * **Outer:** 5-fold leave-N-queries-out at the **query** level (spec §4c). A query's docs
    never straddle the split (``test_query_level_split_no_doc_leak``). Held-out NDCG@10 is
    computed by the driver on the outer fold ONLY.
  * **Inner (nested):** for each outer training set, k-fold again to pick the L2 strength —
    **selected on inner-held-out pairwise LOSS, not NDCG@10** (review C1). NDCG@10 on ~8
    inner queries is too high-variance/discretized to tune on, and tuning the regularizer on
    a held-out *metric* is a soft leak. The outer held-out fold never enters λ selection
    (``test_regularisation_selected_in_nested_cv_only``).

The standardization scaler is re-fit per training fold (outer and inner), never pooled across
the split (review C3/§4b; ``test_scaler_fit_on_train_only`` lives with the probe).

NDCG@10 and the §5 verdict are intentionally NOT here — they live in the driver, which reuses
``run_latim_dl19`` metric helpers so there is a single metric source (spec §4d). This module
returns per-fold held-out *scores*; the driver turns them into runs and NDCG.

Spec: ``docs/spec_lienar_probe_diagnostic.md`` §4c. Plan: ``docs/linear_probe_plan.md`` §4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from probe.linear_probe import (
    QueryData,
    TrainedProbe,
    fit_prepared_grid,
    heldout_pairwise_loss,
    prepare_training,
    train_probe,
)

# Widened L2 grid (review C5): d_model=1024 on ~34 train q/fold may want λ>1; cached features
# make the larger grid free. Pre-declared — not tuned after seeing results.
L2_GRID: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


def query_level_folds(
    qids: list[str], n_folds: int, *, seed: int = 0
) -> list[tuple[list[str], list[str]]]:
    """Partition ``qids`` into ``n_folds`` query-level CV folds (spec §4c).

    Splits are on **query ids** — never documents — so a query's candidate docs cannot
    straddle the train/test boundary. Deterministic given ``seed``.

    Args:
        qids: All query ids.
        n_folds: Number of folds (5 for DL-19's 43 queries).
        seed: Shuffle seed.

    Returns:
        ``[(train_qids, test_qids), ...]`` of length ``n_folds`` (test folds disjoint,
        together covering every qid exactly once).
    """
    rng = np.random.default_rng(seed)
    shuffled = list(qids)
    rng.shuffle(shuffled)
    test_folds = [list(part) for part in np.array_split(np.asarray(shuffled, dtype=object), n_folds)]
    folds: list[tuple[list[str], list[str]]] = []
    for test in test_folds:
        test_set = set(test)
        train = [q for q in qids if q not in test_set]
        folds.append((train, list(test)))
    return folds


def query_level_folds_stratified(
    qids: list[str], strat: dict[str, float], n_folds: int, *, seed: int = 0
) -> list[tuple[list[str], list[str]]]:
    """Query-level folds balanced on a per-query ``strat`` value (Task C stratified CV).

    Sorts queries by ``strat`` (random tie-break for determinism) and round-robins them into
    folds, so each fold receives a representative spread of the stratification variable rather
    than a random clump. Used to balance a *rankable-query minority* across folds so no held-out
    fold collapses to floor by accident (the DL-19 bimodality). Splits remain at the query level.

    Args:
        qids: All query ids.
        strat: ``{qid: value}`` to stratify on (e.g. per-query rankability).
        n_folds: Number of folds.
        seed: Tie-break/shuffle seed.

    Returns:
        ``[(train_qids, test_qids), ...]`` — a query-level partition balanced on ``strat``.
    """
    rng = np.random.default_rng(seed)
    order = sorted(qids, key=lambda q: (strat.get(q, 0.0), rng.random()))
    test_folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, q in enumerate(order):
        test_folds[i % n_folds].append(q)  # round-robin over the stratified order
    folds: list[tuple[list[str], list[str]]] = []
    for test in test_folds:
        test_set = set(test)
        folds.append(([q for q in qids if q not in test_set], list(test)))
    return folds


def _subset(queries: dict[str, QueryData], qids: list[str]) -> list[QueryData]:
    return [queries[q] for q in qids if q in queries]


def select_l2(
    train_queries: list[QueryData],
    *,
    l2_grid: tuple[float, ...] = L2_GRID,
    inner_folds: int = 4,
    lr: float = 1e-2,
    epochs: int = 200,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[float, dict[float, float]]:
    """Pick L2 by nested CV on inner-held-out **pairwise loss** (review C1).

    For each candidate λ, run an inner k-fold over the *training* queries, train on inner-train
    and measure inner-held-out pairwise loss (the training objective — NOT NDCG@10), average
    across inner folds, and choose the λ with the lowest mean loss. The outer held-out fold is
    never touched here.

    Args:
        train_queries: The outer training fold's queries.
        l2_grid: Candidate L2 strengths (pre-declared, review C5).
        inner_folds: Inner k for the nested CV.
        lr, epochs, seed: Passed through to :func:`probe.linear_probe.train_probe`.

    Returns:
        ``(best_l2, {l2: mean_inner_heldout_loss})``.
    """
    inner_qids = [q.qid for q in train_queries]
    by_qid = {q.qid: q for q in train_queries}
    k = min(inner_folds, len(inner_qids))
    inner = query_level_folds(inner_qids, k, seed=seed)

    # Per inner fold: prepare once, then train the whole L2 grid in ONE batched loop
    # (batched-L2 optimization). Bit-identical to per-(L2,fold) sequential training; the win is
    # one 200-epoch loop instead of len(l2_grid) of them, on the cost that dominates.
    losses_by_l2: dict[float, list[float]] = {l2: [] for l2 in l2_grid}
    for tr_qids, va_qids in inner:
        tr = _subset(by_qid, tr_qids)
        va = _subset(by_qid, va_qids)
        try:
            prepared = prepare_training(tr, device)
        except ValueError:  # inner-train fold had no pair → skip this inner fold (every L2)
            continue
        probes = fit_prepared_grid(prepared, l2_grid, lr=lr, epochs=epochs, seed=seed)
        for l2, probe in zip(l2_grid, probes):
            loss = heldout_pairwise_loss(probe, va)
            if loss == loss:  # not NaN (inner-val had at least one pair)
                losses_by_l2[l2].append(loss)
    mean_loss = {
        l2: (float(np.mean(v)) if v else float("inf")) for l2, v in losses_by_l2.items()
    }
    best_l2 = min(mean_loss, key=mean_loss.get)
    return best_l2, mean_loss


@dataclass
class FoldResult:
    """One outer-fold result. NDCG@10 is added later by the driver (outer fold only, C1)."""

    test_qids: list[str]
    l2_selected: float
    inner_loss_by_l2: dict[float, float]
    heldout_scores: dict[str, dict[str, float]]  # {qid: {doc_id: probe_score}}
    train_loss: float
    heldout_loss: float


@dataclass
class CVResult:
    """All outer folds for one layer (spec §4c). Driver maps held-out scores → NDCG@10."""

    layer: int
    n_folds: int
    folds: list[FoldResult] = field(default_factory=list)


def cross_validate(
    queries: dict[str, QueryData],
    layer: int,
    *,
    eval_queries: dict[str, QueryData] | None = None,
    n_folds: int = 5,
    l2_grid: tuple[float, ...] = L2_GRID,
    inner_folds: int = 4,
    lr: float = 1e-2,
    epochs: int = 200,
    seed: int = 0,
    device: str = "cpu",
    outer_folds: list[tuple[list[str], list[str]]] | None = None,
) -> CVResult:
    """Run the full nested CV for one layer (spec §4c).

    For each outer fold: select λ by nested CV on the training queries (inner-held-out loss,
    C1), train the final probe on the whole outer-training fold at that λ, and score the
    outer held-out queries. Returns per-fold held-out **scores** (the driver computes NDCG@10
    on these — outer fold only) plus the train/held-out **loss** gap used for the §5
    overfitting/inconclusive row (review C1).

    The training/loss set (``queries``) and the held-out scoring set (``eval_queries``) may
    differ: on DL-19 the probe trains on **judged** docs (pairs are "drawn from existing
    qrels", spec §4b) but held-out **NDCG@10** is scored over the **full BM25 pool** so the
    number is comparable to LaTIM's 0.0882. When ``eval_queries is None`` both are the same
    set (the synthetic-CV case).

    Args:
        queries: ``{qid: QueryData}`` used for training, inner CV, and the loss gap — on DL-19
            the judged-only subset for this layer.
        layer: Layer index (for reporting).
        eval_queries: ``{qid: QueryData}`` scored on held-out for NDCG@10 — on DL-19 the full
            candidate pool for this layer. Defaults to ``queries``.
        n_folds: Outer fold count.
        l2_grid, inner_folds, lr, epochs, seed: CV/training hyperparameters.

    Returns:
        A :class:`CVResult`.
    """
    if eval_queries is None:
        eval_queries = queries
    qids = list(queries.keys())
    # Outer folds default to a random query-level split; a caller may pass precomputed folds
    # (e.g. stratified on rankability) to balance the held-out groups. Inner CV stays random.
    folds = outer_folds if outer_folds is not None else query_level_folds(qids, n_folds, seed=seed)
    result = CVResult(layer=layer, n_folds=len(folds))
    for train_qids, test_qids in folds:
        train = _subset(queries, train_qids)          # judged-only: training + loss
        test_loss = _subset(queries, test_qids)       # judged-only held-out: loss gap
        test_eval = _subset(eval_queries, test_qids)  # full pool held-out: NDCG@10

        best_l2, inner_loss = select_l2(
            train, l2_grid=l2_grid, inner_folds=inner_folds, lr=lr, epochs=epochs,
            seed=seed, device=device,
        )
        probe = train_probe(train, l2=best_l2, lr=lr, epochs=epochs, seed=seed, device=device)

        heldout_scores = {q.qid: probe.score_query(q) for q in test_eval}
        result.folds.append(
            FoldResult(
                test_qids=list(test_qids),
                l2_selected=best_l2,
                inner_loss_by_l2=inner_loss,
                heldout_scores=heldout_scores,
                train_loss=heldout_pairwise_loss(probe, train),     # train objective for the gap
                heldout_loss=heldout_pairwise_loss(probe, test_loss),
            )
        )
    return result

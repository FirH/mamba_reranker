"""Within-query label permutation — the null baseline for the linear-decodability claim.

The probe's held-out numbers only mean "linearly decodable" if they beat a probe that is
identical in every respect *except* that its training labels carry no information. The
reference floors already attached to the probe reports (LaTIM 0.0882, doc-id-random 0.0704,
BM25) are not that null: none of them is a *trained* d_model=1024 readout fit on ~34-80
queries, so none of them prices in what fold structure plus capacity buy for free.

Two properties make the permutation the right null rather than merely a random one:

  1. **Within-query, not global.** Permuting labels across the whole dataset would also
     destroy each query's label base rate, so the control would be easier to beat for a
     reason that has nothing to do with linear decodability. Permuting *within* a query
     preserves its label multiset exactly — hence identical pair count out of
     :func:`probe.linear_probe.build_pairs` (DL-19's graded multiset survives; MS MARCO's
     single positive just lands on a different pool doc) and identical per-query loss
     normalization. The only thing destroyed is which document carries which label.

  2. **Row order untouched.** ``features``/``doc_ids`` keep their order and their pairing;
     only ``labels`` moves. So the standardization scaler, which is fit on features alone,
     is bit-identical between conditions — the control cannot differ through the scaler.

Applied to **training folds only** (the driver's job, not this module's): the question is
whether a probe trained on destroyed labels can still predict *real* relevance, so held-out
folds must keep true labels.

Spec: ``docs/shuffled_label_experiment.md``. Consumed by
``scripts/run_shuffled_label_control.py``.
"""

from __future__ import annotations

import numpy as np

from probe.linear_probe import QueryData


def shuffle_labels_within_query(q: QueryData, rng: np.random.Generator) -> QueryData:
    """Return a copy of ``q`` with its labels permuted within the query (features untouched).

    The returned :class:`~probe.linear_probe.QueryData` shares ``qid``/``doc_ids``/``features``
    row order with ``q`` and carries a permutation of ``q.labels``. The label multiset is
    preserved exactly, so ``build_pairs`` yields the same number of pairs as the true-label
    condition — the control differs from the real probe in *which* doc holds which label and
    in nothing else.

    Args:
        q: The query's true-label data.
        rng: Seeded generator; the caller owns seed bookkeeping so a permutation is
            reproducible from its logged seed.

    Returns:
        A new ``QueryData`` with permuted labels. ``q`` is not mutated.
    """
    labels = np.asarray(q.labels)
    return QueryData(
        qid=q.qid,
        doc_ids=list(q.doc_ids),
        features=q.features,          # same array: features are identical by construction
        labels=rng.permutation(labels),
    )


def shuffle_query_map(
    queries: dict[str, QueryData], *, seed: int
) -> dict[str, QueryData]:
    """Permute labels within every query in ``queries`` under permutation ``seed``.

    The permutation is drawn once per ``(seed, qid)`` — iteration is over **sorted** qids so
    a given seed defines the same permutation regardless of dict insertion order (feature
    cache glob order must not leak into the null). This makes "permutation seed s" a property
    of the dataset, not of the fold: the driver applies the result to whichever queries land
    in a training fold and restores true labels on held-out.

    Args:
        queries: ``{qid: QueryData}`` with true labels.
        seed: Permutation seed (logged in the report; distinct from the probe init seed,
            which stays fixed so probe initialization is held constant across conditions).

    Returns:
        A new ``{qid: QueryData}`` with permuted labels. ``queries`` is not mutated.
    """
    rng = np.random.default_rng(seed)
    return {qid: shuffle_labels_within_query(queries[qid], rng) for qid in sorted(queries)}

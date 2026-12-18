"""Tests for the repeated-seed stability analysis (docs/fold_composition_plan.md Task C).

Pins the disentangling logic: a query that is at-floor in every seed is `stable_hard` and the
layer reads as "follows queries"; a query that bounces is `variable` and (when hard queries are
absent) reads as "seed-unstable".
"""

from __future__ import annotations

from scripts.repeated_seed_cv_dl19 import analyze_query_stability, parse_seeds


def test_parse_seeds() -> None:
    assert parse_seeds("10") == list(range(10))
    assert parse_seeds("0-5") == [0, 1, 2, 3, 4]
    assert parse_seeds("0,3,7") == [0, 3, 7]


def test_stable_hard_vs_variable() -> None:
    # q_hard: at/below floor (0.0704) in every seed → query-intrinsic hardness.
    # q_good: clears LaTIM (0.0882) in every seed.
    # q_var:  bounces floor↔signal → variable (fold-luck).
    ndcg = {
        "q_hard": [0.01, 0.02, 0.0, 0.03, 0.01],
        "q_good": [0.13, 0.15, 0.12, 0.16, 0.14],
        "q_var": [0.01, 0.15, 0.02, 0.16, 0.01],
    }
    a = analyze_query_stability(ndcg)
    assert a["per_query"]["q_hard"]["floor_rate"] == 1.0
    assert a["per_query"]["q_good"]["signal_rate"] == 1.0
    assert "q_hard" in a["stable_hard_qids"]
    assert a["n_stable_hard"] == 1 and a["n_stable_good"] == 1 and a["n_variable"] == 1


def test_follows_queries_flag() -> None:
    # Many consistently-floor queries → follows_queries True (composition by query).
    hard = {f"h{i}": [0.0, 0.01, 0.02, 0.0, 0.01] for i in range(5)}
    good = {f"g{i}": [0.12, 0.13, 0.14, 0.15, 0.16] for i in range(15)}
    assert analyze_query_stability({**hard, **good})["follows_queries"] is True

    # No stable-hard queries, all bounce → follows_queries False (seed-unstable).
    var = {f"v{i}": [0.01, 0.15, 0.01, 0.16, 0.02] for i in range(20)}
    res = analyze_query_stability(var)
    assert res["n_stable_hard"] == 0 and res["follows_queries"] is False

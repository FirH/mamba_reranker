"""Tests for the fold-composition check (docs/fold_composition_plan.md Task A.5).

  * ``test_fold_map_reproduces_run`` — the fold map reproduces the run's split, and the
    reconstruction-equality guard fires on a deliberate mismatch.
  * ``test_collapsed_partition_from_json`` — the collapsed/signal partition is DERIVED from the
    per-fold NDCG floor membership in `probe_dl19_cv.json`, not hardcoded; default {0,4} matches.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.check_fold_composition import reconstruct_folds, verify_reproduces
from scripts.reclassify_probe_verdict import collapsed_folds_from_json

CV_FILE = Path("results/probe_dl19_cv.json")


def test_fold_map_reproduces_run() -> None:
    qids = [f"q{i}" for i in range(43)]
    n_folds, seed = 5, 0
    fold_map = reconstruct_folds(qids, n_folds, seed)

    # The map derived from the run's splitter/seed reproduces the run (no raise).
    verify_reproduces(fold_map, qids, n_folds, seed)
    # Folds partition every qid exactly once.
    covered = [q for fold in fold_map.values() for q in fold]
    assert sorted(covered) == sorted(qids)

    # Deliberate mismatch → guard fires.
    corrupted = {k: list(v) for k, v in fold_map.items()}
    corrupted[0][0], corrupted[1][0] = corrupted[1][0], corrupted[0][0]  # swap one qid across folds
    with pytest.raises(ValueError):
        verify_reproduces(corrupted, qids, n_folds, seed)

    # Wrong seed also fails to reproduce.
    with pytest.raises(ValueError):
        verify_reproduces(fold_map, qids, n_folds, seed + 1)


def test_collapsed_partition_from_json() -> None:
    # Synthetic: folds 1 and 3 are ≤floor (0.0704) at EVERY layer → derived collapsed = [1,3].
    synthetic = {
        "layers": {
            "7": {"per_fold_ndcg10": [0.12, 0.05, 0.13, 0.04, 0.11], "per_fold_l2": [1, 1, 1, 1, 1]},
            "9": {"per_fold_ndcg10": [0.10, 0.02, 0.14, 0.06, 0.09], "per_fold_l2": [1, 1, 1, 1, 1]},
        }
    }
    assert collapsed_folds_from_json(synthetic) == [1, 3]

    # On the real run JSON the derived collapsed set is {0,4} (the default --collapsed).
    if CV_FILE.exists():
        report = json.load(open(CV_FILE, encoding="utf-8"))
        assert collapsed_folds_from_json(report) == [0, 4]

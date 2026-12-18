"""Tests for the DL-19 probe verdict reclassification (docs/fold_composition_plan.md Task B).

`test_reclassify_matches_prereg` pins the pre-registered §5 outcome on the real run JSON (all
four layers UNDERPOWERED, gate flips to open) plus the two synthetic anchors (all-floor → H1,
all-≥0.30 → H3) so the band logic cannot silently drift.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.reclassify_probe_verdict import (
    H3_BAR,
    classify_layer,
    fold_stability,
    reclassify,
)

REAL_JSON = Path("results/probe_dl19_cv.json")


def test_classify_synthetic_anchors() -> None:
    # All folds at/below floor → H1 (no signal fold).
    assert classify_layer([0.05, 0.05, 0.05, 0.05, 0.05])["label"] == "H1"
    # All folds ≥ 0.30 → H3 (uniform clear of signal AND a near-BM25 peak).
    assert classify_layer([0.35, 0.40, 0.31, 0.33, 0.38])["label"] == "H3"
    # Bimodal straddle (≥1 floor AND ≥2 signal, peak < 0.30) → UNDERPOWERED.
    assert classify_layer([0.007, 0.127, 0.137, 0.127, 0.011])["label"] == "UNDERPOWERED"
    # Uniformly above signal but below H3 bar → PARTIAL (not H3, not H1, not straddle).
    assert classify_layer([0.12, 0.15, 0.13, 0.14, 0.16])["label"] == "PARTIAL"


def test_h3_requires_peak_above_bar() -> None:
    # Every fold ≥ signal but max below the H3 bar must NOT be H3.
    v = [0.20, 0.22, 0.21, 0.20, 0.23]
    assert max(v) < H3_BAR
    assert classify_layer(v)["label"] == "PARTIAL"


def test_fold_stability_detects_shared_collapse() -> None:
    per_fold = {
        "7": [0.007, 0.127, 0.137, 0.127, 0.011],
        "16": [0.006, 0.104, 0.159, 0.131, 0.015],
        "31": [0.021, 0.030, 0.146, 0.129, 0.018],
        "40": [0.049, 0.102, 0.091, 0.106, 0.007],
    }
    l2 = {"7": [1, 10, 10, 10, 1], "16": [10, 10, 10, 10, 1],
          "31": [10, 10, 10, 10, 1], "40": [10, 10, 10, 10, 1]}
    fs = fold_stability(per_fold, l2)
    assert fs["collapsed_at_every_layer"] == [0, 4]  # folds collapsed at EVERY layer


def test_reclassify_matches_prereg() -> None:
    if not REAL_JSON.exists():
        import pytest

        pytest.skip("results/probe_dl19_cv.json not present")
    report = json.load(open(REAL_JSON, encoding="utf-8"))
    corrected = reclassify(report)

    # All four layers straddle → UNDERPOWERED, per the pre-registered bands.
    assert {row["label"] for row in corrected["layers"].values()} == {"UNDERPOWERED"}
    assert corrected["overall_verdict"] == "UNDERPOWERED"
    # The correction flips the MS MARCO gate from closed (H1-mean) to open.
    assert corrected["original_msmarco_gate_open"] is False
    assert corrected["corrected_msmarco_gate_open"] is True
    # Folds 0 and 4 are the all-layer-shared collapse.
    assert corrected["fold_stability"]["collapsed_at_every_layer"] == [0, 4]


def test_reclassify_all_h1_keeps_gate_closed() -> None:
    # A synthetic all-floor run stays H1 with the gate closed (corrected gate matches).
    fake = {
        "msmarco_gate_open": False,
        "layers": {
            str(ell): {"per_fold_ndcg10": [0.05, 0.04, 0.06, 0.05, 0.05],
                       "per_fold_l2": [10, 10, 10, 10, 10]}
            for ell in (7, 16, 31, 40)
        },
    }
    corrected = reclassify(fake)
    assert corrected["overall_verdict"] == "H1"
    assert corrected["corrected_msmarco_gate_open"] is False

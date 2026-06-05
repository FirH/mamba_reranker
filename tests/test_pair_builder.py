"""Unit tests for PairBuilder label-to-pair-type mapping and graded sampling."""

from __future__ import annotations

import pytest

from mamba_reranker.pair_builder import PairBuilder


@pytest.mark.parametrize(
    ("label", "expected"),
    [(0, "negative"), (1, "positive"), (2, "positive"), (3, "positive")],
)
def test_classify_label(label, expected):
    assert PairBuilder.classify_label(label) == expected


def test_build_pair_sets_type_and_fields():
    builder = PairBuilder()
    pos = builder.build_pair("q1", "the query", "d1", "a relevant doc", label=1)
    neg = builder.build_pair("q1", "the query", "d2", "an irrelevant doc", label=0)
    assert pos.pair_type == "positive"
    assert neg.pair_type == "negative"
    assert pos.query_id == "q1"
    assert pos.doc_id == "d1"
    assert pos.label == 1


def test_format_input_uses_separator():
    builder = PairBuilder(separator="<|endoftext|>")
    assert builder.format_input("cats", "felines are cute") == "cats <|endoftext|> felines are cute"


def test_build_graded_one_pair_per_grade():
    builder = PairBuilder(seed=0)
    graded_docs = [
        (0, "d0", "irrelevant"),
        (1, "d1", "somewhat"),
        (2, "d2", "relevant"),
        (3, "d3", "perfect"),
        (3, "d3b", "also perfect"),
    ]
    pairs = builder.build_graded("q1", "the query", graded_docs)
    assert [p.label for p in pairs] == [0, 1, 2, 3]
    assert all(p.pair_type == "graded" for p in pairs)
    assert len(pairs) == 4


def test_build_graded_is_deterministic_with_seed():
    graded_docs = [(3, "d3a", "x"), (3, "d3b", "y"), (3, "d3c", "z")]
    a = PairBuilder(seed=123).build_graded("q", "query", graded_docs)
    b = PairBuilder(seed=123).build_graded("q", "query", graded_docs)
    assert [p.doc_id for p in a] == [p.doc_id for p in b]

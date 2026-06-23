"""Unit tests for scripts/run_experiment_r.py — Experiment R (Reversal test)."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment_r import (
    _fused_scan,
    _null_lm_scores,
    _score_ref_docs_raw,
    _second_segment_mask,
    _tau_stats,
    _token_lengths,
    _tokenize_config_b,
)

# ---------------------------------------------------------------------------
# Tiny fake extractor (no real model needed)
# ---------------------------------------------------------------------------

D_INNER = 8
DT_RANK = 4
D_STATE = 3
SEP_ID = 0          # token id used as separator in tests
PAD_ID = 1

def _make_extractor(max_length: int = 32, device: str = "cpu") -> MagicMock:
    ext = MagicMock()
    ext.separator = "<SEP>"
    ext.max_length = max_length
    ext.device = torch.device(device)
    ext.dt_rank = DT_RANK
    ext.d_state = D_STATE
    ext.layer_indices = [0, 1]

    # Tokenizer: splits on whitespace, assigns fixed ids, pads with PAD_ID.
    def _tokenizer(texts, padding=True, truncation=True,
                   max_length=max_length, return_tensors="pt",
                   add_special_tokens=False):
        if isinstance(texts, str):
            texts = [texts]
        ids_list = []
        for t in texts:
            # Map each word to its length mod 100, sep-word → SEP_ID.
            words = t.split()
            ids = []
            for w in words:
                ids.append(SEP_ID if w == "<SEP>" else (len(w) % 97 + 2))
            if truncation:
                ids = ids[:max_length]
            ids_list.append(ids)
        if add_special_tokens:
            # just return lengths, not padded
            return MagicMock(input_ids=ids_list)
        max_len = max(len(ids) for ids in ids_list)
        padded = [ids + [PAD_ID] * (max_len - len(ids)) for ids in ids_list]
        input_ids = torch.tensor(padded, dtype=torch.long)
        attn_mask = (input_ids != PAD_ID).long()
        result = MagicMock()
        result.__getitem__ = lambda self, k: {"input_ids": input_ids,
                                               "attention_mask": attn_mask}[k]
        return result

    ext.tokenizer = MagicMock(side_effect=_tokenizer)
    ext.tokenizer.eos_token_id = SEP_ID

    # tokenizer.encode: just split and map.
    def _encode(text, add_special_tokens=False):
        return [len(w) % 97 + 2 for w in text.split() if w != "<SEP>"]
    ext.tokenizer.encode = _encode

    # _find_sep_batch: find SEP_ID in each row.
    def _find_sep_batch(input_ids):
        positions = []
        for i in range(input_ids.shape[0]):
            sep_pos = (input_ids[i] == SEP_ID).nonzero(as_tuple=True)[0]
            positions.append(int(sep_pos[0]) if len(sep_pos) > 0 else 0)
        return positions
    ext._find_sep_batch = _find_sep_batch

    # _capture: returns random x_proj-like tensors for each layer.
    def _capture(input_ids):
        b, L = input_ids.shape
        storage = {}
        for idx in ext.layer_indices:
            storage[idx] = torch.randn(b, L, DT_RANK + 2 * D_STATE)
        return storage
    ext._capture = _capture

    def _tokenize_batch(query, docs):
        texts = [f"{query} {ext.separator} {doc}" for doc in docs]
        encoded = _tokenizer(texts, return_tensors="pt")
        return encoded["input_ids"], encoded["attention_mask"]
    ext.tokenize_batch = _tokenize_batch

    return ext


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSecondSegmentMask:
    def test_masks_after_sep(self):
        # sep at position 3, seq_len=8, batch=1
        mask = _second_segment_mask(1, 8, [3], [7], torch.device("cpu"))
        assert mask.shape == (1, 8)
        assert mask[0, :4].sum() == 0   # query side (before + sep) = 0
        assert mask[0, 4:7].sum() == 3  # second segment = 1

    def test_batch(self):
        mask = _second_segment_mask(2, 10, [2, 4], [8, 9], torch.device("cpu"))
        assert mask[0, 3:8].sum() == 5   # 3..7 inclusive
        assert mask[1, 5:9].sum() == 4   # 5..8 inclusive

    def test_sep_at_end_fallback(self):
        # sep at last valid position — should not produce empty span
        mask = _second_segment_mask(1, 5, [4], [5], torch.device("cpu"))
        assert mask[0].sum() >= 1


class TestTokenizeConfigB:
    def test_sep_in_second_position(self):
        ext = _make_extractor()
        # doc = "hello world", query = "foo bar"
        input_ids, attn_mask = _tokenize_config_b(ext, ["hello world"], "foo bar")
        # Check that SEP_ID (0) appears between doc tokens and query tokens.
        row = input_ids[0].tolist()
        sep_positions = [i for i, x in enumerate(row) if x == SEP_ID]
        assert len(sep_positions) >= 1, "No separator found in Config B tokenization"

    def test_format_differs_from_config_a(self):
        """Config B tokenization should differ from Config A for same content."""
        ext = _make_extractor()
        doc = "the quick brown fox"
        query = "who jumps"
        # Config A: {query} <SEP> {doc}
        ids_a, _ = ext.tokenize_batch(query, [doc])
        # Config B: {doc} <SEP> {query}
        ids_b, _ = _tokenize_config_b(ext, [doc], query)
        # They should differ (order of content is reversed around sep)
        assert not torch.equal(ids_a, ids_b), \
            "Config A and B tokenizations should differ"


class TestTokenLengths:
    def test_returns_list_of_ints(self):
        ext = _make_extractor()
        texts = ["hello world", "a b c d e"]
        lengths = _token_lengths(ext, texts)
        assert isinstance(lengths, list)
        assert len(lengths) == 2
        assert all(isinstance(l, int) for l in lengths)

    def test_longer_text_gives_more_tokens(self):
        ext = _make_extractor()
        short = "hi"
        long_text = "the quick brown fox jumps over the lazy dog"
        lengths = _token_lengths(ext, [short, long_text])
        assert lengths[1] > lengths[0]


class TestTauStats:
    def test_basic(self):
        s = _tau_stats({"q1": 0.8, "q2": 0.9, "q3": 0.7})
        assert abs(s["median"] - 0.8) < 1e-6
        assert s["q25"] <= s["median"] <= s["q75"]

    def test_empty(self):
        s = _tau_stats({})
        assert s["median"] is None


class TestFusedScan:
    def test_output_shape(self):
        b, L, d_inner, d_state = 3, 16, D_INNER, D_STATE
        delta = torch.rand(b, L, d_inner)
        B_t = torch.randn(b, L, d_state)
        C_t = torch.randn(b, L, d_state)
        A = -torch.rand(d_inner, d_state)
        mask = torch.ones(b, L)
        out = _fused_scan(delta, B_t, C_t, A, mask)
        assert out.shape == (b,)

    def test_zero_mask_gives_zero_score(self):
        b, L, d_inner, d_state = 2, 8, D_INNER, D_STATE
        delta = torch.rand(b, L, d_inner)
        B_t = torch.randn(b, L, d_state)
        C_t = torch.randn(b, L, d_state)
        A = -torch.rand(d_inner, d_state)
        mask = torch.zeros(b, L)
        out = _fused_scan(delta, B_t, C_t, A, mask)
        # mask.sum(-1).clamp(min=1) = 1 → score_sum / 1 = 0
        assert (out == 0).all()


class TestNullLmScores:
    """Verify null-LM score computation produces one value per candidate."""

    def _make_layer_static(self):
        static = {}
        for idx in [0, 1]:
            A = -torch.rand(D_INNER, D_STATE)
            w = torch.randn(D_INNER, DT_RANK)
            b = torch.zeros(D_INNER)
            static[idx] = (A, w, b)
        return static

    def test_returns_one_score_per_candidate(self):
        ext = _make_extractor()
        layer_static = self._make_layer_static()
        rng = random.Random(0)

        candidates = [(f"d{i}", f"doc text number {i} with some words") for i in range(5)]
        other_pool = [(f"r{j}", f"reference document {j} has content") for j in range(50)]

        scores = _null_lm_scores(
            ext, "test query text", candidates, other_pool,
            layer_static, batch_size=4, rng=rng,
        )
        assert set(scores.keys()) == {d for d, _ in candidates}
        assert all(isinstance(v, float) for v in scores.values())

    def test_scores_vary_across_candidates_of_different_lengths(self):
        """Candidates with different token lengths should get different null scores."""
        ext = _make_extractor()
        layer_static = self._make_layer_static()
        rng = random.Random(42)

        # Make candidates with clearly different lengths.
        candidates = [
            ("short", "hi"),
            ("medium", "the quick brown fox jumps over"),
            ("long", " ".join(["word"] * 40)),
        ]
        other_pool = [
            (f"r{j}", " ".join(["ref"] * (j % 20 + 1))) for j in range(60)
        ]
        scores = _null_lm_scores(
            ext, "query text", candidates, other_pool,
            layer_static, batch_size=8, rng=rng,
        )
        values = list(scores.values())
        # With different lengths, K_MATCH closest refs differ → scores differ.
        assert not all(abs(v - values[0]) < 1e-9 for v in values), \
            "Expected varied null-LM scores for candidates of different lengths"

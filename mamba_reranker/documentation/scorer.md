# scorer.py

This module bridges the low-level `MambaProjectionExtractor` and the high-level ranking
pipeline. `DocumentScorer` iterates over a list of candidate documents for a single query,
calls the extractor once per candidate, and accumulates `CandidateScore` objects.
`PerMatrixRanker` then converts those scores into per-matrix rank lists, one list each for
`Δ_t`, `B_t`, and `C_t`. These rank lists are the direct inputs to `ReciprocalRankFusion` in
`rrf.py`. Keeping scoring and ranking as separate classes allows the ablation runner to
reuse rank lists without re-running the model.

---

## `CandidateScore`

```python
@dataclass
class CandidateScore:
    doc_id, score_delta, score_B, score_C
```

A lightweight, immutable record of the three scalar scores produced by `MambaProjectionExtractor`
for a single query-document pair.

**Fields**

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | `str` | Document identifier; used as the key in rank dicts and RRF fusion. |
| `score_delta` | `float` | Mean-pooled, mean-across-rank `Δ_t` score over document-span tokens. |
| `score_B` | `float` | Mean-pooled, L2-normed `B_t` score over document-span tokens. |
| `score_C` | `float` | Mean-pooled, L2-normed `C_t` score over document-span tokens. |

Being a dataclass provides structural equality (`==`) by field values, which is useful in tests
that compare scorer output against expected fixtures.

---

## `DocumentScorer`

Owns a reference to a `MambaProjectionExtractor` and provides a single method that scores all
candidates for one query. Keeping the extractor as a dependency (rather than inheriting from
it) allows swapping in a mock extractor for unit tests.

### `score_candidates()`

```python
def score_candidates(self, query, candidates):
    ...  # one extractor call per candidate
```

Iterates over `candidates` and calls `extractor.score_pair(query, document)` for each,
packaging the returned dict into a `CandidateScore` object.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `query` | `str` | Raw query text shared by all candidates in this call. |
| `candidates` | `list[tuple[str, str]]` | List of `(doc_id, document_text)` pairs to score against the query. |

**Returns** — `list[CandidateScore]`, one per candidate, in the same order as `candidates`.

**Line-by-line notes**

- One `extractor.score_pair()` call per candidate means one forward pass per candidate. Batching
  multiple documents in a single forward pass is intentionally not supported: Mamba's `x_proj`
  output shape depends on `seq_len`, which differs per document. Padding to a common length
  would corrupt the document-span slice (the separator position would shift), so per-candidate
  calls are the correct design.
- The result list preserves input order. Downstream rankers (`PerMatrixRanker`) use `doc_id`
  as the key, not list position, so order does not affect correctness — but preserving it aids
  debugging.

---

## `PerMatrixRanker`

Converts a flat list of `CandidateScore` objects into three separate rank dicts, one per
selectivity matrix. This separation is what enables the fusion ablations in `ablation.py`:
each subset of matrices can be fused independently using only the rank dicts, without
re-running the model.

### `rank_by()`

```python
@staticmethod
def rank_by(scores, descending=True):
    sign = -1.0 if descending else 1.0
    ordered = sorted(scores.items(), key=lambda item: (sign * item[1], item[0]))
    return {doc_id: rank for rank, (doc_id, _) in enumerate(ordered, start=1)}
```

Ranks a `{doc_id: score}` dict and returns a `{doc_id: rank}` dict with 1-based ranks.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `scores` | `dict[str, float]` | Mapping of document ID to scalar score. |
| `descending` | `bool` | If `True` (default), higher scores get lower (better) ranks. |

**Returns** — `dict[str, int]` mapping each `doc_id` to its 1-based rank position.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `sign = -1.0 if descending else 1.0` | Negating the score before sorting is a standard trick to achieve descending order with Python's default ascending `sorted()`, avoiding the need for a `reverse=True` flag that would also reverse the tie-break logic. |
| `key=lambda item: (sign * item[1], item[0])` | The tuple key sorts primarily by `sign * score` (ascending after negation = descending by score) and secondarily by `item[0]` (`doc_id` string, ascending). The secondary sort on `doc_id` is a deterministic tie-break: when two documents share the same score, the lexicographically smaller `doc_id` gets the better rank. This ensures that repeated runs on the same data always produce identical rank lists. |
| `enumerate(ordered, start=1)` | `start=1` makes ranks 1-based. RRF is defined with 1-based ranks (`1/(k + r)` where `r ≥ 1`); a rank of 0 would inflate the RRF contribution for the top document. |

---

### `rank_all()`

```python
def rank_all(self, candidate_scores):
    delta = {c.doc_id: c.score_delta for c in candidate_scores}
    b     = {c.doc_id: c.score_B     for c in candidate_scores}
    c_map = {c.doc_id: c.score_C     for c in candidate_scores}
    return {"rank_delta": self.rank_by(delta), "rank_B": self.rank_by(b), "rank_C": self.rank_by(c_map)}
```

Converts a list of `CandidateScore` objects into three independent rank dicts by calling
`rank_by` once per matrix.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `candidate_scores` | `list[CandidateScore]` | Output of `DocumentScorer.score_candidates()`. |

**Returns** — `dict` with keys `"rank_delta"`, `"rank_B"`, `"rank_C"`, each mapping to a
`{doc_id: int}` rank dict.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `c_map = {c.doc_id: c.score_C ...}` | The variable is named `c_map` rather than `c` to avoid shadowing the loop variable `c` in the outer list comprehension. Using `c` for both the loop variable and the score dict would be a silent bug in older Python versions (and is confusing regardless). |
| Three separate dict comprehensions | Keeping `delta`, `b`, and `c_map` as independent dicts means `rank_by` computes three independent sort orders. Documents absent from one matrix's scores (which should never happen in normal operation but could during testing) would not affect the other matrices' ranks. |

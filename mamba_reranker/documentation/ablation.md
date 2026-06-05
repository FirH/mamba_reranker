# ablation.md

# ablation.py

This module implements the ablation study framework for the thesis. It addresses two
orthogonal questions: (1) which subset of the three selectivity matrices (`Δ_t`, `B_t`, `C_t`)
is necessary and sufficient for the observed ranking quality, and (2) whether the signal is
semantic (query-dependent) or merely positional (document-structure-dependent, independent of
query content). The module provides three experimental setups: fusion ablations over all
seven non-empty subsets of the three matrices, a null-query control that replaces the query
with a meaningless placeholder, and a resampled-query control that averages scores over random
queries from the pool to estimate a query-independent baseline.

---

## `ABLATION_RANKERS`

```python
ABLATION_RANKERS = {
    "delta_only": ["rank_delta"],
    "B_only":     ["rank_B"],
    "C_only":     ["rank_C"],
    "delta_B":    ["rank_delta", "rank_B"],
    "delta_C":    ["rank_delta", "rank_C"],
    "B_C":        ["rank_B",     "rank_C"],
    "full":       ["rank_delta", "rank_B", "rank_C"],
}
```

A module-level constant mapping ablation condition names to the subset of rank-list keys that
RRF should fuse for that condition. The keys match the output of `PerMatrixRanker.rank_all()`.
The seven entries cover all non-empty subsets of `{Δ_t, B_t, C_t}` — the empty set is
excluded because RRF over zero lists is undefined. The `"full"` condition is the baseline
system.

---

## `AblationRunner`

Orchestrates all three types of ablation experiments. Accepts a `DocumentScorer`,
`PerMatrixRanker`, `ReciprocalRankFusion`, and `Evaluator` as constructor dependencies so each
component can be swapped for a mock or alternative implementation independently.

### `_build_run()`

```python
def _build_run(self, per_query_rankings, subset):
    chosen = {name: rankings[name] for name in subset if name in rankings}
    fused = self.rrf.rank(chosen)
```

Constructs a pytrec_eval-format run dict for a single ablation condition by fusing only the
rank lists in `subset`.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `per_query_rankings` | `dict[str, dict[str, dict[str, int]]]` | Outer key: `query_id`. Middle key: rank-list name (`"rank_delta"`, `"rank_B"`, `"rank_C"`). Inner key: `doc_id`, value: 1-based rank. |
| `subset` | `list[str]` | Names of rank lists to include (drawn from `ABLATION_RANKERS` values). |

**Returns** — `dict[str, dict[str, float]]` in pytrec_eval run format: `{query_id: {doc_id: rrf_score}}`.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `chosen = {name: rankings[name] for name in subset if name in rankings}` | The `if name in rankings` guard handles the edge case where a rank list is requested but absent (e.g., a query for which the scorer produced no output for one matrix). Without the guard, a `KeyError` would abort the entire ablation run for a missing rank list. Including the guard means the ablation gracefully degrades to fewer input lists rather than crashing. |

---

### `run_fusion_ablations()`

```python
def run_fusion_ablations(self, per_query_rankings, qrels):
    for name, subset in ABLATION_RANKERS.items():
        run = self._build_run(per_query_rankings, subset)
        table[name] = self.evaluator.evaluate(qrels, run)
```

Iterates over all entries in `ABLATION_RANKERS`, builds a run for each, evaluates it, and
returns a results table.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `per_query_rankings` | `dict` | Per-query rank dicts as produced by `PerMatrixRanker.rank_all()` for each query. |
| `qrels` | `dict[str, dict[str, int]]` | Ground-truth relevance judgements. |

**Returns** — `dict[str, dict[str, float]]` mapping ablation name (e.g., `"delta_only"`) to
the metric dict returned by `Evaluator.evaluate()`.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `for name, subset in ABLATION_RANKERS.items()` | Iterating over the module-level constant guarantees all seven conditions are evaluated in a fixed order. Adding a new ablation condition requires only a new entry in `ABLATION_RANKERS`; no changes to `run_fusion_ablations` are needed. |

---

### `run_null_query()`

```python
def run_null_query(self, scorer, queries_candidates, qrels, null_text="N/A"):
    candidate_scores = scorer.score_candidates(null_text, candidates)
```

Replaces the real query text with a fixed neutral string (`"N/A"` by default) and scores all
candidates under that condition.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `scorer` | `DocumentScorer` | Scoring engine. |
| `queries_candidates` | `dict[str, tuple[str, list]]` | Mapping of `query_id` to `(original_query_text, candidates_list)`. The original query text is discarded. |
| `qrels` | `dict` | Ground-truth relevance judgements. |
| `null_text` | `str` | Replacement query string. Default `"N/A"` mimics the ICR content-free calibration approach (Chen et al. 2025). |

**Returns** — metric dict from `Evaluator.evaluate()` for the null-query run.

**Purpose and interpretation**

If null-query scores are similar to the `"full"` ablation scores, it indicates that the model
is responding to positional or structural features of the document (e.g., document length,
common words at the start of a passage) rather than query-document semantic matching. A
significant drop in null-query performance is evidence that the signal is genuinely
query-conditional.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `scorer.score_candidates(null_text, candidates)` | Passes `null_text` as the query argument to the extractor. The formatted input becomes `"N/A <|endoftext|> {document}"`. Mamba still processes the full sequence and the document-span pooling still starts after the separator, so the architecture is identical — only the query context changes. |

---

### `run_resample_query()`

```python
def run_resample_query(self, scorer, queries_candidates, query_pool, qrels,
                       n_resamples=10, seed=42):
    sampled = rng.sample(query_pool, min(n_resamples, len(query_pool)))
    sums = {doc_id: [0.0, 0.0, 0.0] for doc_id, _ in candidates}
    for sampled_query in sampled:
        for cs in scorer.score_candidates(sampled_query, candidates):
            acc = sums[cs.doc_id]
            acc[0] += cs.score_delta; acc[1] += cs.score_B; acc[2] += cs.score_C
    count = max(1, len(sampled))
    averaged = [CandidateScore(doc_id, acc[0]/count, acc[1]/count, acc[2]/count)
                for doc_id, acc in sums.items()]
```

For each query, scores all candidates against `n_resamples` randomly drawn queries from
`query_pool` (without replacement) and averages the resulting scores. The averaged
`CandidateScore` objects are then ranked and evaluated identically to the standard pipeline.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `scorer` | `DocumentScorer` | Scoring engine. |
| `queries_candidates` | `dict` | Same format as `run_null_query`. |
| `query_pool` | `list[str]` | Pool of query texts to sample from. Typically all query texts in the dataset minus the current query. |
| `qrels` | `dict` | Ground-truth relevance judgements. |
| `n_resamples` | `int` | Number of random queries to average over. Default 10 balances variance reduction against computational cost (10 forward passes per candidate per query). |
| `seed` | `int` | Seed for the local `random.Random` instance; does not touch the global RNG. |

**Returns** — metric dict from `Evaluator.evaluate()` for the resampled-query run.

**Purpose and interpretation**

Averaging over many random queries estimates the expected score of each document under a
query-agnostic prior. If this average closely matches the real query's scores, the selectivity
matrices are insensitive to query identity. A significant difference between the resampled
baseline and the real-query scores is stronger evidence of semantic sensitivity than the
null-query experiment alone (which uses only one artificial query).

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `rng.sample(query_pool, min(n_resamples, len(query_pool)))` | `random.Random.sample` draws without replacement, so each of the `n_resamples` queries is distinct. `min(..., len(query_pool))` prevents `ValueError` from `sample` when the pool is smaller than `n_resamples` (e.g., very small test datasets). |
| `sums = {doc_id: [0.0, 0.0, 0.0] for doc_id, _ in candidates}` | Pre-allocating accumulators keyed by `doc_id` rather than list index avoids subtle bugs if `scorer.score_candidates` ever returns results in a different order than `candidates`. The `[delta, B, C]` layout mirrors the `CandidateScore` field order for clarity. |
| `acc[0] += cs.score_delta; acc[1] += cs.score_B; acc[2] += cs.score_C` | In-place accumulation into the pre-allocated list. Three separate `+=` operations (rather than a list comprehension) are used to avoid creating intermediate objects in the inner loop, which runs `n_resamples × len(candidates)` times and can be hot. |
| `count = max(1, len(sampled))` | Guards against division by zero if `query_pool` is empty and `sampled` is therefore an empty list. In that degenerate case `averaged` returns the zero-initialised `sums`, which will rank all documents equally. The guard prevents a `ZeroDivisionError` that would otherwise crash the entire ablation. |
| `averaged = [CandidateScore(...) for doc_id, acc in sums.items()]` | Reconstructs `CandidateScore` objects from the accumulated averages. These are passed directly to `PerMatrixRanker.rank_all()` and the standard evaluation path, so the resampled-query experiment reuses the full downstream pipeline without modification. |

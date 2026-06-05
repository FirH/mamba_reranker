# rrf.py

This module implements Reciprocal Rank Fusion (RRF) as described in Cormack, Clarke &
Buettcher (2009). RRF is a parameter-light, unsupervised method for combining multiple ranked
lists into a single consensus ranking. In this project it fuses the three per-matrix rank lists
produced by `PerMatrixRanker` (`rank_delta`, `rank_B`, `rank_C`) into a final document
ranking. The only tunable parameter is `k` (default 60), which controls how steeply the score
falls off with rank: larger `k` flattens the curve and reduces sensitivity to top-rank
differences. The class is also the target of fusion ablations in `ablation.py`, where subsets
of the three rank lists are passed to test whether all three matrices contribute independently
to ranking quality.

---

## `ReciprocalRankFusion`

Stateless except for the constant `k`. All methods are pure functions of their inputs.

### `__init__()`

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `k` | `int` | RRF smoothing constant. Default is 60, the value recommended in the original paper based on empirical evaluation across TREC tasks. Smaller `k` (e.g., 1) amplifies differences between rank 1 and rank 2; larger `k` (e.g., 1000) approximates equal weighting of all ranks. |

---

### `fuse()`

```python
def fuse(self, rankings):
    scores = defaultdict(float)
    for doc_ranks in rankings.values():
        for doc_id, rank in doc_ranks.items():
            scores[doc_id] += 1.0 / (self.k + rank)
    return dict(scores)
```

Computes the RRF score for every document that appears in at least one input ranking list.

The RRF formula is:

```
RRF_score(d) = Σ_r  1 / (k + r(d))
```

where the sum is over all ranking lists `r` and `r(d)` is the rank of document `d` in list `r`
(Cormack et al. 2009, Equation 1).

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `rankings` | `dict[str, dict[str, int]]` | Outer key: rank-list name (e.g., `"rank_delta"`). Inner key: `doc_id`. Inner value: 1-based integer rank. Matches the output format of `PerMatrixRanker.rank_all()`. |

**Returns** — `dict[str, float]` mapping `doc_id` to its aggregated RRF score.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `scores = defaultdict(float)` | `defaultdict(float)` initialises missing keys to `0.0`, which is the correct accumulator start for RRF: a document not present in any processed list so far has contributed zero to its total. This avoids an explicit `if doc_id not in scores` check in the inner loop. |
| `for doc_ranks in rankings.values()` | Iterates over the rank-list dicts (ignoring their names). The outer loop body is identical for every rank list, so all three matrices (`Δ_t`, `B_t`, `C_t`) contribute equally by default. Differential weighting would require multiplying `1.0 / (self.k + rank)` by a per-list weight, which is an ablation not implemented here. |
| `scores[doc_id] += 1.0 / (self.k + rank)` | The core RRF accumulation step. Because `rank ≥ 1` and `k ≥ 0`, the denominator is always positive. A document ranked 1st contributes `1/(k+1) ≈ 0.0164` (for `k=60`), while a document ranked 100th contributes `1/160 ≈ 0.00625`. Documents absent from a rank list contribute exactly 0 — they are simply not iterated over, so no penalty is applied, which is the standard RRF convention. |
| `return dict(scores)` | Converts the `defaultdict` to a plain `dict` to prevent accidental implicit key creation by callers who later access the returned object with `[]`. |

---

### `rank()`

```python
def rank(self, rankings):
    scores = self.fuse(rankings)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
```

Fuses the input rankings and returns a sorted list of `(doc_id, rrf_score)` pairs in
descending score order.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `rankings` | `dict[str, dict[str, int]]` | Same format as `fuse()`. |

**Returns** — `list[tuple[str, float]]` sorted by RRF score descending, with `doc_id`
ascending as a tie-break.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `key=lambda item: (-item[1], item[0])` | Negating `item[1]` (the RRF score) achieves descending sort order without `reverse=True`. The secondary sort key `item[0]` (`doc_id`) is ascending and serves as a deterministic tie-break for documents with identical RRF scores, ensuring reproducible output across runs. This mirrors the same tie-break convention used in `PerMatrixRanker.rank_by()` and in `Evaluator._truncate_run()`, maintaining consistency throughout the pipeline. |

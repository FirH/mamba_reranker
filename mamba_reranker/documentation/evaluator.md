# evaluator.py

This module wraps `pytrec_eval` to compute the two primary IR metrics used in the thesis:
NDCG@K (normalised discounted cumulative gain, for graded-relevance experiments) and MRR@K
(mean reciprocal rank, for binary-relevance experiments). A single `Evaluator` instance is
configured once with desired cutoffs and a positive-relevance threshold, then reused across
multiple `(qrels, run)` pairs — for example, across ablation conditions and datasets. The
module handles the mechanical differences between pytrec_eval's measure naming conventions
(`ndcg_cut.10` vs `ndcg_cut_10`) and the binarisation + truncation steps that MRR requires
but NDCG does not.

---

## `Evaluator`

Owns metric cutoffs, the positive threshold, and cached `pytrec_eval.RelevanceEvaluator`
instances for NDCG. MRR evaluators are constructed per call because they depend on a
binarised, per-query view of qrels.

### `__init__()`

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `ndcg_cutoffs` | `list[int]` | Rank cutoffs for NDCG (e.g., `[10, 100]`). |
| `mrr_cutoffs` | `list[int]` | Rank cutoffs for MRR (e.g., `[10, 100]`). Each cutoff is evaluated independently. |
| `positive_threshold` | `int` | Minimum qrel label to count as relevant for MRR binarisation (default 1). Documents with label ≥ `positive_threshold` are set to 1; others to 0. |

---

### `_truncate_run()`

```python
@staticmethod
def _truncate_run(run, k):
    for qid, docs in run.items():
        top = sorted(docs.items(), key=lambda item: (-item[1], item[0]))[:k]
        # keeps top-K; MRR@K is defined only over the first K returned docs
```

Returns a new run dict containing at most `k` documents per query, sorted by descending score
with `doc_id` as a tie-break.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `run` | `dict[str, dict[str, float]]` | Full run: outer key = `query_id`, inner key = `doc_id`, value = score. |
| `k` | `int` | Maximum number of documents to retain per query. |

**Returns** — new `dict[str, dict[str, float]]` with at most `k` entries per query.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `sorted(docs.items(), key=lambda item: (-item[1], item[0]))[:k]` | Sorting before slicing ensures the retained documents are the true top-K by score, not an arbitrary K. The negation trick (`-item[1]`) achieves descending score order with ascending `doc_id` tie-break, consistent with the rest of the pipeline. The slice `[:k]` is applied after sorting so that rank positions 1–K are preserved correctly. |
| Comment: `MRR@K is defined only over the first K returned docs` | This is the key semantic point: unlike NDCG (which pytrec_eval can truncate internally via `ndcg_cut`), `recip_rank` in pytrec_eval does not take a cutoff argument. To compute `recip_rank@K`, the caller must pre-truncate the run to K documents so that any relevant document beyond rank K is not considered. |

---

### `evaluate()`

```python
def evaluate(self, qrels, run):
    # NDCG: pytrec_eval handles graded labels natively
    ndcg_measures = {f"ndcg_cut.{k}" for k in self.ndcg_cutoffs}
    ndcg_per_query = ndcg_evaluator.evaluate(run)
    key = f"ndcg_cut_{k}"   # result key uses underscore

    # MRR: binarize qrels at positive_threshold, then recip_rank on top-K run
    binary_qrels = {qid: {did: int(rel >= self.positive_threshold) ...}}
    truncated = self._truncate_run(run, k)
    mrr_evaluator = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
```

Computes all configured NDCG and MRR metrics and returns them as a flat dict.

**Parameters**

| Name | Type | Description |
|------|------|-------------|
| `qrels` | `dict[str, dict[str, int]]` | Relevance judgements: `{query_id: {doc_id: label}}`. Labels are raw integers (0–3 for TREC DL, 0–1 for MS MARCO). |
| `run` | `dict[str, dict[str, float]]` | System output: `{query_id: {doc_id: score}}`. Higher scores mean higher relevance. |

**Returns** — `dict[str, float]` with keys like `"ndcg@10"`, `"ndcg@100"`, `"mrr@10"`,
`"mrr@100"` and values being macro-averaged (mean over queries) metric values.

**Line-by-line notes**

| Line | Explanation |
|------|-------------|
| `ndcg_measures = {f"ndcg_cut.{k}" for k in self.ndcg_cutoffs}` | pytrec_eval measure names use a dot separator: `ndcg_cut.10`. This is a pytrec_eval API requirement and differs from the underscore used in the result dict keys. Passing the wrong format silently produces empty results. |
| `key = f"ndcg_cut_{k}"` | When reading results back from pytrec_eval, the measure key uses an underscore: `ndcg_cut_10`. This inconsistency (dot in measure spec, underscore in result key) is a documented pytrec_eval quirk. The code explicitly handles both forms to avoid silent key-miss errors. |
| `binary_qrels = {qid: {did: int(rel >= self.positive_threshold) ...}}` | MRR is a binary metric: a document is either relevant or not. Converting qrel labels to 0/1 before passing to pytrec_eval ensures that a TREC DL document with label 2 ("highly relevant") is not counted differently from label 1 ("relevant") when computing `recip_rank`. The threshold is configurable so users can run experiments where only "highly relevant" (label ≥ 2) counts as a positive. |
| `truncated = self._truncate_run(run, k)` | Must be called **before** constructing `mrr_evaluator` and calling `.evaluate()`. If the full run (potentially hundreds of documents) were passed, pytrec_eval would compute reciprocal rank at the actual rank of the first relevant document in the full list, not at its rank within the top-K window. Pre-truncation enforces the MRR@K semantics. |
| `mrr_evaluator = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})` | A new `RelevanceEvaluator` is constructed per cutoff (and potentially per call) because `binary_qrels` are derived from the run's qrels and the truncation is per-K. This is more expensive than reusing a cached evaluator, but the correctness risk of reusing a stale evaluator with wrong qrels outweighs the performance cost. |

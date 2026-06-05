# _common.py

## Module overview

`_common.py` is the shared helper library for all end-to-end run scripts in this project.
It owns every reusable piece of the pipeline: configuration loading, random seeding,
results I/O (CSV writing, console tables), the fully offline smoke fixtures (tiny random
model + synthetic data), the core scoring loop, and the real-data loading path via
`ir_datasets`.

Nothing in this file should be executed directly; it is imported by `run_msmarco.py`,
`run_trecdl19.py`, and the test suite.

---

## Type aliases

```python
QueriesCandidates = dict[str, tuple[str, list[tuple[str, str]]]]
Qrels = dict[str, dict[str, int]]
```

- `QueriesCandidates` maps a `query_id` string to a 2-tuple of `(query_text, candidates)`,
  where `candidates` is a list of `(doc_id, doc_text)` pairs.
- `Qrels` maps a `query_id` to a nested dict of `{doc_id: relevance_label}`.
  Relevance labels are integers (0/1 for MS MARCO binary, 0-3 for TREC DL19 graded).

---

## `load_config()`

**Purpose:** Read a YAML configuration file from disk and return it as a plain Python dict.

**Parameters:**
- `path` (`str | Path`) — path to the YAML config file (typically `configs/default.yaml`).

**Returns:** `dict[str, Any]` — the parsed YAML document.

### Line-by-line notes

```python
with open(path, encoding="utf-8") as handle:
    return yaml.safe_load(handle)
```

- `encoding="utf-8"` — explicit encoding avoids platform-specific default (cp1252 on Windows).
- `yaml.safe_load` — uses the restricted YAML loader that disallows arbitrary Python object
  construction; safe for untrusted config files.

---

## `set_seed()`

**Purpose:** Set the global random seed for Python's `random`, NumPy (if installed), and
PyTorch, so that all random operations (including model weight initialization in smoke mode)
are deterministic across runs.

**Parameters:**
- `seed` (`int`) — the seed value.

**Returns:** `None`

### Line-by-line notes

```python
random.seed(seed)
torch.manual_seed(seed)
```

- `random.seed` — seeds the stdlib PRNG used by `random.shuffle`, `random.choice`, etc.
- `torch.manual_seed` — seeds the CPU and CUDA PRNGs used by PyTorch; ensures model
  weight initialization in `MambaForCausalLM(config)` is the same every run.

```python
try:
    import numpy as np
    np.random.seed(seed)
except ImportError:
    pass
```

- NumPy is a project dependency but this guard makes the function safe to call even in
  minimal environments where NumPy is absent.

---

## `ensure_results_dir()`

**Purpose:** Read `results_dir` from the config dict, create the directory tree if it does
not exist, and return the resolved `Path` object.

**Parameters:**
- `config` (`dict[str, Any]`) — loaded config dict; key `results_dir` is optional and
  defaults to `"results"`.

**Returns:** `Path` — the created (or already existing) results directory.

### Line-by-line notes

```python
results_dir = Path(config.get("results_dir", "results"))
results_dir.mkdir(parents=True, exist_ok=True)
```

- `parents=True` — creates intermediate directories (e.g. `a/b/results`) in one call.
- `exist_ok=True` — does not raise if the directory already exists, making this safe to
  call on every run.

---

## `SmokeTokenizer`

**Purpose:** A minimal, fully offline character-level tokenizer that mimics the
`<|endoftext|>` separator behavior of the real GPT-NeoX tokenizer. It allows the smoke
path to exercise the full pipeline without downloading any tokenizer files.

**Class attributes:**
- `eos_token_id = 0` — token id 0 is permanently reserved as the `<|endoftext|>` separator.
  The real GPT-NeoX tokenizer also uses id 0 for EOS. Setting it to 0 ensures that when
  `MambaProjectionExtractor` scans for the separator token, it finds the same id it would
  see with the real tokenizer.

### `__init__()`

**Parameters:**
- `vocab_size` (`int`, default `256`) — total vocabulary size including the separator id;
  character ids will be mapped into `[1, vocab_size - 1]`.
- `separator` (`str`, default `"<|endoftext|>"`) — the literal separator string used to
  split query from document text.

### `__call__()`

**Purpose:** Tokenize a text string and return a dict of tensors compatible with the
HuggingFace model interface.

**Parameters:**
- `text` (`str`) — the full input string, e.g. `"what is X <|endoftext|> document text"`.
- `max_length` (`int`, default `512`) — maximum number of tokens; excess tokens are dropped
  from the right.
- `truncation` (`bool`, default `True`) — whether to apply `max_length` truncation.
- `return_tensors` (`str`, default `"pt"`) — accepted for API compatibility, but only
  `"pt"` (PyTorch) is actually implemented.

**Returns:** `dict[str, torch.Tensor]` — `{"input_ids": tensor([[...]])}` with shape
`(1, seq_len)`, matching the batch-first format expected by HuggingFace models.

### Line-by-line notes

```python
for i, part in enumerate(text.split(self.separator)):
    if i > 0:
        ids.append(self.eos_token_id)
```

- `text.split(self.separator)` splits on the literal `<|endoftext|>` string.
  If the text is `"query <|endoftext|> doc"`, this yields `["query ", " doc"]`.
- `if i > 0` inserts separator id `0` between parts — exactly once for the standard
  query-document format; handles edge cases where the separator appears more than once
  without inserting duplicate ids at the start.

```python
for ch in part.strip():
    ids.append(1 + (ord(ch) % (self.vocab_size - 1)))
```

- `part.strip()` removes leading/trailing whitespace that the split may leave around the
  separator.
- `ord(ch)` — ASCII/Unicode code point of the character.
- `% (self.vocab_size - 1)` — maps the code point into the range `[0, vocab_size - 2]`.
- `1 + ...` — shifts the range to `[1, vocab_size - 1]`, guaranteeing that id `0` is
  never produced by a regular character; `0` remains exclusively the separator.

```python
if not ids:
    ids = [1]
```

- Guard for empty input strings. A completely empty `ids` list would produce a
  zero-length tensor that causes a shape error inside `MambaForCausalLM`; id `1` is an
  arbitrary safe placeholder.

```python
if truncation and len(ids) > max_length:
    ids = ids[:max_length]
```

- Right-truncation: excess tokens are dropped from the end. This matches the real
  HuggingFace tokenizer's default truncation side and preserves the query tokens at
  the beginning.

---

## `build_smoke_extractor()`

**Purpose:** Instantiate a tiny, randomly-initialized `MambaForCausalLM` paired with a
`SmokeTokenizer` and wrap them in a `MambaProjectionExtractor`. The result is a
fully functional extractor that requires no network access and fits in CPU RAM.

**Parameters:**
- `seed` (`int`, default `42`) — passed to `set_seed()` before model construction to ensure
  repeatable random weights.

**Returns:** `MambaProjectionExtractor`

### Line-by-line notes

```python
config = MambaConfig(
    vocab_size=256,
    hidden_size=64,
    num_hidden_layers=4,
    state_size=16,
    expand=2,
    conv_kernel=4,
)
```

- `hidden_size=64` — intentionally tiny (the real mamba-370m uses 1024); forward passes
  complete in milliseconds on CPU and the model occupies only a few MB of RAM.
- `num_hidden_layers=4` — provides 4 Mamba blocks (layer indices 0–3). The default layer
  selection logic `_default_layer_indices(4)` returns `{4//3=1, 4//2=2, 2*4//3=2}`,
  which deduplicated is `[1, 2]`; both are valid indices in a 4-layer model.
- `state_size=16` — the SSM state dimension `d_state`; controls the sizes of the `B_t`
  and `C_t` splits from `x_proj`. Must match what the extractor reads from
  `model.config`.
- `expand=2`, `conv_kernel=4` — standard Mamba hyperparameters; kept small to match the
  intent of a minimal smoke model.

```python
model = MambaForCausalLM(config)
tokenizer = SmokeTokenizer(vocab_size=256)
return MambaProjectionExtractor(model, tokenizer, max_length=64, device="cpu")
```

- `device="cpu"` — mandatory for the hook-based extraction approach. When using CUDA with
  the `mamba-ssm` package the selective scan is replaced by a fused CUDA kernel that
  bypasses the `x_proj` `nn.Linear` entirely, making the hook unreachable. The CPU path
  always uses the eager HuggingFace Transformers implementation where `x_proj` is a
  hookable module.
- `max_length=64` — short sequences are sufficient for smoke data and keep test runs fast.

---

## `build_synthetic_dataset()`

**Purpose:** Create a small, fully in-memory queries/candidates/qrels dataset for the smoke
path. No files or network access are required.

**Parameters:** None

**Returns:** `tuple[QueriesCandidates, Qrels, list[str]]` — the queries-candidates mapping,
the qrels dict, and a flat list of query strings used by the `resample_query` ablation.

### Line-by-line notes

```python
topics = {
    "q1": ("what is photosynthesis", "plants convert sunlight into chemical energy"),
    ...
}
```

- 4 topics covering science and geography. The relevant document is always the second
  element of the tuple.

```python
distractors = [
    "a recipe for chocolate chip cookies ...",
    ...
]
```

- 5 topically unrelated distractor passages. Each topic gets the same 5 distractors,
  giving 1 relevant + 5 distractors = 6 candidates per query and 24 total forward passes.

```python
candidates = [(f"{qid}_rel", relevant_doc)]
for j, dist in enumerate(distractors):
    candidates.append((f"{qid}_neg{j}", dist))
queries_candidates[qid] = (query, candidates)
```

- `f"{qid}_rel"` — doc_id for the relevant document; unique per topic.
- `f"{qid}_neg{j}"` — doc_ids for distractors; unique per topic to avoid collisions
  in the qrels dict.

```python
qrels[qid] = {f"{qid}_rel": 1}
for j in range(len(distractors)):
    qrels[qid][f"{qid}_neg{j}"] = 0
```

- Binary relevance: the single relevant passage has label `1`; all distractors have `0`.
  This mirrors MS MARCO's binary annotation scheme and allows MRR@K evaluation.

```python
query_pool = [query for query, _ in topics.values()]
```

- Flat list of all 4 query strings. Passed to the `resample_query` ablation, which
  substitutes random queries from this pool to measure sensitivity to query identity.

---

## `run_scoring_pipeline()`

**Purpose:** Iterate over every query in `queries_candidates`, score all of its candidates
using the three selectivity matrices (Δ_t, B_t, C_t), and produce per-query per-matrix
rankings. Also records per-query peak VRAM usage.

**Parameters:**
- `extractor` (`MambaProjectionExtractor`) — the configured extractor (real or smoke).
- `queries_candidates` (`QueriesCandidates`) — the full query/candidate mapping.

**Returns:** `tuple[dict[str, dict[str, dict[str, int]]], list[dict[str, Any]]]`

- `per_query_rankings` — `{query_id: {ranker_name: {doc_id: rank}}}` where `ranker_name`
  is one of `"rank_delta"`, `"rank_B"`, `"rank_C"`.
- `vram_rows` — list of `{"query_id", "num_candidates", "peak_vram_mb"}` dicts, one per
  query.

### Line-by-line notes

```python
scorer = DocumentScorer(extractor)
ranker = PerMatrixRanker()
```

- `DocumentScorer` wraps the extractor and handles the tokenization, hook trigger, and
  pooling for each candidate.
- `PerMatrixRanker` converts raw per-matrix scalar scores into ranked lists.

```python
extractor.reset_peak_memory()
```

- Resets the CUDA peak memory counter **before each query**, not once at the start.
  This means `peak_vram_mb` in the log reflects the maximum memory consumed for that
  single query's candidate set, not the cumulative peak since program start. Useful for
  detecting O(candidates) memory growth.

```python
candidate_scores = scorer.score_candidates(query, candidates)
```

- Returns `{doc_id: {matrix_name: scalar}}`. Each candidate triggers one forward pass
  that is stopped immediately after `x_proj` fires (see `StopForwardException`).

```python
per_query_rankings[qid] = ranker.rank_all(candidate_scores)
```

- `rank_all` produces three separate ranked lists (one per matrix) from the score dict.

```python
vram_rows.append({
    "query_id": qid,
    "num_candidates": len(candidates),
    "peak_vram_mb": round(extractor.peak_memory_mb(), 3),
})
```

- `len(candidates)` is recorded alongside VRAM so memory scaling (MB per candidate) can
  be computed in post-processing.
- `round(..., 3)` — 3 decimal places is sufficient for MB-level precision.

---

## `build_full_run()`

**Purpose:** Fuse the three per-matrix rankings for every query into a single headline
ranked list using Reciprocal Rank Fusion. This is the "full" system that forms the primary
experimental result.

**Parameters:**
- `per_query_rankings` (`dict[str, dict[str, dict[str, int]]]`) — output of
  `run_scoring_pipeline()`.
- `rrf` (`ReciprocalRankFusion`) — the configured RRF instance (with parameter `k`).

**Returns:** `dict[str, dict[str, float]]` — `{query_id: {doc_id: rrf_score}}`.

### Line-by-line notes

```python
chosen = {name: rankings[name] for name in ABLATION_RANKERS["full"]}
```

- `ABLATION_RANKERS["full"]` is defined in `mamba_reranker.ablation` as
  `["rank_delta", "rank_B", "rank_C"]`. Selecting exactly these three rankers forms the
  full (non-ablated) system.
- The dict comprehension picks only the three full-system rankers, not any single-matrix
  ablations that may also be present in `rankings`.

```python
run[qid] = {doc_id: score for doc_id, score in rrf.rank(chosen)}
```

- `rrf.rank(chosen)` yields `(doc_id, rrf_score)` pairs in descending score order.
  Storing as a dict allows `pytrec_eval` to consume it directly.

---

## `format_metrics()`

**Purpose:** Produce a compact single-line string representation of a metrics dict,
ordered by `_METRIC_ORDER`.

**Parameters:**
- `metrics` (`dict[str, float]`) — e.g. `{"MRR@10": 0.3412, "NDCG@10": 0.3899}`.

**Returns:** `str` — e.g. `"MRR@10=0.3412  MRR@100=0.3187  NDCG@10=0.3899  NDCG@100=0.4021"`.

### Line-by-line notes

```python
_METRIC_ORDER = ["MRR@10", "MRR@100", "NDCG@10", "NDCG@100"]
```

- Global constant that defines the canonical display order for all tables and CSV files,
  ensuring consistent column ordering regardless of dict insertion order.

```python
return "  ".join(f"{name}={metrics.get(name, 0.0):.4f}" for name in _METRIC_ORDER)
```

- `metrics.get(name, 0.0)` — gracefully handles missing metric keys (e.g. if only MRR
  cutoffs were computed) by substituting `0.0`.
- `:.4f` — four decimal places, sufficient for MRR/NDCG reporting in IR papers.

---

## `print_metrics_table()`

**Purpose:** Print a titled metrics block to stdout.

**Parameters:**
- `title` (`str`) — label for the block header.
- `metrics` (`dict[str, float]`)

**Returns:** `None`

---

## `print_ablation_table()`

**Purpose:** Print the full ablation table to stdout in a fixed-width aligned format.

**Parameters:**
- `table` (`dict[str, dict[str, float]]`) — `{ablation_name: {metric_name: value}}`.

**Returns:** `None`

### Line-by-line notes

```python
header = f"{'ablation':<16}" + "".join(f"{name:>12}" for name in _METRIC_ORDER)
```

- `{'ablation':<16}` — left-aligns the row label in a 16-character column.
- `{name:>12}` — right-aligns each metric name in a 12-character column so numeric
  values align with their headers.

---

## `write_ablation_csv()`

**Purpose:** Persist the ablation table to a CSV file with columns
`ablation, MRR@10, MRR@100, NDCG@10, NDCG@100`.

**Parameters:**
- `table` (`dict[str, dict[str, float]]`)
- `path` (`str | Path`) — destination CSV path.

**Returns:** `None`

### Line-by-line notes

```python
with open(path, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
```

- `newline=""` — required by the `csv` module on Windows to prevent double `\r\n` line
  endings; `csv.writer` handles its own newline insertion.
- `encoding="utf-8"` — avoids cp1252 encoding on Windows.

```python
writer.writerow([name, *[f"{metrics.get(m, 0.0):.6f}" for m in _METRIC_ORDER]])
```

- Six decimal places in the CSV (vs. four for display) preserves precision for downstream
  statistical analysis.

---

## `write_vram_csv()`

**Purpose:** Persist the per-query VRAM log to a CSV with columns
`query_id, num_candidates, peak_vram_mb`.

**Parameters:**
- `rows` (`list[dict[str, Any]]`) — output from `run_scoring_pipeline()`.
- `path` (`str | Path`)

**Returns:** `None`

---

## `_load_run_file()`

**Purpose:** Parse a TREC-format BM25 run file and return the top-K candidate doc_ids per
query. This is an alternative to the built-in `scoreddocs` for when you have an external
first-stage run file.

**Parameters:**
- `path` (`str | Path`) — path to the TREC run file.
- `top_k` (`int`) — maximum candidates to retain per query.

**Returns:** `dict[str, list[str]]` — `{query_id: [doc_id, ...]}` sorted by descending
score.

### Line-by-line notes

```python
qid, _q0, doc_id, _rank, score, _tag = fields[:6]
```

- TREC run format has exactly 6 space-separated fields per line:
  `qid Q0 docid rank score tag`. `Q0` and `tag` are structural constants that are
  discarded. The `rank` field is also discarded; scores are re-sorted to ensure a
  canonical order independent of what the original run assigned.

```python
if len(fields) < 6:
    continue
```

- Skips blank lines, comment lines, or any malformed entries that do not have all six
  fields; avoids an unpacking `ValueError`.

```python
scored.sort(key=lambda item: (-item[0], item[1]))
```

- Primary sort: descending BM25 score (`-item[0]` negates for descending order with
  the default ascending sort).
- Secondary sort: ascending `doc_id` string for deterministic tie-breaking when two
  documents share the same BM25 score.

```python
candidates[qid] = [doc_id for _score, doc_id in scored[:top_k]]
```

- Discards scores after sorting; only doc_id order matters downstream.
- `[:top_k]` bounds the candidate set to avoid paying the cost of scoring hundreds of
  low-ranked candidates.

---

## `_load_scoreddocs()`

**Purpose:** Load first-stage BM25 candidates directly from the `ir_datasets` dataset
object's built-in `scoreddocs` interface, as an alternative to an external run file.

**Parameters:**
- `dataset` (`Any`) — an `ir_datasets` dataset object.
- `top_k` (`int`)

**Returns:** `dict[str, list[str]]`

### Line-by-line notes

```python
if not dataset.has_scoreddocs():
    raise ValueError(...)
```

- Both `msmarco-passage/dev/small` and `msmarco-passage/trec-dl-2019/judged` expose the
  official BM25 top-1000 run via `scoreddocs_iter()`. Other datasets may not have this;
  the check gives a clear error message rather than an `AttributeError` deep in the stack.

```python
by_query.setdefault(sd.query_id, []).append((float(sd.score), sd.doc_id))
```

- `float(sd.score)` — explicit cast because some `ir_datasets` versions return scores as
  strings rather than floats.

---

## `load_real_queries_candidates()`

**Purpose:** Load the full queries, qrels, and first-stage candidate sets for a real
`ir_datasets` dataset, perform a three-way intersection to keep only processable queries,
and fetch passage text for each candidate from the docstore.

**Parameters:**
- `dataset_id` (`str`) — e.g. `"msmarco-passage/dev/small"`.
- `top_k` (`int`, default `100`) — candidates per query to retrieve.
- `limit` (`int | None`, default `None`) — if set, cap the number of queries after the
  intersection.
- `run_file` (`str | Path | None`, default `None`) — optional TREC run file; if `None`,
  the dataset's built-in `scoreddocs` are used.

**Returns:** `tuple[QueriesCandidates, Qrels, list[str]]`

### Line-by-line notes

```python
queries = {q.query_id: q.text for q in dataset.queries_iter()}
```

- Builds a `dict` from the iterator for O(1) query text lookup by id; the iterator is
  exhausted once and then discarded.

```python
qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)
```

- `setdefault` initializes the inner dict on first encounter, handling the common case
  where a query has multiple relevant documents without explicit existence checks.
- `int(qrel.relevance)` — coerces to int; `ir_datasets` may return relevance as a string
  in some dataset versions.

```python
if run_file is not None:
    candidates = _load_run_file(run_file, top_k)
else:
    candidates = _load_scoreddocs(dataset, top_k)
```

- Explicit priority: a user-supplied run file always takes precedence over the bundled
  scoreddocs. This lets you swap in a custom first-stage retriever without changing
  the code.

```python
docstore = dataset.docs_store()
```

- Constructs (or loads from cache) a pklz4 B-tree index over the ~8.8M MS MARCO passages.
  First call takes several minutes and uses ~3 GB of disk; subsequent calls load the
  existing index in seconds. Enables O(1) passage lookup by `doc_id`.

```python
selected = [qid for qid in qrels if qid in candidates and qid in queries]
```

- Three-way intersection. A query is only processed if:
  1. It has at least one relevance judgment (`qid in qrels`).
  2. The first-stage retriever returned at least one candidate for it (`qid in candidates`).
  3. A query string exists for it (`qid in queries`).
- Iterating over `qrels` (not `queries` or `candidates`) preserves the order of judged
  queries, which matters for `--limit` reproducibility.

```python
if limit is not None:
    selected = selected[:limit]
```

- Applied **before** docstore lookups so that per-doc I/O cost is not paid for queries
  that will be discarded anyway.

```python
try:
    docs.append((doc_id, docstore.get(doc_id).text))
except KeyError:
    continue
```

- Some BM25 candidates retrieved during the original MS MARCO evaluation may not be
  present in the `ir_datasets` corpus (e.g. passages that were subsequently filtered or
  deduplicated). `KeyError` is silently swallowed and the missing passage is skipped
  rather than crashing the entire run.

```python
query_pool = [queries[qid] for qid in selected if qid in queries_candidates]
```

- `queries_candidates` may be a strict subset of `selected` (if some queries had all
  their candidates missing from the docstore). The guard `if qid in queries_candidates`
  keeps `query_pool` aligned with the actual processed queries.

---

## `run_full_experiment()`

**Purpose:** Orchestrate the complete experiment: scoring, headline evaluation, full
ablation suite (per-matrix, per-matrix pairs, null query, resample query), console
reporting, and CSV persistence.

**Parameters:**
- `extractor` (`MambaProjectionExtractor`)
- `queries_candidates` (`QueriesCandidates`)
- `qrels` (`Qrels`)
- `query_pool` (`list[str]`) — query strings for the `resample_query` ablation.
- `config` (`dict[str, Any]`) — loaded YAML config.
- `dataset_label` (`str`) — human-readable name for console output (e.g. `"MS MARCO dev"`).

**Returns:** `dict[str, dict[str, float]]` — the full ablation table.

### Line-by-line notes

```python
rrf = ReciprocalRankFusion(k=config.get("rrf", {}).get("k", 60))
```

- `k=60` is the default RRF smoothing parameter recommended by Cormack et al. (2009).
  Configurable via `config.rrf.k`.

```python
evaluator = Evaluator(
    mrr_cutoffs=tuple(eval_cfg.get("mrr_cutoffs", (10, 100))),
    ndcg_cutoffs=tuple(eval_cfg.get("ndcg_cutoffs", (10, 100))),
)
```

- `tuple(...)` — `Evaluator` expects tuples, but YAML loads sequences as lists; the
  explicit cast bridges the type.
- Default cutoffs `(10, 100)` correspond to the standard MS MARCO evaluation protocol
  (MRR@10) and TREC DL19 (NDCG@10).

```python
per_query_rankings, vram_rows = run_scoring_pipeline(extractor, queries_candidates)
headline_run = build_full_run(per_query_rankings, rrf)
headline = evaluator.evaluate(qrels, headline_run)
```

- The scoring pipeline is run once; `per_query_rankings` is then reused by all ablations
  except `null_query` and `resample_query`, which need fresh extractor calls.

```python
table["null_query"] = runner.run_null_query(
    DocumentScorer(extractor),
    queries_candidates,
    qrels,
    null_text=abl_cfg.get("null_query_text", "N/A"),
)
```

- `null_query` replaces every query with a fixed neutral string (`"N/A"` by default) and
  re-runs scoring. A large drop in metric vs. the headline run confirms that the model
  is using query content, not just document features.
- Runs on the **full** `queries_candidates` (not the cached `per_query_rankings`) because
  the extractor must see the modified query text.

```python
table["resample_query"] = runner.run_resample_query(
    DocumentScorer(extractor),
    queries_candidates,
    query_pool,
    qrels,
    n_resamples=abl_cfg.get("resample_count", 10),
    seed=config.get("seed", 42),
)
```

- `resample_query` substitutes a randomly selected query string (from `query_pool`) for
  the correct query on each trial, averages metrics over `n_resamples` resamples, and
  records the mean. Like `null_query`, this requires fresh extractor calls.
- `seed` passed here ensures reproducible random query selection across runs.

```python
ablation_path = results_dir / "ablation_table.csv"
vram_path = results_dir / "vram_log.csv"
write_ablation_csv(table, ablation_path)
write_vram_csv(vram_rows, vram_path)
```

- Both CSVs are always written, even in smoke mode, so the output directory always
  contains artifacts that downstream analysis scripts can consume.

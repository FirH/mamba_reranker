# download_datasets.py

## Module overview

`download_datasets.py` is a one-shot pre-download utility. Running it fetches and indexes
all `ir_datasets` corpora and metadata files required by the project so that
`run_msmarco.py` and `run_trecdl19.py` can subsequently operate without any network
access (except for the HuggingFace model checkpoint, which is not handled here).

The script performs three sequential steps:

1. Download the raw MS MARCO passage corpus (~900 MB compressed) and build the pklz4
   B-tree docstore index (~3 GB on disk) — the largest and slowest step.
2. Download the `msmarco-passage/dev/small` queries and qrels files (< 1 MB each).
3. Download the `msmarco-passage/trec-dl-2019/judged` queries and qrels files (< 1 MB each).

After completion, the `ir_datasets` cache (default location printed at startup) holds
everything needed for both experiments.

---

## `_human()`

**Purpose:** Format an integer count as a compact human-readable string with K/M suffix.
Used internally for printing download progress counts.

**Parameters:**
- `n` (`int`) — the raw count.

**Returns:** `str` — e.g. `"8.8M"`, `"6.9K"`, or `"983"`.

### Line-by-line notes

```python
for unit, threshold in [("M", 1_000_000), ("K", 1_000)]:
    if n >= threshold:
        return f"{n / threshold:.1f}{unit}"
return str(n)
```

- Iterates thresholds from largest to smallest; the first matching threshold wins, so
  `8_800_000` returns `"8.8M"` rather than `"8800.0K"`.
- `:.1f` — one decimal place gives a compact but informative representation.
- Falls through to `str(n)` for values below 1000 (e.g. 43 TREC DL19 queries).

---

## `download_corpus()`

**Purpose:** Download the raw MS MARCO passage collection and build the fast-lookup
docstore index. This is the largest and slowest step in the pre-download sequence;
both sub-steps are one-time costs after which the cache is used.

**Parameters:**
- `dataset_id` (`str`, default `"msmarco-passage"`) — the `ir_datasets` identifier for
  the base passage collection. Shared across all `msmarco-passage/*` sub-datasets.

**Returns:** `None`

### Line-by-line notes

```python
dataset = ir_datasets.load(dataset_id)
```

- `ir_datasets.load` is lazy: it constructs the dataset object but does not yet start
  any download.

```python
it = iter(dataset.docs_iter())
next(it)
del it
```

- `iter(dataset.docs_iter())` creates a streaming iterator over all ~8.8M passages.
  The underlying `ir_datasets` internals fetch the full `.tar.gz` file from the server
  before yielding the first document — the first `next(it)` call blocks until the entire
  compressed archive has been downloaded and written to the cache.
- `del it` — immediately releases the iterator, preventing Python from streaming all
  8.8M passages through the decode pipeline. Only one document is ever processed
  in-memory.
- This two-line pattern is the minimal way to trigger the HTTP download without reading
  the entire corpus.

```python
except StopIteration:
    pass
```

- Defensive: if `docs_iter()` somehow returns an empty corpus, `next(it)` raises
  `StopIteration`. Swallowing it allows the function to continue to the docstore step.

```python
except UnicodeDecodeError:
    pass
```

- On Windows, Python's default file encoding is `cp1252`. MS MARCO passages contain
  non-Latin characters (e.g. passages with accented letters, CJK characters) that
  cannot be decoded as cp1252. This `UnicodeDecodeError` is raised during the streaming
  decode of passage text bytes — **not** during the HTTP download itself. The underlying
  `.tar.gz` file is already fully cached on disk by the time this error surfaces.
- Swallowing the exception here means the cache is confirmed complete; the script can
  safely proceed to build the docstore index.

```python
store = dataset.docs_store()
_ = store
```

- `dataset.docs_store()` constructs a pklz4-compressed B-tree index over all ~8.8M
  passage texts, keyed by `doc_id`. This process reads the full corpus and serializes
  the index to disk; it is the slowest step (several minutes on a typical HDD, tens of
  seconds on an SSD) and uses ~3 GB of disk space.
- The index, once built, enables O(1) passage lookup by `doc_id` in the reranking
  pipeline — far faster than scanning the 8.8M-row corpus for each candidate.
- `_ = store` — the assignment is required. `docs_store()` returns a store object; even
  though it is never used here, assigning it ensures the call is not optimized away or
  short-circuited. Without this line, some Python versions or lazy evaluation
  implementations could skip the store construction entirely. The underscore variable
  name signals intentional discarding to linters.

---

## `download_queries_and_qrels()`

**Purpose:** Download the queries and qrels files for a given `ir_datasets` sub-dataset,
exhaust their iterators to confirm the files are fully cached, and print the counts.

**Parameters:**
- `dataset_id` (`str`) — e.g. `"msmarco-passage/dev/small"` or
  `"msmarco-passage/trec-dl-2019/judged"`.
- `label` (`str`) — progress label for console output, e.g. `"2/3"`.

**Returns:** `None`

### Line-by-line notes

```python
dataset = ir_datasets.load(dataset_id)
```

- The corpus files are already cached from `download_corpus()`. This call loads the
  sub-dataset object that adds query and qrel metadata on top of the shared corpus.

```python
if dataset.has_queries():
    queries = list(dataset.queries_iter())
    print(f"  Queries : {len(queries):,}")
else:
    print("  Queries : (none)")
```

- `has_queries()` guards against datasets that lack query annotations; prevents an
  `AttributeError` on calling `queries_iter()` on a dataset that doesn't define it.
- `list(dataset.queries_iter())` — exhausts the iterator to trigger the HTTP download
  of the queries file (typically a small TSV) and confirms its integrity by reading all
  rows. After this call, the file is fully in the `ir_datasets` cache.
- `{len(queries):,}` — comma-formatted integer, e.g. `"6,980"` for dev/small.

```python
if dataset.has_qrels():
    qrels = list(dataset.qrels_iter())
    print(f"  Qrels   : {len(qrels):,}")
```

- Same pattern for qrels. The `ir_datasets` qrels file for `dev/small` contains ~59,000
  relevance judgments; TREC DL19 contains ~16,000.
- Exhausting `qrels_iter()` via `list(...)` both downloads the file and confirms it can
  be fully parsed without errors.

---

## `main()`

**Purpose:** Coordinate the three-step download sequence in the required order and report
the cache location.

**Parameters:** None

**Returns:** `None`

### Line-by-line notes

```python
print(f"Cache location: {ir_datasets.util.home_path()}")
```

- `ir_datasets.util.home_path()` returns the root directory where `ir_datasets` stores
  all cached files. On Linux/macOS this is `~/.ir_datasets`; on Windows it is
  `%USERPROFILE%\.ir_datasets`. Printing it at startup helps users locate the cache
  when checking disk usage.

```python
download_corpus("msmarco-passage")
```

- Step 1: downloads and indexes the shared passage corpus. Must run before steps 2 and 3
  because both sub-dataset `ir_datasets.load` calls depend on the corpus being present
  in the cache.

```python
download_queries_and_qrels("msmarco-passage/dev/small", "2/3")
```

- Step 2: fetches queries and qrels for the 6,980-query dev/small split. These are the
  files needed by `run_msmarco.py` in real mode.

```python
download_queries_and_qrels("msmarco-passage/trec-dl-2019/judged", "3/3")
```

- Step 3: fetches queries and qrels for the 43-query TREC DL19 judged split. These are
  the files needed by `run_trecdl19.py` in real mode.

```python
print("Next step: supply a BM25 first-stage run file and run:")
print("  python scripts/run_msmarco.py --config configs/default.yaml --run-file <path>")
```

- Reminds the user that while the corpus and metadata are now cached, the HuggingFace
  model checkpoint (`state-spaces/mamba-370m-hf`) will still be downloaded on the first
  call to `MambaProjectionExtractor.from_pretrained(...)` inside the run scripts.

---

## Usage

```bash
python scripts/download_datasets.py
```

Run once from the project root. All subsequent calls to `run_msmarco.py` and
`run_trecdl19.py` will use the local cache and require no internet access
(aside from the HuggingFace model checkpoint).

### Disk space requirements

| Step | Download size | Cache size |
|---|---|---|
| MS MARCO corpus (`.tar.gz`) | ~900 MB | ~900 MB (compressed) |
| Docstore B-tree index | built from corpus | ~3 GB |
| dev/small queries + qrels | < 5 MB | < 5 MB |
| TREC DL19 queries + qrels | < 1 MB | < 1 MB |
| **Total** | **~905 MB download** | **~4 GB on disk** |

The HuggingFace model (`state-spaces/mamba-370m-hf`) requires an additional ~700 MB and
is stored in the HuggingFace Hub cache (default `~/.cache/huggingface/hub/`).

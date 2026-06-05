# run_trecdl19.py

## Module overview

`run_trecdl19.py` is the entry-point script for the TREC Deep Learning 2019 passage
reranking experiment. Its structure is intentionally parallel to `run_msmarco.py`; the
only substantive differences are the dataset identifier and the fact that TREC DL19 uses
**graded** (4-level) relevance judgments, making NDCG@K the primary metric rather than
MRR@K.

Like `run_msmarco.py`, the script supports both a fully offline smoke mode and a real mode
that reads from the `ir_datasets` cache.

Headline metrics printed: `MRR@10`, `MRR@100`, `NDCG@10`, `NDCG@100`.
Output files written: `results/ablation_table.csv`, `results/vram_log.csv`.

---

## Module-level constants

```python
DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
```

- The `ir_datasets` identifier for the TREC DL19 judged passage track. Key properties:
  - **43 queries** — a small set, so the full real run completes in a reasonable time even
    without `--limit`.
  - **4-level graded relevance** labels (0 = not relevant, 1 = marginally relevant,
    2 = highly relevant, 3 = perfectly relevant). This graded scheme makes NDCG@10 the
    standard primary metric for comparing systems on this track.
  - **Same MS MARCO passage corpus** as `msmarco-passage/dev/small`. The 8.8M passages
    and the `collectionandqueries.tar.gz` corpus are shared; if the corpus was already
    downloaded by `download_datasets.py` or a previous dev/small run, no additional
    corpus download is needed.
  - **Same BM25 top-1000 scoreddocs** interface as dev/small; the first-stage candidates
    are accessible via `dataset.scoreddocs_iter()` without a separate run file.

---

## `parse_args()`

**Purpose:** Define and parse all command-line arguments for the script.

**Parameters:** None (reads `sys.argv`).

**Returns:** `argparse.Namespace`

### Line-by-line notes

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- Identical to `run_msmarco.py`. Prepends the project root to `sys.path` so the script
  can be run directly without installing the project as a package. See `run_msmarco.md`
  for the full explanation.

```python
parser.add_argument("--limit", type=int, default=None, ...)
```

- With only 43 queries, `--limit` is rarely needed for TREC DL19. It is included for
  parity with `run_msmarco.py` and for debugging specific queries by index.

```python
parser.add_argument("--device", default=None, ...)
```

- CLI `--device` overrides the config file value. See `run_msmarco.md` for the
  three-level priority chain.

---

## `main()`

**Purpose:** Top-level execution logic. Dispatches to smoke or real mode, builds the
extractor and dataset, and calls `run_full_experiment()`.

**Parameters:** None

**Returns:** `None`

### Line-by-line notes

**Smoke branch:**

```python
if args.smoke:
    config = { ... }
    set_seed(config["seed"])
    extractor = build_smoke_extractor(config["seed"])
    queries_candidates, qrels, query_pool = build_synthetic_dataset()
    run_full_experiment(
        extractor, queries_candidates, qrels, query_pool, config, "TREC DL19 (smoke)"
    )
    return
```

- The smoke config and smoke dataset are identical to those in `run_msmarco.py`. The only
  difference is the label string `"TREC DL19 (smoke)"` used in console output. This is
  intentional: the smoke path is a pipeline correctness check, not a dataset-specific
  test.

**Real branch:**

```python
config = load_config(args.config)
set_seed(config.get("seed", 42))

from mamba_reranker.extractor import MambaProjectionExtractor

model_cfg = config.get("model", {})
extract_cfg = config.get("extraction", {})
extractor = MambaProjectionExtractor.from_pretrained(
    model_cfg.get("name", "state-spaces/mamba-370m-hf"),
    ...
    device=args.device or model_cfg.get("device", "auto"),
    ...
)
```

- Identical to `run_msmarco.py`. The model and extractor configuration are shared; both
  scripts operate on the same `state-spaces/mamba-370m-hf` checkpoint by default.
- Deferred import of `MambaProjectionExtractor` keeps the smoke path lightweight.

```python
queries_candidates, qrels, query_pool = load_real_queries_candidates(
    DATASET_ID, top_k=args.top_k, limit=args.limit, run_file=args.run_file
)
```

- `DATASET_ID = "msmarco-passage/trec-dl-2019/judged"` is the only change from the
  MS MARCO script. All loading logic is shared via `_common.load_real_queries_candidates`.
- With 43 queries, `limit=None` (the default) processes all queries; no truncation is
  needed for a full official evaluation.
- The `qrels` dict here contains graded labels (0/1/2/3). The `Evaluator` in
  `run_full_experiment` computes NDCG by treating these as graded gains, not binary.

```python
run_full_experiment(extractor, queries_candidates, qrels, query_pool, config, "TREC DL19")
```

- `"TREC DL19"` is the human-readable label for console output headers.

---

## TREC DL19 vs. MS MARCO dev/small: key differences

| Property | MS MARCO dev/small | TREC DL19 |
|---|---|---|
| `ir_datasets` id | `msmarco-passage/dev/small` | `msmarco-passage/trec-dl-2019/judged` |
| Number of queries | 6,980 | 43 |
| Relevance scale | Binary (0/1) | Graded (0/1/2/3) |
| Primary metric | MRR@10 | NDCG@10 |
| Corpus | MS MARCO passages (shared) | MS MARCO passages (shared) |
| First-stage candidates | BM25 top-1000 scoreddocs | BM25 top-1000 scoreddocs |
| Full run time (without `--limit`) | ~hours | ~minutes |

---

## Usage examples

**Smoke test (no downloads, verifies pipeline):**

```bash
python scripts/run_trecdl19.py --smoke
```

**Real run using built-in BM25 scoreddocs:**

```bash
python scripts/run_trecdl19.py --config configs/default.yaml
```

**Real run with a custom BM25 run file:**

```bash
python scripts/run_trecdl19.py --config configs/default.yaml \
    --run-file runs/bm25.dl19.trec
```

**Force CPU execution:**

```bash
python scripts/run_trecdl19.py --config configs/default.yaml --device cpu
```

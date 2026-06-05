# run_msmarco.py

## Module overview

`run_msmarco.py` is the entry-point script for the MS MARCO passage reranking experiment.
It accepts command-line arguments, constructs a `MambaProjectionExtractor` (real or smoke),
loads the MS MARCO dev/small query-candidate pairs, and delegates the full scoring,
evaluation, and CSV output to `run_full_experiment()` from `_common.py`.

The script can operate in two mutually exclusive modes:

- **Smoke mode** (`--smoke`): runs with a tiny randomly-initialized Mamba model and
  synthetic data. No network access, no downloads, completes in seconds. Used to verify
  the full pipeline end-to-end in CI or on a machine without a GPU.
- **Real mode** (default): downloads or loads `state-spaces/mamba-370m-hf` from
  HuggingFace Hub (~700 MB on first run), loads MS MARCO `dev/small` BM25 candidates
  (~687 MB, cached after first download via `ir_datasets`), and evaluates on up to
  6,980 queries.

Headline metrics printed: `MRR@10`, `MRR@100`, `NDCG@10`, `NDCG@100`.
Output files written: `results/ablation_table.csv`, `results/vram_log.csv`.

---

## Module-level constants

```python
DATASET_ID = "msmarco-passage/dev/small"
```

- The `ir_datasets` identifier for the official MS MARCO passage reranking dev/small
  split. Contains 6,980 queries, binary relevance judgments (0/1), and BM25 top-1000
  candidate sets exposed via `scoreddocs_iter()`.
- This is the canonical benchmark for MRR@10 in MS MARCO leaderboard submissions.

---

## `parse_args()`

**Purpose:** Define and parse all command-line arguments for the script.

**Parameters:** None (reads `sys.argv` internally via `argparse`).

**Returns:** `argparse.Namespace` — the parsed arguments object.

### Line-by-line notes

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
```

- Located at module level (before the function), this line fires as soon as the script
  is imported or executed.
- `Path(__file__).resolve()` — resolves the script's absolute path, avoiding issues with
  symlinks or relative invocation paths.
- `.parent.parent` — climbs two directories up from `scripts/run_msmarco.py` to the
  project root (e.g. `D:/github/thesis_math_sim`).
- `sys.path.insert(0, ...)` — prepends the project root to Python's module search path.
  This allows `from mamba_reranker.extractor import ...` and `from scripts._common import ...`
  to work when the script is run directly (`python scripts/run_msmarco.py`) without the
  project being installed as a package. The `0` index gives it priority over any
  system-installed packages.

```python
parser.add_argument("--config", default="configs/default.yaml", ...)
```

- Defaults to the project's standard YAML config. Path is relative to the working
  directory, so the script should be run from the project root.

```python
parser.add_argument("--smoke", action="store_true", ...)
```

- Boolean flag; presence of `--smoke` sets `args.smoke = True`. No value argument needed.

```python
parser.add_argument("--limit", type=int, default=None, ...)
```

- `None` default means "no limit" (process all queries). A value of e.g. `10` is useful
  during development to get a fast result without running the full 6,980 queries.

```python
parser.add_argument("--top-k", type=int, default=100, ...)
```

- Controls how many BM25 candidates are passed to the reranker per query. Default 100
  is a standard reranking depth; higher values increase recall at the cost of more
  forward passes.

```python
parser.add_argument("--run-file", default=None, ...)
```

- If provided, the script reads first-stage candidates from a user-supplied TREC run
  file instead of the built-in `ir_datasets` scoreddocs. Useful for experimenting with
  different first-stage retrievers (e.g. BM25+RM3, DPR).

```python
parser.add_argument("--device", default=None, ...)
```

- Explicit device override. When `None`, the device is read from the config file.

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
    config = {
        "seed": 42,
        "rrf": {"k": 60},
        "evaluation": {"mrr_cutoffs": [10, 100], "ndcg_cutoffs": [10, 100]},
        "ablation": {"null_query_text": "N/A", "resample_count": 3},
        "results_dir": "results",
    }
```

- The smoke config is defined inline as a plain dict rather than loading a YAML file;
  this keeps the smoke path completely self-contained. The values mirror the defaults in
  `configs/default.yaml` so the smoke path exercises the same code branches as the real
  run.
- `resample_count: 3` (vs. the default 10 in a real run) keeps smoke execution fast.

```python
set_seed(config["seed"])
extractor = build_smoke_extractor(config["seed"])
queries_candidates, qrels, query_pool = build_synthetic_dataset()
run_full_experiment(
    extractor, queries_candidates, qrels, query_pool, config, "MS MARCO (smoke)"
)
return
```

- `set_seed` is called before `build_smoke_extractor` so the model's random weight
  initialization is seeded.
- `return` exits `main()` immediately after the smoke run, skipping the real-data
  loading code below.

**Real branch:**

```python
config = load_config(args.config)
set_seed(config.get("seed", 42))
```

- Config is loaded from disk first so the seed value from the config is used (not a
  hardcoded default).

```python
from mamba_reranker.extractor import MambaProjectionExtractor
```

- Deferred import inside `main()`. The smoke path does not need this class, and deferring
  avoids the import cost (including model-related torch imports) when `--smoke` is passed.

```python
extractor = MambaProjectionExtractor.from_pretrained(
    model_cfg.get("name", "state-spaces/mamba-370m-hf"),
    layer_indices=extract_cfg.get("layer_indices"),
    max_length=extract_cfg.get("max_length", 512),
    separator=extract_cfg.get("separator", "<|endoftext|>"),
    device=args.device or model_cfg.get("device", "auto"),
    dtype=model_cfg.get("dtype", "float32"),
)
```

- `model_cfg.get("name", "state-spaces/mamba-370m-hf")` — defaults to the 370M parameter
  HuggingFace Mamba model. On first run this triggers an ~700 MB download from the
  HuggingFace Hub; subsequent runs use the local cache at
  `~/.cache/huggingface/hub/`.
- `layer_indices=extract_cfg.get("layer_indices")` — `None` triggers the default
  `_default_layer_indices(num_layers)` selection inside the extractor. Explicitly listing
  layers in the config overrides this.
- `separator="<|endoftext|>"` — the token that separates query from document in the
  input. Must match what the GPT-NeoX tokenizer uses as its EOS token (id 0).
- `device=args.device or model_cfg.get("device", "auto")` — evaluation order:
  1. CLI `--device` flag (highest priority).
  2. `model.device` from the YAML config.
  3. `"auto"` (last resort; lets `from_pretrained` choose CUDA if available).
  This three-level override allows experimenting with different devices without editing
  the config file.
- `dtype="float32"` — run in full precision by default to avoid numerical differences
  between smoke (random weights, CPU) and real runs. Can be changed to `"float16"` for
  faster GPU inference.

```python
queries_candidates, qrels, query_pool = load_real_queries_candidates(
    DATASET_ID, top_k=args.top_k, limit=args.limit, run_file=args.run_file
)
```

- `DATASET_ID = "msmarco-passage/dev/small"` is passed as the first argument, fixing
  the dataset for this script.
- `limit=args.limit` — when `--limit N` is given, only the first N queries (after the
  three-way intersection of qrels/candidates/queries) are loaded. Useful for quick
  development iteration: `--limit 10` cuts runtime from ~hours to ~minutes.
- `run_file=args.run_file` — if `None`, the built-in scoreddocs are used. If provided,
  the TREC run file overrides the scoreddocs entirely.

```python
run_full_experiment(extractor, queries_candidates, qrels, query_pool, config, "MS MARCO dev")
```

- `"MS MARCO dev"` is the human-readable dataset label printed in console output headers.

---

## Usage examples

**Smoke test (no downloads, verifies pipeline):**

```bash
python scripts/run_msmarco.py --smoke
```

**Real run using built-in BM25 scoreddocs:**

```bash
python scripts/run_msmarco.py --config configs/default.yaml
```

**Real run with a custom BM25 run file, limited to 100 queries:**

```bash
python scripts/run_msmarco.py --config configs/default.yaml \
    --run-file runs/bm25.msmarco-dev.trec \
    --limit 100
```

**Force CPU execution:**

```bash
python scripts/run_msmarco.py --config configs/default.yaml --device cpu
```

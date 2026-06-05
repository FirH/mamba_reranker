# Training-Free Document Reranking via Mamba Selectivity Matrices

A training-free passage reranker that extracts Mamba's **input-dependent selectivity
parameters** (Δ_t, B_t, C_t) directly from the `x_proj` projection — *before the
selective scan runs* — pools them over document-span tokens, ranks candidates per matrix,
and fuses the rankings with Reciprocal Rank Fusion. No fine-tuning, no hidden-state
computation, pretrained weights only.

## Idea in one paragraph

Mamba (Gu & Dao, 2023) is *selective*: at every token it produces input-dependent
parameters Δ_t (time step), B_t (input gate), and C_t (output gate) that control how
information flows through the state-space recurrence. Ali, Zimerman & Wolf (2024) show
these parameters induce an implicit ("hidden") attention map. We hypothesize they carry a
usable query–document **relevance** signal on their own. So we run the forward pass only
as far as `x_proj → torch.split → softplus`, abort before the scan, mean-pool Δ_t / B_t /
C_t over the document tokens, and rank. Because the three matrices live on different
scales, we combine their rankings with Reciprocal Rank Fusion (Cormack, Clarke &
Buettcher, 2009) rather than fusing raw scores.

## The three-scenario input construction

Inputs follow the RankMamba convention `f"{query} <|endoftext|> {document}"` (GPT-NeoX
tokenizer). `PairBuilder` derives three pair types from the qrel labels:

| Pair type | Condition | Meaning |
|---|---|---|
| **Positive** | `qrel_label >= 1` | (query, relevant document) |
| **Negative** | `qrel_label == 0` | (query, irrelevant / BM25 hard-negative) |
| **Graded**   | TREC DL19 labels 0/1/2/3 | one pair per grade → within-query relevance gradient |

Pooling uses **document-span tokens only**: positions `[sep_pos + 1 : seq_len]`, where
`sep_pos` is the index of the first `<|endoftext|>`. Query tokens are excluded.

## Architectural constraints (enforced in code)

1. **No hidden state.** A `register_forward_hook` on `x_proj` captures its output and
   raises `StopForwardException`, aborting the forward pass before the selective scan /
   `mamba_inner_fn` runs. `tests/test_extractor.py` proves the scan never executes.
2. **Eager path only.** HuggingFace `MambaForCausalLM` with `use_cache=False` and no fused
   CUDA kernels, so `x_proj` is a hookable `nn.Linear`. Run on CPU (or without
   `mamba-ssm` / `causal-conv1d`) to guarantee the eager path.
3. **B_t, C_t are continuous** (pre-discretization). `Δ_t = softplus(dt_raw)`; no ZOH
   discretization (`B̄_t` / `Ā_t`).
4. **Matrix A is excluded** — `A_log` is static and input-independent (zero per-document
   signal), so it is never read in scoring.
5. **`dt_rank` / `d_state` are read from `model.config`**, never hardcoded.

## Pipeline

```
"{query} <|endoftext|> {document}"
        │  tokenize (GPT-NeoX, max_length=512, truncate document side)
        ▼
   input_ids (1 × L)
        │  forward pass, hooks on x_proj of layers [n//3, n//2, 2n//3]
        ▼
   x_proj output captured  ──►  StopForwardException (scan never runs)
        │  torch.split([dt_rank, d_state, d_state]) ; softplus(dt_raw)
        ▼
   Δ_t, B_t, C_t  ──►  mean-pool over [sep_pos+1 : L]  ──►  (score_Δ, ‖B‖, ‖C‖)
        │  average across selected layers
        ▼
   per-matrix ranks (rank_Δ, rank_B, rank_C)  ──►  RRF (k=60)  ──►  final ranking
        │
        ▼
   MRR@{10,100}, NDCG@{10,100}  (pytrec_eval)
```

## Install

```bash
uv venv .venv && source .venv/Scripts/activate   # or your preferred env
uv pip install -e ".[dev]"
```

Core deps: `torch`, `transformers`, `pytrec-eval-terrier`, `ir_datasets`, `pyyaml`,
`numpy<2`. Dev: `pytest`, `ruff`.

## Run

```bash
# Fast offline smoke test — tiny random model + synthetic data, no downloads.
python scripts/run_msmarco.py --smoke
python scripts/run_trecdl19.py --smoke

# Real MS MARCO dev/small (needs ir_datasets download + a first-stage BM25 run).
python scripts/run_msmarco.py --config configs/default.yaml \
    --run-file runs/bm25.msmarco-dev.trec --limit 100

# Real TREC DL19 (43 graded queries).
python scripts/run_trecdl19.py --config configs/default.yaml \
    --run-file runs/bm25.dl19.trec
```

Each run prints the headline metrics and the full ablation table, and writes
`results/ablation_table.csv` and `results/vram_log.csv` (peak VRAM per query batch — a
secondary contribution metric). If the dataset exposes built-in `scoreddocs`, omit
`--run-file` to use them.

## Ablation suite

| Ablation | Condition |
|---|---|
| `delta_only` / `B_only` / `C_only` | RRF over a single matrix's ranking |
| `delta_B` / `delta_C` / `B_C` | RRF over two matrices |
| `full` | RRF over all three (headline) |
| `null_query` | query replaced by `"N/A"` |
| `resample_query` | query replaced by 10 random queries, scores averaged |

`null_query` and `resample_query` are content-free / neutral baselines (analogous to ICR
calibration, Chen et al. 2025). The gap between `full` and `null_query` is the primary
evidence that Δ_t / B_t / C_t carry genuine semantic relevance signal rather than
position/length artifacts.

## Tests & lint

```bash
pytest tests/ -v          # 34 tests, incl. the scan-never-runs assertion
ruff check . && ruff format .
```

## Project layout

```
mamba_reranker/
  extractor.py     MambaProjectionExtractor, StopForwardException, split_x_proj, pool_document_span
  pair_builder.py  PairBuilder (positive / negative / graded)
  scorer.py        DocumentScorer, PerMatrixRanker, CandidateScore
  rrf.py           ReciprocalRankFusion (k=60)
  evaluator.py     Evaluator (pytrec_eval wrapper: MRR@K, NDCG@K)
  ablation.py      AblationRunner
scripts/
  run_msmarco.py   end-to-end MS MARCO pipeline (+ --smoke)
  run_trecdl19.py  end-to-end TREC DL19 pipeline (+ --smoke)
tests/             unit + integration tests
configs/default.yaml
```

## References

- A. Gu, T. Dao (2023). *Mamba: Linear-Time Sequence Modeling with Selective State
  Spaces.* https://arxiv.org/abs/2312.00752
- A. Ali, I. Zimerman, L. Wolf (2024). *The Hidden Attention of Mamba Models.*
  https://arxiv.org/abs/2403.01590
- G. V. Cormack, C. L. A. Clarke, S. Buettcher (2009). *Reciprocal Rank Fusion
  outperforms Condorcet and individual Rank Learning Methods.* SIGIR 2009.
  https://doi.org/10.1145/1571941.1572114

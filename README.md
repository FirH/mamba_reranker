# Analysis of Frozen Mamba's Selectivity Parameters in Document Ranking

Code and experiment scripts for Analysis of Frozen Mamba's Selectivity Parameters in Document Ranking paper

This repository analyzes whether the selectivity parameters $\Delta_t, B_t, C_t$ and hidden states of a frozen pretrained Mamba-370M encode query-dependent relevance on MS MARCO passage dev and TREC DL-19. All experiments use `state-spaces/mamba-370m-hf` with 48 layers:

1. **Query-sensitivity diagnostics:** replacing the query with `"N/A"` or `"."`, and swapping input order between `{query} <eos> {document}` and `{document} <eos> {query}`.
2. **Parameter scoring with RRF:** pooling $\Delta_t$, $\|B_t\|_2$, and $\|C_t\|_2$ over document tokens, per-layer skewness analysis, per-query log, rank, and z-score normalization, and hybrid BM25 + RRF fusion.
3. **Implicit attention and LaTIM:** per-channel implicit attention reconstruction and layer-wise LaTIM reranking across all 48 layers.
4. **Linear probing:** pairwise logistic-loss linear probes on frozen post-norm document-span hidden states with 5-fold query-level CV and shuffled-label controls.

## Install

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

BM25 baseline scripts also require `pyserini`. Anserini's prebuilt `msmarco-v1-passage` index requires Java 21.

Selectivity-parameter hooks require the eager HuggingFace `MambaForCausalLM` path with `use_cache=False` so `x_proj` is a hookable `nn.Linear`. Run without `mamba-ssm` and `causal-conv1d` so fused CUDA scan kernels are not used.

## Replicating the Paper Experiments

All experiments use `state-spaces/mamba-370m-hf` with 48 layers, frozen weights, and `max_length=512`. Extraction scripts support sharding via `--shard IDX TOTAL` and checkpoint resume.

### 0. Download Datasets and Build Feature Caches

```bash
python scripts/download_datasets.py

# TREC DL-19 (43 queries, 1000 candidates each)
python scripts/build_cache.py --dataset trec-dl-19 --cache-dir cache/trec-dl-19

# MS MARCO passage dev/small (2000 queries, 1000 candidates each)
python scripts/build_cache.py --dataset msmarco-dev --cache-dir cache/msmarco-dev --limit 2000
```

### 1. BM25 Baselines (Table 5, Section 3.1)

Anserini BM25 uses `k1=0.9` and `b=0.4`:

```bash
# TREC DL-19 (43 queries) -> results/bm25_anserini_dl19.json
python scripts/run_bm25_anserini_dl19.py

# MS MARCO 100-query subsample -> results/bm25_msmarco100_recompute.json
python scripts/recompute_bm25_msmarco100.py

# MS MARCO 2000-query sample -> results/bm25_anserini_msmarco.json
python scripts/run_bm25_anserini_msmarco.py
```

### 2. Query-Sensitivity Diagnostics (Table 1 and Table 2)

**Table 1: Null-query Kendall $\tau$ on MS MARCO with `"N/A"` and `"."`**

```bash
python scripts/build_nullquery_cache.py --null-query "N/A" --cache-dir cache/msmarco-dev-nullquery-na
python scripts/build_nullquery_cache.py --null-query "."   --cache-dir cache/msmarco-dev-nullquery-dot

# -> results/nullquery_ablation.json, results/nullquery_ablation_table.md
python scripts/run_session4_part1.py
```

**Table 2: Order permutation and null-query test on TREC DL-19**

```bash
# Config A (real vs. "N/A") and Config B (real vs. LM-matched random doc)
# -> results/experiment_r.json, results/ch6_reversal_results.md
python scripts/run_experiment_r.py

# Config B with null-query "N/A" and MRR@10 / NDCG@10 across all rows
# -> results/experiment_r_nullquery.json
python scripts/run_experiment_r_nullquery.py
```

### 3. Per-Channel Implicit Attention (Table 3)

```bash
# 2048 channels across all 48 layers on 3 TREC DL-19 pairs (labels 0, 1, 2)
# -> results/experiment_ia.json, results/ch6_implicit_attention_results.md
python scripts/run_experiment_ia.py --n-channels 2048 --seed 42
```

### 4. Layer Skewness and RRF Parameter Scoring (Fig. 2 and Table 5)

**Fig. 2: Per-layer Fisher-Pearson skewness on TREC DL-19**

```bash
# -> results/skew_diagnostic.json, results/skew_median_table.md
python scripts/skew_diagnostic.py
```

Plotting notebook and precomputed data: `skewness_plot/skew_diagnostic.ipynb` and `skewness_plot/data/skew_diagnostic.json`.

**Table 5: RRF parameter scoring, rank normalization, and BM25 + RRF hybrid**

```bash
# 3-layer RRF ([16, 24, 32]) on MS MARCO (100q) and DL-19 (43q) -> results/systems_msmarco100.json
python scripts/eval_systems_msmarco100.py

# Normalizer x matrix x layer sweep on MS MARCO (2000q) -> results/msmarco_normalizer_results.json
python scripts/eval_normalizer_msmarco.py

# Rank-normalized 48-layer RRF and BM25 + RRF hybrid -> results/hybrid_rrf_top2.json
python scripts/eval_hybrid_rrf_top2.py
```

### 5. LaTIM Layer-Wise Reranking (Fig. 3 and Table 5)

```bash
# TREC DL-19 (43 queries, all 48 layers) -> results/latim_dl19_checkpoint.json
python scripts/run_latim_dl19.py --layer-sweep

# MS MARCO (100 queries, all 48 layers) -> results/latim_msmarco_checkpoint.json
python scripts/run_latim_msmarco.py --layer-sweep --limit 100
```

Plotting notebook and 48-layer table: `token_interaction_plot/latim_layer_plots.ipynb` and `token_interaction_plot/data/latim_all_layers_comparison.md`.

### 6. Linear Probing and Shuffled-Label Control (Table 4 and Table 5)

```bash
# 5-fold CV on layers {7, 16, 31, 40} -> results/probe_dl19_cv.json, results/probe_msmarco.json
python scripts/run_probe_dl19.py
python scripts/run_probe_msmarco.py --limit 100

# Layer-33 probe and layer-7 MRR@100 -> results/probe_layer33_results.json
python scripts/run_probe_layer33.py --limit 100

# Table 4: Shuffled-label control (5 seeds)
# -> results/probe_shuffled_control_msmarco.md, results/probe_shuffled_control_dl19.md
python scripts/run_shuffled_label_control.py --dataset msmarco --limit 100
python scripts/run_shuffled_label_control.py --dataset dl19
```

### Notes

- **3-layer indices:** 0-indexed layers `[16, 24, 32]`, corresponding to `[n//3, n//2, 2n//3]` across layers `0..47`.
- **MS MARCO query subsets in Table 5:**
  - `BM25`, `RRF (Delta, C, 3 layers)`, and `LaTIM` use the 100-query subsample from the first 100 sorted files in `cache/msmarco-dev/`.
  - `Linear probe` MS MARCO metrics are averaged over the 83 queries in that pool with at least one relevant passage. Running `eval_systems_msmarco100.py` also reports the `83/100` rescaled values.
  - `RRF (C, 3 layers)`, `RRF + rank norm. (48 layers)`, and `BM25 + RRF` use the 2,000-query sample.
- **Linear probe DL-19 NDCG@10:** running `run_probe_dl19.py` results in `0.0823` at layer 7 and `0.0686` at layer 31. Running `run_probe_layer33.py` results in `0.0764` at layer 33.

## Smoke Tests and Unit Tests

```bash
python scripts/run_msmarco.py --smoke
python scripts/run_trecdl19.py --smoke

pytest tests/ -v
ruff check .
```

## Project Layout

```text
mamba_reranker/          Projection extractor, DocumentScorer, RRF, Evaluator, AblationRunner
latim/                   LaTIM token-to-token interaction decomposition and reranking
probe/                   Linear probe feature extraction, nested CV, shuffled-label control
scoring/                 Cache-based scoring and per-query normalizers
scripts/                 Experiment, baseline, caching, and evaluation scripts
skewness_plot/           Fig. 2 skewness data, figures, and notebook
token_interaction_plot/  Fig. 3 LaTIM layer-sweep data, figures, and notebook
configs/                 Model and runner YAML configs
tests/                   Unit and integration tests
```

## References

- A. Gu, T. Dao (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752.
- A. Ali, I. Zimerman, L. Wolf (2024). *The Hidden Attention of Mamba Models.* arXiv:2403.01590.
- H. Pitorro, M. Treviso (2025). *LaTIM: Measuring Latent Token-to-Token Interactions in Mamba Models.* arXiv:2502.15612.
- G. Alain, Y. Bengio (2018). *Understanding Intermediate Layers Using Linear Classifier Probes.* arXiv:1610.01644.
- G. V. Cormack, C. L. A. Clarke, S. Buettcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR 2009.

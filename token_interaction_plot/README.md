# LaTIM token-interaction plot recreation

Self-contained folder for regenerating the per-layer LaTIM reranking figures
(`state-spaces/mamba-370m-hf`, 48 layers, `{query} <eos> {document}`,
C_ij = ℓ₂ norm, mean block aggregator, BM25 top-1000 candidates):

- **TREC DL-19** NDCG@10 (43 queries)
- **MS MARCO Dev** MRR@100 (100 queries)

```
token_interaction_plot/
├── latim_layer_plots.ipynb          # plotting notebook (reads data/, writes figures/)
├── data/
│   ├── trecdl19_latim_layers.csv    # NDCG@10 per layer + BM25 baseline row
│   ├── msmarco_latim_layers.csv     # MRR@100, MRR@10 per layer + BM25 baseline row
│   └── latim_all_layers_comparison.md  # same numbers as a table
├── figures/                         # latim_layer_sweep_{dl19_ndcg10,msmarco_mrr100}.png
└── scripts/
    ├── run_latim_dl19.py            # computes per-layer LaTIM scores on DL-19
    └── run_latim_msmarco.py         # computes per-layer LaTIM scores on MS MARCO
```

## Recreate the plots

Run the notebook from inside this folder:

```bash
cd token_interaction_plot
jupyter nbconvert --to notebook --execute --inplace latim_layer_plots.ipynb
```

Only needs `pandas` and `matplotlib`.

Peak layers: DL-19 NDCG@10 = 0.0882 at layer 7; MS MARCO MRR@100 = 0.0225 at
layer 33 (BM25: 0.5058 and 0.1997).

## Regenerate the data (optional)

The scripts are copies of `scripts/run_latim_{dl19,msmarco}.py` from the repo
root. They need the BM25 candidate caches (`cache/`), a GPU (CPU works but is slow) and the `latim` package, so run
them from the repo root. They write `results/latim_{dl19,msmarco}.json`; the
per-layer metrics there were transcribed into the CSVs in `data/`.

# Skewness plot recreation

Self-contained folder for regenerating the SSM-parameter skewness figures
(Fisher-Pearson G1, median ± IQR over the 43 TREC DL-19 queries, layers 0–47).

```
skewness_plot/
├── skew_diagnostic.ipynb      # plotting notebook (reads data/, writes figures/)
├── data/
│   ├── skew_diagnostic.json   # per-layer / per-matrix stats (input to the notebook)
│   └── skew_median_table.md   # median skew table for Δ, B, C per layer
├── figures/                   # skew_combined.png, skew_{delta,B,C}_en.png
└── scripts/
    └── skew_diagnostic.py     # generates data/skew_diagnostic.json from the activation cache
```

## Recreate the plots

Run the notebook from inside this folder:

```bash
cd skewness_plot
jupyter nbconvert --to notebook --execute --inplace skew_diagnostic.ipynb
```

Only needs `numpy` and `matplotlib`.

## Regenerate the data (optional)

`scripts/skew_diagnostic.py` is a copy of `scripts/skew_diagnostic.py` from the
repo root. It needs the DL-19 activation cache (`cache/trec-dl-19/*.npz`) and the
`mamba_reranker` package, so run it from the repo root:

```bash
python scripts/skew_diagnostic.py      # writes results/skew_diagnostic.json
cp results/skew_diagnostic.json skewness_plot/data/
```

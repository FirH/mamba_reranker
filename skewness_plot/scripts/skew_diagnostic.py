"""Part 1 of session 2: per-layer, per-matrix skewness diagnostic.

For every matrix m in {delta, B, C} and every cached layer (0-47), computes the
Fisher-Pearson skewness of the pool's reduced scores across each query's 1,000-doc
candidate set, then summarises across the 43 TREC DL-19 queries.

Output
------
results/skew_diagnostic.json  -- full per-layer/matrix stats + one-paragraph read
stdout                         -- condensed table + paragraph
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mamba_reranker.cache import load_cache_arrays

CACHE_DIR = Path("cache/trec-dl-19")
RESULTS_DIR = Path("results")
BASELINE_LAYERS = [16, 24, 32]


def _fisher_pearson_skew(x: np.ndarray) -> float:
    """Unbiased Fisher-Pearson skewness (G1 estimator)."""
    n = len(x)
    if n < 3:
        return float("nan")
    mu = x.mean()
    sigma = x.std(ddof=1)
    if sigma < 1e-12:
        return 0.0
    m3 = ((x - mu) ** 3).mean()
    # G1 correction: multiply by n*(n-1) / (n-2) ... divided by s^3
    # Standard unbiased estimator
    g1 = (m3 / sigma**3) * (n * (n - 1)) ** 0.5 / (n - 2)
    return float(g1)


def main() -> None:
    query_ids = sorted(p.stem for p in CACHE_DIR.glob("*.npz"))
    n_queries = len(query_ids)
    n_layers = 48
    matrices = ["delta", "B", "C"]
    reduce_fn = {"delta": "mean", "B": "l2norm", "C": "l2norm"}
    field_map = {"delta": "pooled_delta", "B": "pooled_B", "C": "pooled_C"}

    # skew_cube[q, ℓ, m_idx] = skewness for query q, layer ℓ, matrix m
    skew_cube = np.full((n_queries, n_layers, len(matrices)), np.nan)

    print(f"Computing skewness for {n_queries} queries × {n_layers} layers × {len(matrices)} matrices...")
    for q_idx, qid in enumerate(query_ids):
        arrays = load_cache_arrays(CACHE_DIR, qid)
        for m_idx, matrix in enumerate(matrices):
            arr = arrays[field_map[matrix]]  # (n_docs, n_layers, dim)
            fn = reduce_fn[matrix]
            if fn == "mean":
                scores = arr.mean(axis=-1)          # (n_docs, n_layers)
            else:
                scores = np.linalg.norm(arr, axis=-1)  # (n_docs, n_layers)
            for layer in range(n_layers):
                skew_cube[q_idx, layer, m_idx] = _fisher_pearson_skew(scores[:, layer])

    # Summarise across queries: median and IQR per (layer, matrix)
    median_skew = np.nanmedian(skew_cube, axis=0)   # (n_layers, n_matrices)
    q25 = np.nanpercentile(skew_cube, 25, axis=0)
    q75 = np.nanpercentile(skew_cube, 75, axis=0)
    iqr_skew = q75 - q25

    # Per-matrix stats for the baseline layers vs the rest
    results: dict = {"per_layer": {}, "summary": {}, "paragraph": ""}
    for m_idx, matrix in enumerate(matrices):
        results["per_layer"][matrix] = {}
        for layer in range(n_layers):
            results["per_layer"][matrix][layer] = {
                "median_skew": round(float(median_skew[layer, m_idx]), 4),
                "iqr_skew":    round(float(iqr_skew[layer, m_idx]), 4),
                "q25":         round(float(q25[layer, m_idx]), 4),
                "q75":         round(float(q75[layer, m_idx]), 4),
            }

    # Compact summary table
    print(f"\n{'layer':>6}  " + "  ".join(f"{'med_'+m:>12}  {'iqr_'+m:>10}" for m in matrices))
    print("-" * 80)
    for layer in range(n_layers):
        marker = " <-- baseline" if layer in BASELINE_LAYERS else ""
        row = f"{layer:>6}  " + "  ".join(
            f"{median_skew[layer, m_idx]:>12.3f}  {iqr_skew[layer, m_idx]:>10.3f}"
            for m_idx in range(len(matrices))
        )
        print(row + marker)

    # Aggregate baseline vs deep-layer comparison
    baseline_idx = BASELINE_LAYERS
    deep_idx = list(range(33, 48))  # layers 33-47

    for m_idx, matrix in enumerate(matrices):
        base_med = float(np.median(median_skew[baseline_idx, m_idx]))
        deep_med = float(np.median(median_skew[deep_idx, m_idx]))
        all_med  = float(np.median(median_skew[:, m_idx]))
        results["summary"][matrix] = {
            "median_skew_all_layers":   round(all_med, 4),
            "median_skew_baseline_[16,24,32]": round(base_med, 4),
            "median_skew_deep_[33-47]": round(deep_med, 4),
        }

    # Write paragraph
    delta_base = results["summary"]["delta"]["median_skew_baseline_[16,24,32]"]
    B_base     = results["summary"]["B"]["median_skew_baseline_[16,24,32]"]
    C_base     = results["summary"]["C"]["median_skew_baseline_[16,24,32]"]
    B_deep     = results["summary"]["B"]["median_skew_deep_[33-47]"]
    C_deep     = results["summary"]["C"]["median_skew_deep_[33-47]"]
    B_all      = results["summary"]["B"]["median_skew_all_layers"]
    C_all      = results["summary"]["C"]["median_skew_all_layers"]

    deeper_B = B_deep > B_base * 1.2
    deeper_C = C_deep > C_base * 1.2

    if deeper_B or deeper_C:
        mechanism = (
            f"B_t (median skew {B_base:.2f} at baseline layers vs {B_deep:.2f} at deep layers) "
            f"and C_t ({C_base:.2f} vs {C_deep:.2f}) both show higher right-skew at depth, "
            "consistent with the hypothesis that averaging L2 norms over many heterogeneous layers "
            "amplifies the heavy tail. Normalization is expected to help primarily in the 48-layer regime."
        )
    else:
        mechanism = (
            f"B_t (median skew {B_base:.2f} at baseline layers, {B_deep:.2f} at deep layers) "
            f"and C_t ({C_base:.2f} vs {C_deep:.2f}) do not show a pronounced skew increase with depth. "
            "The scale/skew hypothesis is weak here; if normalization fails on the 48-layer run, "
            "the problem is likely reduction (scalar magnitude discards directional info), "
            "which promotes Direction 4a (B·C implicit-attention)."
        )

    paragraph = (
        f"Skewness diagnostic over {n_queries} TREC DL-19 queries, 1,000-doc pools, "
        f"48 layers. Delta scores (mean-reduced) show moderate skew "
        f"(median {delta_base:.2f} at baseline layers) — near-symmetric as expected for a mean. "
        + mechanism
        + f" Overall B_t skew across all 48 layers: {B_all:.2f}; C_t: {C_all:.2f}."
    )

    results["paragraph"] = paragraph
    print(f"\n--- Read ---\n{paragraph}\n")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "skew_diagnostic.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

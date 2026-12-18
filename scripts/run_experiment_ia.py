"""Experiment IA — Implicit Attention reconstruction (causal_mechanism_spec.md §IA).

Reconstructs the per-channel implicit attention matrix:

    alpha_{i,j}^c = C_i · diag( exp( (cumΔ_i^c − cumΔ_j^c) ⊙ A[c] ) ) · B_j

for selected channels and layers on three representative Config A pairs (one each
at relevance grades 2, 1, 0 from TREC DL-19).

Three silent-failure points addressed explicitly (spec §IA):
  1. dt path: x_proj gives dt_RAW (dt_rank wide); Δ = softplus(dt_proj(dt_raw)).
  2. A convention: HF stores A = −exp(A_log), so A < 0 (decay ∈ (0,1]).
  3. |·| over d_state: alpha is signed per (i,j,channel). We sum |alpha_c| over
     d_state before aggregating channels. This discards sign cancellation —
     noted in figure captions.

Metrics per (layer, channel):
  mean_doc_to_query_frac  — mean over doc rows of |mass on query cols| / |total mass|
  max_channel_frac        — max over sampled channels of mean_doc_to_query_frac
  frac_channels_above_0.1 — fraction of sampled channels with mean_frac > 0.1

Output:
  results/ch6_implicit_attention_results.md  — per-layer metric table + interpretation
  results/figures/ia_heatmap_pair{n}.png     — 3 heatmap figures (one per pair)

Usage::
    python scripts/run_experiment_ia.py [--device auto] [--n-channels 64]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from mamba_reranker.extractor import MambaProjectionExtractor

# Three representative pairs: (qid, doc_id, relevance, query_text)
# Selected from DL-19 judged set — one pair per relevance grade, distinct queries.
PAIRS = [
    ("104861",  "5483490", 2, "cost of interior concrete flooring"),
    ("1037798", "7466652", 1, "who is robert gray"),
    ("1063750", "5442717", 0, "why did the us volunterilay enter ww1"),
]

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("results/figures")
RESULTS_FILE = RESULTS_DIR / "experiment_ia.json"
REPORT_FILE = RESULTS_DIR / "ch6_implicit_attention_results.md"
N_CHANNELS = 64     # sampled per layer for metrics
HEATMAP_LAYERS = [16, 24, 32]   # layers shown in the figure
RAND_SEED = 42


# ---------------------------------------------------------------------------
# Core: reconstruct implicit attention for a single channel
# ---------------------------------------------------------------------------

def reconstruct_alpha_channel(
    delta_c: torch.Tensor,  # (seq_len,) post-softplus Δ for channel c
    B: torch.Tensor,        # (seq_len, d_state)
    C: torch.Tensor,        # (seq_len, d_state)
    A_c: torch.Tensor,      # (d_state,) A[c, :], all negative (HF convention)
    seq_len: int,
) -> torch.Tensor:          # (seq_len, seq_len) lower-triangular, signed
    """Implicit attention for one channel c.

    alpha_{i,j} = sum_s C[i,s] * exp((cumΔ[i]-cumΔ[j]) * A_c[s]) * B[j,s]

    Upper triangle is zeroed (causal). The diff is also zeroed in the upper
    triangle before exp() to prevent overflow from exp(positive * negative_A).
    """
    device = delta_c.device
    L = seq_len
    cumDelta = delta_c[:L].float().cumsum(0)           # (L,)
    diff = cumDelta[:, None] - cumDelta[None, :]       # (L, L); ≥0 on lower tri
    tril = torch.tril(torch.ones(L, L, device=device))
    diff = diff * tril                                  # zero upper tri → avoid overflow

    # decay[i,j,s] = exp(diff[i,j] * A_c[s])  ∈ (0, 1] on lower tri
    decay = torch.exp(diff[:, :, None] * A_c[None, None, :].float())  # (L, L, d_state)
    # alpha[i,j] = C[i] · decay[i,j] · B[j] (element-wise · then sum over d_state)
    alpha = (C[:L, None, :].float() * decay * B[None, :L, :].float()).sum(-1)  # (L, L)
    return alpha * tril


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def channel_doc_to_query_frac(
    abs_alpha: torch.Tensor,  # (seq_len, seq_len) |alpha_c|
    sep_pos: int,
    seq_len: int,
) -> float:
    """Mean fraction of |alpha| from doc rows that lands on query columns."""
    doc_start = sep_pos + 1
    if doc_start >= seq_len:
        return 0.0
    doc_rows = abs_alpha[doc_start:seq_len, :]         # (n_doc, seq_len)
    query_mass = doc_rows[:, :doc_start].sum(-1)        # (n_doc,) — query + sep cols
    total_mass = doc_rows.sum(-1).clamp(min=1e-12)
    return float((query_mass / total_mass).mean())


def compute_layer_metrics(
    delta: torch.Tensor,      # (L, d_inner)
    B: torch.Tensor,          # (L, d_state)
    C: torch.Tensor,          # (L, d_state)
    A: torch.Tensor,          # (d_inner, d_state), all negative
    sep_pos: int,
    seq_len: int,
    channel_indices: list[int],
    accumulate_heatmap: bool = False,
) -> tuple[list[float], torch.Tensor | None]:
    """Compute per-channel doc-to-query fracs + optionally a mean |alpha| heatmap.

    Returns:
        per_channel_frac: list of mean_doc_to_query_frac per channel
        heatmap: (seq_len, seq_len) mean |alpha| over channels, or None
    """
    per_channel_frac: list[float] = []
    heatmap = torch.zeros(seq_len, seq_len, device=delta.device) if accumulate_heatmap else None

    for c in channel_indices:
        alpha_c = reconstruct_alpha_channel(
            delta[:seq_len, c], B[:seq_len], C[:seq_len], A[c, :], seq_len
        )
        abs_alpha_c = alpha_c.abs()
        per_channel_frac.append(channel_doc_to_query_frac(abs_alpha_c, sep_pos, seq_len))
        if heatmap is not None:
            heatmap += abs_alpha_c

    if heatmap is not None and channel_indices:
        heatmap /= len(channel_indices)

    return per_channel_frac, heatmap


def aggregate_fracs(per_channel_frac: list[float]) -> dict[str, float]:
    vals = np.array(per_channel_frac)
    return {
        "mean": float(vals.mean()),
        "max": float(vals.max()),
        "min": float(vals.min()),
        "frac_above_0.1": float((vals > 0.1).mean()),
        "frac_above_0.01": float((vals > 0.01).mean()),
    }


# ---------------------------------------------------------------------------
# Heatmap figure
# ---------------------------------------------------------------------------

def _save_heatmap_figure(
    heatmaps: dict[int, np.ndarray],  # {layer_idx: (seq_len, seq_len)}
    sep_pos: int,
    seq_len: int,
    pair_idx: int,
    rel: int,
    query_text: str,
    per_layer_metrics: dict[int, dict],
    out_path: Path,
) -> None:
    """Save a 3-panel heatmap figure (one panel per HEATMAP_LAYERS layer)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("  [WARN] matplotlib not available; skipping heatmap figure.")
        return

    n_panels = len(heatmaps)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    doc_start = sep_pos + 1

    for ax, (layer_idx, heatmap) in zip(axes, sorted(heatmaps.items())):
        # Log-scale visualisation: log(1 + |alpha|), clamped to seq_len
        H = heatmap[:seq_len, :seq_len]
        log_H = np.log1p(H)

        im = ax.imshow(log_H, cmap="inferno", aspect="auto", origin="upper",
                       interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Delineate query block (top-left) and doc block (bottom-right)
        # Query block: rows/cols 0..sep_pos
        ax.axhline(sep_pos + 0.5, color="cyan", linewidth=1.2, linestyle="--")
        ax.axvline(sep_pos + 0.5, color="cyan", linewidth=1.2, linestyle="--")

        # Label blocks
        ax.text(sep_pos / 2, sep_pos / 2, "Q→Q", color="cyan", ha="center",
                va="center", fontsize=8, alpha=0.8)
        if doc_start < seq_len:
            mid_doc = (doc_start + seq_len) / 2
            ax.text(mid_doc, mid_doc, "D→D", color="cyan", ha="center",
                    va="center", fontsize=8, alpha=0.8)
            ax.text(sep_pos / 2, mid_doc, "D→Q", color="yellow", ha="center",
                    va="center", fontsize=7, alpha=0.8)

        m = per_layer_metrics.get(layer_idx, {})
        frac_str = f"mean frac={m.get('mean', 0):.4f}"
        ax.set_title(f"Layer {layer_idx}  ({frac_str})", fontsize=9)
        ax.set_xlabel("Attended-to position (j)", fontsize=8)
        ax.set_ylabel("Attending position (i)", fontsize=8)

    title = (f"Pair {pair_idx} (rel={rel}): \"{query_text[:50]}\"\n"
             f"Sum |α_c| over {N_CHANNELS} sampled channels, log(1+·) scale.\n"
             f"Note: |·| discards sign cancellation (see §IA spec).")
    fig.suptitle(title, fontsize=9, y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--n-channels", type=int, default=N_CHANNELS)
    p.add_argument("--seed", type=int, default=RAND_SEED)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    print("Loading ir_datasets …")
    import ir_datasets
    dataset = ir_datasets.load(DATASET_ID)
    docstore = dataset.docs_store()

    print("Loading model …")
    extractor = MambaProjectionExtractor.from_pretrained(
        "state-spaces/mamba-370m-hf",
        max_length=512,
        separator="<|endoftext|>",
        device=args.device,
        dtype="float32",
        batch_size=1,
    )
    model = extractor.model
    dev = extractor.device
    d_inner = model.backbone.layers[0].mixer.dt_proj.out_features
    dt_rank = extractor.dt_rank
    d_state = extractor.d_state
    layer_indices: list[int] = extractor.layer_indices

    print(f"Model: {len(layer_indices)} layers, d_inner={d_inner}, "
          f"d_state={d_state}, dt_rank={dt_rank}")

    # Verify A convention (spec §IA point 2).
    A_test = (-torch.exp(model.backbone.layers[0].mixer.A_log)).float()
    assert (A_test < 0).all(), "Expected A < 0 (HF stores A = -exp(A_log))"
    print(f"A convention verified: A < 0 ✓ (sample A[0,0]={float(A_test[0,0]):.4f})")

    # Sample channel indices once (shared across layers and pairs for comparability).
    all_channels = list(range(d_inner))
    channel_indices = sorted(rng.sample(all_channels, min(args.n_channels, d_inner)))
    print(f"Sampled {len(channel_indices)} channels (seed={args.seed}).")

    all_results: list[dict] = []

    for pair_idx, (qid, doc_id, relevance, query_text) in enumerate(PAIRS):
        print(f"\nPair {pair_idx} (rel={relevance}): qid={qid}, did={doc_id}")
        print(f"  Query: \"{query_text}\"")

        doc = docstore.get(doc_id)
        doc_text = doc.text

        # Tokenize Config A: {query} <eos> {doc}
        input_ids, attn_mask = extractor.tokenize_batch(query_text, [doc_text])
        input_ids = input_ids.to(dev)
        attn_mask = attn_mask.to(dev)
        seq_len = int(attn_mask[0].sum())
        sep_pos = extractor._find_sep_batch(input_ids)[0]
        n_query = sep_pos       # tokens before sep (exclusive)
        n_doc = seq_len - sep_pos - 1  # tokens after sep

        print(f"  Tokenized: total={seq_len}, query={n_query}, sep=1, doc={n_doc}")

        # Capture x_proj for all layers.
        with torch.no_grad():
            storage = extractor._capture(input_ids)

        # Per-layer analysis.
        layer_metrics: dict[int, dict] = {}
        heatmaps: dict[int, np.ndarray] = {}

        for idx in layer_indices:
            mixer = model.backbone.layers[idx].mixer
            A = (-torch.exp(mixer.A_log)).float().to(dev)      # (d_inner, d_state)
            dt_proj_w = mixer.dt_proj.weight.float().to(dev)
            dt_proj_b = (mixer.dt_proj.bias.float().to(dev)
                         if mixer.dt_proj.bias is not None else None)

            x = storage[idx][0].float()                        # (L, dt_rank + 2*d_state)
            dt_raw = x[:, :dt_rank]                            # (L, dt_rank)
            B = x[:, dt_rank : dt_rank + d_state]             # (L, d_state)
            C = x[:, dt_rank + d_state :]                     # (L, d_state)

            # Reconstruct Δ (spec §IA point 1: dt_proj + softplus)
            delta = F.softplus(
                F.linear(dt_raw[:seq_len], dt_proj_w, dt_proj_b)
            )   # (seq_len, d_inner)

            accumulate = idx in HEATMAP_LAYERS
            with torch.no_grad():
                per_ch_frac, heatmap = compute_layer_metrics(
                    delta, B, C, A, sep_pos, seq_len,
                    channel_indices, accumulate_heatmap=accumulate,
                )

            m = aggregate_fracs(per_ch_frac)
            layer_metrics[idx] = m
            if heatmap is not None:
                heatmaps[idx] = heatmap.cpu().numpy()

        # Generate heatmap figure.
        fig_path = FIGURES_DIR / f"ia_heatmap_pair{pair_idx}_rel{relevance}.png"
        _save_heatmap_figure(
            heatmaps, sep_pos, seq_len,
            pair_idx, relevance, query_text,
            layer_metrics, fig_path,
        )

        # Summary metrics for this pair.
        mean_fracs = [m["mean"] for m in layer_metrics.values()]
        max_fracs = [m["max"] for m in layer_metrics.values()]
        n_above = sum(1 for m in layer_metrics.values() if m["frac_above_0.1"] > 0)

        print(f"  mean_doc_to_query_frac — across layers: "
              f"mean={np.mean(mean_fracs):.4f}  max={np.max(max_fracs):.4f}")
        print(f"  Layers with any channel above 0.1: {n_above}/{len(layer_indices)}")

        all_results.append({
            "pair_idx": pair_idx,
            "qid": qid,
            "doc_id": doc_id,
            "relevance": relevance,
            "query": query_text,
            "seq_len": seq_len,
            "sep_pos": sep_pos,
            "n_query_tokens": n_query,
            "n_doc_tokens": n_doc,
            "layer_metrics": {str(k): v for k, v in layer_metrics.items()},
        })

    # ---- Aggregate across pairs ----
    print("\n" + "="*70)
    print("Per-layer aggregate metrics (mean over 3 pairs)")
    print("="*70)
    print(f"{'Layer':>6}  {'mean_frac':>10}  {'max_frac':>10}  {'min_frac':>10}  {'frac>0.1':>10}")
    print(f"  {'-'*64}")

    agg_per_layer: dict[int, dict] = {}
    for idx in layer_indices:
        means = [r["layer_metrics"][str(idx)]["mean"] for r in all_results]
        maxs = [r["layer_metrics"][str(idx)]["max"] for r in all_results]
        mins = [r["layer_metrics"][str(idx)]["min"] for r in all_results]
        f01 = [r["layer_metrics"][str(idx)]["frac_above_0.1"] for r in all_results]
        agg_per_layer[idx] = {
            "mean_across_pairs": float(np.mean(means)),
            "max_across_pairs": float(np.mean(maxs)),
            "min_across_pairs": float(np.mean(mins)),
            "frac_above_0.1_across_pairs": float(np.mean(f01)),
        }
        print(f"  {idx:>4}   {np.mean(means):>10.4f}  {np.mean(maxs):>10.4f}  "
              f"{np.mean(mins):>10.4f}  {np.mean(f01):>10.4f}")

    # Overall summary.
    all_mean_fracs = [v["mean_across_pairs"] for v in agg_per_layer.values()]
    all_max_fracs = [v["max_across_pairs"] for v in agg_per_layer.values()]
    global_mean = float(np.mean(all_mean_fracs))
    global_max = float(np.max(all_max_fracs))
    n_layers_above_01 = sum(1 for v in agg_per_layer.values()
                            if v["frac_above_0.1_across_pairs"] > 0)

    print(f"\nGlobal: mean_frac={global_mean:.4f}  max_max_frac={global_max:.4f}  "
          f"layers_with_any_channel>0.1: {n_layers_above_01}/{len(layer_indices)}")

    if global_mean < 0.05 and global_max < 0.1:
        ia_verdict = ("LOW — block-diagonal implicit attention. "
                      "Mechanistically document-intrinsic in Config A.")
    elif global_max < 0.1:
        ia_verdict = ("LOW mean but max < 0.1 — predominantly block-diagonal. "
                      "No strong query-carrying channel found.")
    else:
        ia_verdict = ("HIGH max — sparse query-carrying channels exist. "
                      "Redirect to Experiment #4 (aggregation artifact).")

    print(f"Verdict: {ia_verdict}")
    print("="*70)

    # ---- Save results JSON ----
    results = {
        "dataset": DATASET_ID,
        "pairs": PAIRS,
        "n_channels_sampled": len(channel_indices),
        "seed": args.seed,
        "global_mean_doc_to_query_frac": global_mean,
        "global_max_channel_frac": global_max,
        "n_layers_with_any_channel_above_0.1": n_layers_above_01,
        "verdict": ia_verdict,
        "per_pair": all_results,
        "per_layer_aggregate": {str(k): v for k, v in agg_per_layer.items()},
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {RESULTS_FILE}")

    # ---- Write markdown report ----
    _write_report(results, agg_per_layer, ia_verdict, len(channel_indices), args.seed)


def _write_report(
    results: dict,
    agg_per_layer: dict[int, dict],
    verdict: str,
    n_channels: int,
    seed: int,
) -> None:
    lines = [
        "# Chapter 6 — Experiment IA: Implicit Attention Reconstruction Results",
        "",
        f"**Date:** 2026-06-18  ",
        f"**Dataset:** TREC DL-19 — 3 representative (query, document) pairs  ",
        f"**Model:** `state-spaces/mamba-370m-hf` (48 layers, d_inner=2048, d_state=16)  ",
        f"**Channels sampled per layer:** {n_channels} (seed={seed})  ",
        f"**Config:** A only — `{{query}} <eos> {{document}}`, matching rung-1/rung-2 setup  ",
        "",
        "---",
        "",
        "## 1. Reconstructed quantity",
        "",
        "For each channel *c* of d_inner and positions *i ≥ j*:",
        "",
        "$$\\alpha_{i,j}^c = \\mathbf{C}_i \\cdot "
        "\\mathrm{diag}\\!\\left(\\exp\\!\\left[(\\mathrm{cum}\\Delta_i^c - "
        "\\mathrm{cum}\\Delta_j^c) \\odot \\mathbf{a}^c\\right]\\right) "
        "\\cdot \\mathbf{B}_j$$",
        "",
        "where $\\mathbf{a}^c = A[c, :]$ (all negative; HF convention "
        "$A = -\\exp(A\\_\\log)$), "
        "$\\Delta_k^c = \\mathrm{softplus}(\\mathrm{dt\\_proj}(x\\_proj[k]))_c$.",
        "",
        "**Caution:** visualisation uses $\\sum_s |\\alpha_{i,j}^c|$ "
        "(absolute value summed over d_state). This discards sign cancellation — "
        "a modeling choice, not a given (see §IA spec note 3).",
        "",
        "## 2. Pairs",
        "",
        "| # | Query | qid | doc_id | Relevance |",
        "|---|-------|-----|--------|-----------|",
    ]
    for p in results["pairs"]:
        lines.append(f"| {p[2]} | {p[3]} | {p[0]} | {p[1]} | {p[2]} |")

    lines += [
        "",
        "## 3. Per-layer metrics (mean over 3 pairs)",
        "",
        "Metrics per layer:",
        "- `mean_frac`: mean over doc rows × sampled channels of "
        "|mass on query cols| / |total mass|",
        "- `max_frac`: max over sampled channels of `mean_frac`",
        "- `min_frac`: min over sampled channels of `mean_frac`",
        "- `frac_channels>0.1`: fraction of sampled channels with `mean_frac > 0.1`",
        "",
        "| Layer | mean_frac | max_frac | min_frac | frac_channels>0.1 |",
        "|------:|----------:|---------:|---------:|------------------:|",
    ]
    for idx, m in sorted(agg_per_layer.items()):
        lines.append(
            f"| {idx} | {m['mean_across_pairs']:.4f} | "
            f"{m['max_across_pairs']:.4f} | "
            f"{m['min_across_pairs']:.4f} | "
            f"{m['frac_above_0.1_across_pairs']:.4f} |"
        )

    global_mean = results["global_mean_doc_to_query_frac"]
    global_max = results["global_max_channel_frac"]
    n_above = results["n_layers_with_any_channel_above_0.1"]
    n_layers = len(agg_per_layer)

    lines += [
        "",
        f"**Global summary:** mean_frac={global_mean:.4f}, "
        f"max_channel_frac={global_max:.4f}, "
        f"layers with any channel > 0.1: {n_above}/{n_layers}",
        "",
        "## 4. Verdict",
        "",
        f"**{verdict}**",
        "",
        "## 5. Interpretation",
        "",
    ]

    if global_max < 0.1:
        lines += [
            "The implicit attention matrix is predominantly **block-diagonal** "
            "in Config A: document-span rows place very little mass on query-span "
            "columns across all sampled channels and all layers. This provides a "
            "mechanistic explanation for the τ_A ≈ 0.959 DOCUMENT_SIDE_BIAS finding: "
            "document tokens do not effectively look back at the query even though "
            "causal recurrence would permit it.",
            "",
            "Note that Experiment R established this effect is **positional** "
            "(causal-masking artifact, not architectural). Experiment IA confirms "
            "the mechanistic picture: the implicit attention from document rows to "
            "query columns is low, so the pooled document-span features carry "
            "minimal query-context information. The low query mass is a property "
            "of *this* input configuration and model, not of Mamba in general.",
        ]
    else:
        lines += [
            "Sparse high-mass channels exist (max_channel_frac > 0.1). "
            "This suggests a query signal pathway exists in some channels, "
            "but it may be averaged away by pooling. Redirect to Experiment #4 "
            "(aggregation artifact investigation).",
        ]

    lines += [
        "",
        "## 6. Figures",
        "",
        "Heatmaps saved to `results/figures/ia_heatmap_pair{n}_rel{r}.png`.",
        "Each figure shows three panels (layers 16, 24, 32), plotting "
        "mean |α_c| over sampled channels in log(1+·) scale. Cyan dashed "
        "lines delineate query and document blocks. Yellow labels mark the "
        "D→Q block (doc rows, query columns).",
        "",
        "## 7. Scope caveat",
        "",
        "All conclusions are scoped to Config A (`{query} <eos> {doc}`) on "
        "mamba-370m-hf (eager path). Results may differ under Config B, "
        "different prompting formats, or larger models. "
        "See `docs/causal_mechanism_spec.md` §Claim-hygiene.",
    ]

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_FILE}")


if __name__ == "__main__":
    main()

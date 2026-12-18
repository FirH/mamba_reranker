"""Plot LaTIM Doc×Query heatmap panels for strong / neutral / weak attending examples.

Two output figures are produced:

  1. **3×3 panel** (``latim_triplet.png``): rows = {strong, neutral, weak}, columns =
     {L16, L24, L32}.  Each cell shows the Doc×Query C_ij block at that layer (per-cell
     99th-percentile log-norm so no single hot pixel washes out the pattern).

  2. **All-layer mean panel** (``latim_triplet_mean48.png``): one column per category, each
     heatmap is the element-wise mean of C_ij across ALL 48 layers (single forward pass
     reused across all layers).

Memory note: only the Doc×Query block is materialised per layer
(O(|doc|·|query|·d_inner·d_state)), not the full n×n matrix.

Usage::
    python scripts/plot_latim_triplet.py [--layers 16,24,32]
                                         [--samples 20]
                                         [--device auto]
                                         [--cij c2]
                                         [--out results/figures/latim_triplet.png]
                                         [--out-mean results/figures/latim_triplet_mean48.png]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

from latim.aggregate import cij_from_contributions
from latim.capture import capture_hidden_states, span_indices, tokenize_pair
from latim.contribs import token_contributions_block
from latim.decompose import attention_block, compute_ABC

# ── global: force all text to black ──────────────────────────────────────────
plt.rcParams.update({
    "text.color":          "black",
    "axes.labelcolor":     "black",
    "xtick.color":         "black",
    "ytick.color":         "black",
    "axes.edgecolor":      "black",
    "axes.titlecolor":     "black",
})

# ── defaults ──────────────────────────────────────────────────────────────────

DATASET_ID   = "msmarco-passage/trec-dl-2019/judged"
MODEL_NAME   = "state-spaces/mamba-370m-hf"
OUT_DEFAULT  = Path("results/figures/latim_triplet.png")
OUT_MEAN_DEF = Path("results/figures/latim_triplet_mean48.png")
FIGURES_DIR  = Path("results/figures")
MAX_DOC_DISP = 40   # max doc-token rows shown on y-axis


# ── core ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _run_once(model, tokenizer, query: str, doc: str, max_length: int):
    """Single forward pass; returns (hidden_states, doc_idx, query_idx, token_ids)."""
    device    = next(model.parameters()).device
    input_ids = tokenize_pair(tokenizer, query, doc, max_length=max_length).to(device)
    spans     = span_indices(input_ids, tokenizer.eos_token_id)
    doc_idx   = torch.tensor(spans.doc,   dtype=torch.long, device=device)
    query_idx = torch.tensor(spans.query, dtype=torch.long, device=device)
    hs        = capture_hidden_states(model, input_ids)
    return hs, doc_idx, query_idx, spans, input_ids[0].tolist()


def _cij_at_layer(model, hs, doc_idx, query_idx, layer: int, cij_method: str) -> torch.Tensor:
    """Compute Doc×Query C_ij block at one layer given cached hidden states."""
    blk = model.backbone.layers[layer]
    nhs = blk.norm(hs[layer].to(blk.norm.weight.dtype))
    dec = compute_ABC(blk.mixer, nhs)
    att = attention_block(dec.dA, dec.dB, dec.C, doc_idx, query_idx)
    yij = token_contributions_block(
        att, dec.phi, dec.gate, blk.mixer.out_proj.weight,
        doc_idx, query_idx, D=None,
    )
    return cij_from_contributions(yij, method=cij_method).cpu()


@torch.no_grad()
def doc_query_cij(model, tokenizer, query, doc, layer, *, cij_method="c2", max_length=192):
    """C_ij block at a single layer (separate forward pass)."""
    hs, doc_idx, query_idx, spans, token_ids = _run_once(model, tokenizer, query, doc, max_length)
    if not spans.doc or not spans.query:
        return torch.zeros(1, 1), spans, token_ids
    cij = _cij_at_layer(model, hs, doc_idx, query_idx, layer, cij_method)
    return cij, spans, token_ids


@torch.no_grad()
def doc_query_cij_mean_all(
    model, tokenizer, query, doc, num_layers, *, cij_method="c2", max_length=192
) -> tuple[torch.Tensor, object, list[int]]:
    """Mean C_ij across ALL layers in a single forward pass."""
    hs, doc_idx, query_idx, spans, token_ids = _run_once(model, tokenizer, query, doc, max_length)
    if not spans.doc or not spans.query:
        return torch.zeros(1, 1), spans, token_ids
    acc = None
    for layer in range(num_layers):
        cij = _cij_at_layer(model, hs, doc_idx, query_idx, layer, cij_method)
        acc = cij if acc is None else acc + cij
    mean_cij = acc / num_layers
    return mean_cij, spans, token_ids


# ── helpers ───────────────────────────────────────────────────────────────────

def clean_token(tok: str) -> str:
    return tok.replace("Ġ", " ").replace("Ċ", "\\n").strip() or tok


def block_score(cij: torch.Tensor) -> float:
    return float(cij.mean().item()) if cij.numel() else 0.0


def search_best_pair(samples, model, tokenizer, mid_layer, cij_method, mode,
                     all_scores=None):
    scored = []
    for qid, did, doc_text, rel, query in samples:
        cb, _, _ = doc_query_cij(model, tokenizer, query, doc_text, mid_layer,
                                  cij_method=cij_method)
        score = block_score(cb)
        scored.append((score, qid, did, doc_text, rel, query))
        print(f"  [{mode}] qid={qid} did={did} rel={rel} score={score:.4f}")

    scores_only = [s for s, *_ in scored]
    if mode == "high":
        best = max(scored, key=lambda x: x[0])
    elif mode == "low":
        best = min(scored, key=lambda x: x[0])
    else:
        ref    = all_scores or scores_only
        median = float(np.median(ref))
        best   = min(scored, key=lambda x: abs(x[0] - median))

    score, qid, did, doc_text, rel, query = best
    return query, doc_text, f"qid={qid}  rel={rel}", f"{qid}/{did}", score


def cell_norm_99p(cij: torch.Tensor) -> mcolors.Normalize:
    H    = np.log1p(cij.float().numpy()).ravel()
    vmin = float(H.min())
    vmax = float(np.percentile(H, 99)) if H.size > 1 else float(H.max())
    return mcolors.Normalize(vmin=vmin, vmax=max(vmax, vmin + 1e-6))


# ── plotting ──────────────────────────────────────────────────────────────────

def _y_ticks(doc_toks, show):
    n = len(doc_toks)
    if n <= MAX_DOC_DISP:
        ticks = list(range(n))
        labels = doc_toks if show else [""] * n
    else:
        step   = max(1, n // MAX_DOC_DISP)
        ticks  = list(range(0, n, step))
        labels = [doc_toks[t] for t in ticks] if show else [""] * len(ticks)
    return ticks, labels


def draw_cell(ax, cij, spans, token_ids, tokenizer, norm, title,
              show_x, show_y):
    H = np.log1p(cij.float().numpy())
    toks     = tokenizer.convert_ids_to_tokens(token_ids)
    doc_toks = [clean_token(toks[i]) for i in spans.doc]
    q_toks   = [clean_token(toks[j]) for j in spans.query]

    ax.imshow(H, cmap="inferno", aspect="auto", origin="upper", norm=norm)
    ax.set_title(title, fontsize=8, pad=4, color="black")

    # x-axis: query tokens
    if len(q_toks) <= 30:
        ax.set_xticks(range(len(q_toks)))
        ax.set_xticklabels(q_toks if show_x else [""] * len(q_toks),
                           rotation=90, fontsize=5, color="black")
    else:
        ax.set_xticks([])

    # y-axis: doc tokens
    yticks, ylabels = _y_ticks(doc_toks, show_y)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=4.5, color="black")

    if show_x:
        ax.set_xlabel("query token →", fontsize=7, color="black")
    if show_y:
        ax.set_ylabel("doc token ↓",   fontsize=7, color="black")

    for spine in ax.spines.values():
        spine.set_edgecolor("black")
    ax.tick_params(colors="black")


def add_colorbar(fig, cax, norm, label):
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=norm)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, label=label, orientation="vertical")
    cb.set_label(label, color="black", fontsize=7)
    cax.tick_params(colors="black", labelsize=6)
    cax.yaxis.label.set_color("black")


# ── figure 1: 3×3 panel ───────────────────────────────────────────────────────

def plot_triplet_panel(pairs, data, layers, norms, cij_method, out_path):
    nrows, ncols = len(pairs), len(layers)
    fig_w = max(14, ncols * 5)
    fig_h = max(11, nrows * 4.5)

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs  = GridSpec(nrows, ncols + 1, figure=fig,
                   width_ratios=[*([1] * ncols), 0.04],
                   hspace=0.6, wspace=0.4)
    axes     = [[fig.add_subplot(gs[r, c]) for c in range(ncols)] for r in range(nrows)]
    cbar_axs = [fig.add_subplot(gs[r, ncols]) for r in range(nrows)]

    row_labels = [cat  for cat, *_ in pairs]
    pair_lbls  = [lbl  for _, _, _, lbl, _ in pairs]

    for r, (row_label, p_label, row_norms, row_data) in enumerate(
        zip(row_labels, pair_lbls, norms, data)
    ):
        for c, (layer, norm, (cij, spans, token_ids)) in enumerate(
            zip(layers, row_norms, row_data)
        ):
            ax    = axes[r][c]
            score = block_score(cij)
            draw_cell(ax, cij, spans, token_ids, tokenizer_ref[0], norm,
                      title=f"Layer {layer}  (mean={score:.4f})",
                      show_x=(r == nrows - 1),
                      show_y=(c == 0))
            if c == 0:
                ax.set_ylabel(f"{row_label}\n{p_label}\n\ndoc token ↓",
                               fontsize=7, color="black", labelpad=4)

        # Colourbar keyed to the middle layer (L24)
        add_colorbar(fig, cbar_axs[r], row_norms[1], "log1p C_ij (L24 ref)")

    fig.suptitle(
        f"LaTIM ({cij_method.upper()}) — Doc×Query Interaction  |  TREC DL-19\n"
        "Rows: strong / neutral / weak attending  ·  Columns: layer depth",
        fontsize=10, color="black", y=1.02,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved 3×3 panel  → {out_path}")


# ── figure 2: 48-layer mean panel ────────────────────────────────────────────

def plot_mean48_panel(pairs, mean_data, num_layers, cij_method, out_path):
    ncols = len(pairs)
    fig_w = max(14, ncols * 5)
    fig_h = 5.5

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs  = GridSpec(1, ncols + 1, figure=fig,
                   width_ratios=[*([1] * ncols), 0.04],
                   hspace=0.4, wspace=0.4)
    axes    = [fig.add_subplot(gs[0, c]) for c in range(ncols)]
    cbar_ax = fig.add_subplot(gs[0, ncols])

    row_labels = [cat  for cat, *_ in pairs]
    pair_lbls  = [lbl  for _, _, _, lbl, _ in pairs]

    all_norms = [cell_norm_99p(cij) for cij, _, _ in mean_data]

    for c, (row_label, p_label, norm, (cij, spans, token_ids)) in enumerate(
        zip(row_labels, pair_lbls, all_norms, mean_data)
    ):
        score = block_score(cij)
        draw_cell(axes[c], cij, spans, token_ids, tokenizer_ref[0], norm,
                  title=f"{row_label}\n{p_label}\nmean={score:.4f}",
                  show_x=True,
                  show_y=(c == 0))

    # Single shared colourbar (last cell's norm as reference)
    add_colorbar(fig, cbar_ax, all_norms[-1], "log1p C_ij (mean 48 L)")

    fig.suptitle(
        f"LaTIM ({cij_method.upper()}) — Doc×Query Mean across all {num_layers} layers  |  TREC DL-19",
        fontsize=10, color="black", y=1.04,
    )
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved mean-{num_layers} panel → {out_path}")


# ── main ──────────────────────────────────────────────────────────────────────

# Module-level ref so plot helpers can reach the tokenizer without threading it
# through every call (it's set once inside main before any plot call).
tokenizer_ref: list = []


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers",     default="16,24,32")
    p.add_argument("--samples",    type=int, default=20)
    p.add_argument("--device",     default="auto")
    p.add_argument("--cij",        default="c2", choices=["c2", "c1", "alti"])
    p.add_argument("--out",        default=str(OUT_DEFAULT))
    p.add_argument("--out-mean",   default=str(OUT_MEAN_DEF))
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--max-length", type=int, default=192)
    args = p.parse_args()

    layers    = [int(x) for x in args.layers.split(",")]
    assert len(layers) == 3, "Exactly 3 layers required (e.g. --layers 16,24,32)"
    mid_layer = layers[1]
    random.seed(args.seed)

    # ── dataset ───────────────────────────────────────────────────────────────
    print("Loading ir_datasets …")
    import ir_datasets

    dataset  = ir_datasets.load(DATASET_ID)
    docstore = dataset.docs_store()

    qrels: dict[str, dict[str, int]] = {}
    for qrel in dataset.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = qrel.relevance

    queries: dict[str, str] = {q.query_id: q.text for q in dataset.queries_iter()}

    buckets: dict[int, list] = {0: [], 1: [], 2: []}
    for qid, dids in qrels.items():
        qtext = queries.get(qid, "")
        if not qtext:
            continue
        for did, rel in dids.items():
            bucket = min(rel, 2)
            try:
                doc_text = docstore.get(did).text
            except Exception:
                continue
            if not doc_text.strip():
                continue
            buckets[bucket].append((qid, did, doc_text, rel, qtext))

    for bucket, items in buckets.items():
        print(f"  bucket rel={bucket}: {len(items)} judged pairs")

    # ── model ─────────────────────────────────────────────────────────────────
    print("\nLoading model …")
    from transformers import AutoTokenizer, MambaForCausalLM

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto" else torch.device(args.device)
    )
    model     = MambaForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model.config.use_cache = False
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer_ref.append(tokenizer)     # expose to plot helpers

    num_layers = len(model.backbone.layers)
    print(f"  model has {num_layers} layers")

    cij_kw = dict(cij_method=args.cij, max_length=args.max_length)

    # ── search representative pairs ───────────────────────────────────────────
    def samp(b): return random.sample(buckets[b], min(args.samples, len(buckets[b])))

    print(f"\nSearching STRONG pair (rel=2, n={args.samples}) …")
    strong_s = samp(2)
    sq, sd, sl, sk, ss = search_best_pair(strong_s, model, tokenizer, mid_layer,
                                           args.cij, "high")

    print(f"\nSearching WEAK pair (rel=0, n={args.samples}) …")
    weak_s = samp(0)
    wq, wd, wl, wk, ws = search_best_pair(weak_s, model, tokenizer, mid_layer,
                                            args.cij, "low")

    all_mid = []
    for qid, did, doc_text, rel, query in strong_s + weak_s:
        cb, _, _ = doc_query_cij(model, tokenizer, query, doc_text, mid_layer, **cij_kw)
        all_mid.append(block_score(cb))

    print(f"\nSearching NEUTRAL pair (rel=1, n={args.samples}) …")
    neutral_s = samp(1)
    nq, nd, nl, nk, ns = search_best_pair(neutral_s, model, tokenizer, mid_layer,
                                            args.cij, "neutral", all_scores=all_mid)

    pairs = [
        ("Strong",  sq, sd, sl, ss),
        ("Neutral", nq, nd, nl, ns),
        ("Weak",    wq, wd, wl, ws),
    ]

    print("\n" + "=" * 64)
    for cat, q, d, label, score in pairs:
        print(f"  {cat:7s}: L{mid_layer}-score={score:.4f}  {label}")
        print(f"           query: {q!r}")
        print(f"           doc:   {d[:100]!r}…")

    # ── Figure 1: 3×3 — per-layer blocks ─────────────────────────────────────
    print(f"\nComputing Doc×Query C_ij for 3 pairs × {len(layers)} layers …")
    data: list[list] = []
    for cat, q, d, label, _ in pairs:
        row = []
        for layer in layers:
            print(f"  {cat} / L{layer} …")
            cij, spans, token_ids = doc_query_cij(
                model, tokenizer, q, d, layer, **cij_kw
            )
            row.append((cij, spans, token_ids))
        data.append(row)

    norms = [[cell_norm_99p(cb) for cb, _, _ in row] for row in data]

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plot_triplet_panel(pairs, data, layers, norms, args.cij, out_path)

    # ── Figure 2: mean across all 48 layers ──────────────────────────────────
    print(f"\nComputing mean C_ij across all {num_layers} layers for 3 pairs …")
    mean_data = []
    for cat, q, d, label, _ in pairs:
        print(f"  {cat} …")
        mean_cij, spans, token_ids = doc_query_cij_mean_all(
            model, tokenizer, q, d, num_layers, **cij_kw
        )
        mean_data.append((mean_cij, spans, token_ids))

    out_mean = Path(args.out_mean)
    out_mean.parent.mkdir(parents=True, exist_ok=True)
    plot_mean48_panel(pairs, mean_data, num_layers, args.cij, out_mean)

    # ── summary ───────────────────────────────────────────────────────────────
    print("\nSelected pairs summary:")
    print(f"  {'Category':8s}  {'Score@L'+str(mid_layer):>12s}  Pair")
    for cat, _, _, label, score in pairs:
        print(f"  {cat:8s}  {score:12.4f}  {label}")


if __name__ == "__main__":
    main()

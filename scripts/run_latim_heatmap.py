"""LaTIM heatmap sanity check (spec §6.1) on representative TREC DL-19 pairs.

Reproduces a LaTIM(ℓ₂) interaction heatmap for a few (query, document) pairs at middle
layers and verifies the spec §6.1 expectation: in the ``Doc × Query`` block, document
tokens that lexically overlap the query should light up. A flat block would indicate a
wrong input ordering or span-indexing bug.

For each pair we render the full ``C_ij`` matrix (token labels on both axes) and report,
for the ``Doc × Query`` block, the document tokens with the strongest mean interaction —
so lexical overlap can be eyeballed against the figure and quantified.

Usage::
    python scripts/run_latim_heatmap.py [--layers 16,24,32] [--device auto]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from latim.validate import full_cij_matrix

DATASET_ID = "msmarco-passage/trec-dl-2019/judged"
FIGURES_DIR = Path("results/figures")
RESULTS_FILE = Path("results/latim_heatmap.json")
MODEL_NAME = "state-spaces/mamba-370m-hf"

# One pair per relevance grade (reused from the implicit-attention experiment for
# continuity): (qid, doc_id, relevance, query_text).
PAIRS = [
    ("104861", "5483490", 2, "cost of interior concrete flooring"),
    ("1063750", "5442717", 0, "why did the us volunterilay enter ww1"),
]


def clean_token(tok: str) -> str:
    """Strip the GPT-NeoX leading-space marker for readable axis labels."""
    return tok.replace("Ġ", " ").replace("Ċ", "\\n").strip() or tok


def render_heatmap(
    cij: torch.Tensor, labels: list[str], sep: int, layer: int, title: str, out: Path
) -> None:
    """Save a single-layer ``C_ij`` heatmap with the query/doc boundary marked."""
    H = cij.detach().cpu().float().numpy()
    H = np.log1p(H)  # log1p for dynamic range (C_ij ≥ 0)
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.35), max(6, len(labels) * 0.35)))
    im = ax.imshow(H, cmap="inferno", aspect="auto", origin="upper")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    # Mark the query/document boundary (separator at position `sep`).
    ax.axhline(sep + 0.5, color="cyan", lw=0.8)
    ax.axvline(sep + 0.5, color="cyan", lw=0.8)
    ax.set_xlabel("source token j  (query left of line)")
    ax.set_ylabel("destination token i  (doc below line)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="log1p C_ij")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def block_summary(
    cij: torch.Tensor, labels: list[str], spans
) -> list[tuple[str, float]]:
    """Top document tokens by mean interaction with the query span (Doc×Query block)."""
    doc = spans.doc
    q = spans.query
    if not q:
        return []
    block = cij[doc][:, q]  # (|Doc|, |Query|)
    per_doc = block.mean(dim=1)  # mean over query columns
    order = torch.argsort(per_doc, descending=True)
    return [(clean_token(labels[doc[i]]), float(per_doc[i])) for i in order[:10].tolist()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", default="16,24,32")
    p.add_argument("--device", default="auto")
    p.add_argument("--cij", default="c2", choices=["c2", "c1", "alti"])
    args = p.parse_args()
    layers = [int(x) for x in args.layers.split(",")]

    print("Loading ir_datasets …")
    import ir_datasets

    dataset = ir_datasets.load(DATASET_ID)
    docstore = dataset.docs_store()

    print("Loading model …")
    from transformers import AutoTokenizer, MambaForCausalLM

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    model = MambaForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32)
    model.config.use_cache = False
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results: dict = {"dataset": DATASET_ID, "cij": args.cij, "pairs": []}

    for pair_idx, (qid, doc_id, relevance, query_text) in enumerate(PAIRS):
        doc_text = docstore.get(doc_id).text
        print(f"\n{'='*64}\nPair {pair_idx} (rel={relevance}): qid={qid} doc={doc_id}")
        print(f"  query: {query_text!r}")
        print(f"  doc:   {doc_text[:90]!r}…")
        pair_rec: dict = {
            "qid": qid, "doc_id": doc_id, "relevance": relevance,
            "query": query_text, "layers": {},
        }
        for layer in layers:
            cij, spans, token_ids = full_cij_matrix(
                model, tokenizer, query_text, doc_text, layer,
                cij_method=args.cij, max_length=256,
            )
            labels = [clean_token(t) for t in tokenizer.convert_ids_to_tokens(token_ids)]
            top = block_summary(cij, tokenizer.convert_ids_to_tokens(token_ids), spans)
            # Sanity metric: per-doc-token share of its (causal) interaction mass that
            # lands on query columns, averaged over doc tokens.
            doc, q = spans.doc, spans.query
            block = cij[doc][:, q]                       # (|Doc|, |Query|)
            full_doc_rows = cij[doc]                     # (|Doc|, n) full causal row
            share = (block.sum(dim=1) / full_doc_rows.sum(dim=1).clamp(min=1e-12)).mean().item()
            print(f"  layer {layer:>2}: doc→query mean share={share:.3f} ; "
                  f"top doc tokens by Doc×Q mean interaction:")
            print("      " + ", ".join(f"{t!s}({v:.2g})" for t, v in top[:6]))
            fig_path = FIGURES_DIR / f"latim_heatmap_pair{pair_idx}_rel{relevance}_L{layer}.png"
            render_heatmap(
                cij, labels, spans.sep, layer,
                f"LaTIM({args.cij}) C_ij — qid={qid} rel={relevance} layer={layer}",
                fig_path,
            )
            pair_rec["layers"][str(layer)] = {
                "doc_to_query_share": share,
                "top_doc_tokens": [[t, v] for t, v in top],
                "figure": str(fig_path),
            }
        results["pairs"].append(pair_rec)

    with open(RESULTS_FILE, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nWrote {RESULTS_FILE} and {len(PAIRS) * len(layers)} figures to {FIGURES_DIR}")
    print("\nSanity check (spec §6.1): the Doc×Query block should NOT be flat — document "
          "tokens overlapping the query (e.g. 'concrete', 'flooring', 'cost') should rank "
          "high in the top-doc-tokens list above. A flat block ⇒ span/order bug.")


if __name__ == "__main__":
    main()

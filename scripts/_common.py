"""Shared helpers for the end-to-end run scripts.

Provides config loading, seeding, results I/O, the core scoring pipeline, and a fully
offline ``--smoke`` path (a tiny randomly-initialized Mamba plus synthetic data) so the
whole pipeline can be exercised end-to-end without downloading models or corpora.
"""

from __future__ import annotations

import csv
import json
import random
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

from mamba_reranker.ablation import ABLATION_RANKERS, AblationRunner
from mamba_reranker.evaluator import Evaluator
from mamba_reranker.extractor import MambaProjectionExtractor
from mamba_reranker.rrf import ReciprocalRankFusion
from mamba_reranker.scorer import DocumentScorer, PerMatrixRanker

QueriesCandidates = dict[str, tuple[str, list[tuple[str, str]]]]
Qrels = dict[str, dict[str, int]]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a dict."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy (if present), and torch for reproducible scores."""
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a dependency
        pass


def ensure_results_dir(config: dict[str, Any]) -> Path:
    """Create and return the results directory from config (default ``results``)."""
    results_dir = Path(config.get("results_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


# --------------------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------------------


def save_checkpoint(
    checkpoint_dir: Path,
    per_query_rankings: dict[str, dict[str, dict[str, int]]],
    vram_rows: list[dict[str, Any]],
    rolling_metrics: dict[str, float],
    qid: str,
) -> None:
    """Persist rankings + VRAM state and append one row to the rolling-metrics CSV.

    Writes two files inside *checkpoint_dir*:
    - ``checkpoint.json``: full ``per_query_rankings`` and ``vram_rows`` (overwritten each call).
    - ``rolling_metrics.csv``: one appended row per query with cumulative metrics.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_dir / "checkpoint.json", "w", encoding="utf-8") as fh:
        json.dump({"per_query_rankings": per_query_rankings, "vram_rows": vram_rows}, fh)
    metrics_path = checkpoint_dir / "rolling_metrics.csv"
    write_header = not metrics_path.exists()
    with open(metrics_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if write_header:
            writer.writerow(["queries_scored", "last_query_id", *_METRIC_ORDER])
        writer.writerow(
            [len(per_query_rankings), qid, *[f"{rolling_metrics.get(m, 0.0):.6f}" for m in _METRIC_ORDER]]
        )


def load_checkpoint(
    checkpoint_dir: Path,
) -> tuple[dict[str, dict[str, dict[str, int]]] | None, list[dict[str, Any]] | None]:
    """Load a previously saved checkpoint, or return ``(None, None)`` if none exists."""
    state_path = checkpoint_dir / "checkpoint.json"
    if not state_path.exists():
        return None, None
    with open(state_path, encoding="utf-8") as fh:
        data = json.load(fh)
    per_query_rankings: dict[str, dict[str, dict[str, int]]] = {
        qid: {
            name: {doc_id: int(rank) for doc_id, rank in ranks.items()}
            for name, ranks in matrices.items()
        }
        for qid, matrices in data["per_query_rankings"].items()
    }
    return per_query_rankings, data.get("vram_rows", [])


# --------------------------------------------------------------------------------------
# Offline smoke fixtures
# --------------------------------------------------------------------------------------


class SmokeTokenizer:
    """Minimal offline char-level tokenizer mimicking the GPT-NeoX separator behavior.

    Token id 0 is reserved as the ``<|endoftext|>`` separator (``eos_token_id``); all
    other characters map to ids ``1 .. vocab_size - 1``. This lets the smoke path build
    inputs of the form ``{query} <|endoftext|> {document}`` without any download.
    """

    eos_token_id = 0

    def __init__(self, vocab_size: int = 256, separator: str = "<|endoftext|>") -> None:
        self.vocab_size = vocab_size
        self.separator = separator

    def __call__(
        self,
        text: str | list[str],
        max_length: int = 512,
        truncation: bool = True,
        padding: bool | str = False,
        return_tensors: str = "pt",
    ) -> dict[str, torch.Tensor]:
        texts = [text] if isinstance(text, str) else text
        all_ids: list[list[int]] = []
        for t in texts:
            ids: list[int] = []
            for i, part in enumerate(t.split(self.separator)):
                if i > 0:  # after the first segment, insert the separator token (id 0) between query and document
                    ids.append(self.eos_token_id)
                for ch in part.strip():
                    ids.append(1 + (ord(ch) % (self.vocab_size - 1)))  # map char to [1, vocab_size-1], reserving 0 for the separator
            if not ids:  # guard against empty strings: ensure at least one token so the tensor is non-empty
                ids = [1]
            if truncation and len(ids) > max_length:
                ids = ids[:max_length]
            all_ids.append(ids)

        if padding:
            max_len = max(len(ids) for ids in all_ids)
            attention_masks: list[list[int]] = []
            for ids in all_ids:
                pad_len = max_len - len(ids)
                attention_masks.append([1] * len(ids) + [0] * pad_len)
                ids += [self.eos_token_id] * pad_len  # pad with eos_token_id (0) to match separator id convention
            return {
                "input_ids": torch.tensor(all_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            }

        attention_masks = [[1] * len(ids) for ids in all_ids]
        return {
            "input_ids": torch.tensor(all_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
        }


def build_smoke_extractor(seed: int = 42) -> MambaProjectionExtractor:
    """Build a tiny randomly-initialized Mamba extractor for offline end-to-end runs."""
    from transformers import MambaConfig, MambaForCausalLM

    set_seed(seed)
    config = MambaConfig(
        vocab_size=256,
        hidden_size=64,  # tiny hidden dimension so forward passes are fast on CPU
        num_hidden_layers=4,  # 4 layers gives valid layer indices 0-3 (scripts use indices 1, 2, 2 by default)
        state_size=16,  # d_state (SSM state dimension); also controls B_t / C_t split sizes
        expand=2,
        conv_kernel=4,
    )
    model = MambaForCausalLM(config)
    tokenizer = SmokeTokenizer(vocab_size=256)
    return MambaProjectionExtractor(model, tokenizer, max_length=64, device="cpu")  # CPU enforces the eager (non-fused) forward path required by the hook


def build_synthetic_dataset() -> tuple[QueriesCandidates, Qrels, list[str]]:
    """Build a small synthetic queries/candidates/qrels fixture for the smoke path."""
    topics = {
        "q1": ("what is photosynthesis", "plants convert sunlight into chemical energy"),
        "q2": ("capital of france", "paris is the capital and largest city of france"),
        "q3": ("how do vaccines work", "vaccines train the immune system to recognize pathogens"),
        "q4": ("speed of light value", "light travels at about 299792 kilometers per second"),
    }
    distractors = [
        "a recipe for chocolate chip cookies with butter and sugar",
        "the history of the roman empire spanned many centuries",
        "stock markets fluctuate based on investor sentiment",
        "mountains form through tectonic plate collisions over time",
        "the novel was praised for its vivid characterization",
    ]
    queries_candidates: QueriesCandidates = {}
    qrels: Qrels = {}
    for qid, (query, relevant_doc) in topics.items():
        candidates = [(f"{qid}_rel", relevant_doc)]
        for j, dist in enumerate(distractors):
            candidates.append((f"{qid}_neg{j}", dist))
        queries_candidates[qid] = (query, candidates)
        qrels[qid] = {f"{qid}_rel": 1}
        for j in range(len(distractors)):
            qrels[qid][f"{qid}_neg{j}"] = 0
    query_pool = [query for query, _ in topics.values()]
    return queries_candidates, qrels, query_pool


# --------------------------------------------------------------------------------------
# Core pipeline
# --------------------------------------------------------------------------------------


def run_scoring_pipeline(
    extractor: MambaProjectionExtractor,
    queries_candidates: QueriesCandidates,
    *,
    checkpoint_dir: Path | None = None,
    qrels: Qrels | None = None,
    evaluator: Evaluator | None = None,
    rrf: ReciprocalRankFusion | None = None,
) -> tuple[dict[str, dict[str, dict[str, int]]], list[dict[str, Any]]]:
    """Score every candidate set and produce per-matrix rankings plus a VRAM log.

    Args:
        extractor: Configured projection extractor.
        queries_candidates: ``{query_id: (query, [(doc_id, doc_text), ...])}``.
        checkpoint_dir: If set, save a checkpoint after every query and append rolling
            metrics to ``<checkpoint_dir>/rolling_metrics.csv``.  On restart the
            pipeline resumes from the last saved state, skipping already-scored queries.
        qrels: Required for rolling-metrics computation in checkpoint mode.
        evaluator: Required for rolling-metrics computation in checkpoint mode.
        rrf: Required for rolling-metrics computation in checkpoint mode.

    Returns:
        Tuple ``(per_query_rankings, vram_rows)`` where ``per_query_rankings`` is
        ``{query_id: {ranker_name: {doc_id: rank}}}`` and ``vram_rows`` is a list of
        ``{"query_id", "num_candidates", "peak_vram_mb"}`` dicts.
    """
    scorer = DocumentScorer(extractor)
    ranker = PerMatrixRanker()
    per_query_rankings: dict[str, dict[str, dict[str, int]]] = {}
    vram_rows: list[dict[str, Any]] = []

    if checkpoint_dir is not None:
        loaded_rankings, loaded_vram = load_checkpoint(checkpoint_dir)
        if loaded_rankings is not None:
            per_query_rankings = loaded_rankings
            vram_rows = loaded_vram or []
            print(f"Resumed from checkpoint: {len(per_query_rankings)} queries already scored.")

    can_compute_metrics = checkpoint_dir is not None and qrels is not None and evaluator is not None and rrf is not None

    for qid, (query, candidates) in tqdm(queries_candidates.items(), desc="Scoring", unit="q"):
        if qid in per_query_rankings:  # already scored in a previous (interrupted) run
            continue
        extractor.reset_peak_memory()  # zero the peak counter before each query so the log reflects per-query cost, not cumulative
        candidate_scores = scorer.score_candidates(query, candidates)  # returns {doc_id: {matrix_name: scalar}} for all candidates of this query
        per_query_rankings[qid] = ranker.rank_all(candidate_scores)  # produce three separate rankings: one per selectivity matrix (Δ_t, B_t, C_t)
        vram_rows.append(  # record VRAM headroom after each query batch to detect memory regressions
            {
                "query_id": qid,
                "num_candidates": len(candidates),
                "batch_size": extractor.batch_size,
                "peak_vram_mb": round(extractor.peak_memory_mb(), 3),
            }
        )
        if checkpoint_dir is not None:
            rolling_metrics: dict[str, float] = {}
            if can_compute_metrics:
                partial_run = build_full_run(per_query_rankings, rrf)  # type: ignore[arg-type]
                partial_qrels = {q: qrels[q] for q in per_query_rankings if q in qrels}  # type: ignore[index]
                rolling_metrics = evaluator.evaluate(partial_qrels, partial_run)  # type: ignore[union-attr]
            save_checkpoint(checkpoint_dir, per_query_rankings, vram_rows, rolling_metrics, qid)

    return per_query_rankings, vram_rows


def build_full_run(
    per_query_rankings: dict[str, dict[str, dict[str, int]]],
    rrf: ReciprocalRankFusion,
) -> dict[str, dict[str, float]]:
    """Fuse all three matrices per query into the headline ('full') run."""
    run: dict[str, dict[str, float]] = {}
    for qid, rankings in per_query_rankings.items():
        chosen = {name: rankings[name] for name in ABLATION_RANKERS["full"]}
        run[qid] = {doc_id: score for doc_id, score in rrf.rank(chosen)}
    return run


# --------------------------------------------------------------------------------------
# Reporting / I/O
# --------------------------------------------------------------------------------------

_METRIC_ORDER = ["MRR@10", "MRR@100", "MRR@1000", "NDCG@10", "NDCG@100", "NDCG@1000"]


def format_metrics(metrics: dict[str, float]) -> str:
    """Format a metrics dict as a single aligned line."""
    return "  ".join(f"{name}={metrics.get(name, 0.0):.4f}" for name in _METRIC_ORDER)


def print_metrics_table(title: str, metrics: dict[str, float]) -> None:
    """Print a single headline metrics block."""
    print(f"\n=== {title} ===")
    print(format_metrics(metrics))


def print_ablation_table(table: dict[str, dict[str, float]]) -> None:
    """Print the ablation table to stdout."""
    print("\n=== Ablation table ===")
    header = f"{'ablation':<16}" + "".join(f"{name:>12}" for name in _METRIC_ORDER)
    print(header)
    print("-" * len(header))
    for name, metrics in table.items():
        row = f"{name:<16}" + "".join(f"{metrics.get(m, 0.0):>12.4f}" for m in _METRIC_ORDER)
        print(row)


def write_ablation_csv(table: dict[str, dict[str, float]], path: str | Path) -> None:
    """Write the ablation table to a CSV with columns ablation + metric names."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ablation", *_METRIC_ORDER])
        for name, metrics in table.items():
            writer.writerow([name, *[f"{metrics.get(m, 0.0):.6f}" for m in _METRIC_ORDER]])


def write_vram_csv(rows: list[dict[str, Any]], path: str | Path) -> None:
    """Write the per-query peak-VRAM log to CSV."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "num_candidates", "batch_size", "peak_vram_mb"])
        for row in rows:
            writer.writerow([row["query_id"], row["num_candidates"], row.get("batch_size", 1), row["peak_vram_mb"]])


def _load_run_file(path: str | Path, top_k: int) -> dict[str, list[str]]:
    """Load a TREC run file into ``{query_id: [doc_id, ...]}`` (top-K per query)."""
    by_query: dict[str, list[tuple[float, str]]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 6:  # skip malformed or comment lines that don't have the full 6-column TREC format
                continue
            qid, _q0, doc_id, _rank, score, _tag = fields[:6]  # TREC run format: qid Q0 docid rank score tag
            by_query.setdefault(qid, []).append((float(score), doc_id))
    candidates: dict[str, list[str]] = {}
    for qid, scored in by_query.items():
        scored.sort(key=lambda item: (-item[0], item[1]))  # sort descending by BM25 score; break ties alphabetically by doc_id for determinism
        candidates[qid] = [doc_id for _score, doc_id in scored[:top_k]]  # keep only the top-K candidates to bound reranker cost
    return candidates


def _load_scoreddocs(dataset: Any, top_k: int) -> dict[str, list[str]]:
    """Load first-stage candidates from a dataset's ``scoreddocs`` (top-K per query).

    Note: msmarco-passage top1000.dev has no BM25 scores (all 0.0). Iterator order
    already reflects BM25 rank, so we use insertion position as the tie-breaker to
    preserve that ordering rather than falling back to alphabetical doc_id sort.
    """
    if not dataset.has_scoreddocs():
        raise ValueError(
            "Dataset has no scoreddocs (BM25 first stage). Pass --run-file with a TREC run."
        )
    by_query: dict[str, list[tuple[float, int, str]]] = {}
    for pos, sd in enumerate(dataset.scoreddocs_iter()):
        by_query.setdefault(sd.query_id, []).append((float(sd.score), pos, sd.doc_id))
    candidates: dict[str, list[str]] = {}
    for qid, scored in by_query.items():
        scored.sort(key=lambda item: (-item[0], item[1]))  # -score first; pos tie-break preserves BM25 order when all scores are equal
        candidates[qid] = [doc_id for _score, _pos, doc_id in scored[:top_k]]
    return candidates


def load_real_queries_candidates(
    dataset_id: str,
    top_k: int = 1000,
    limit: int | None = None,
    skip: int = 0,
    run_file: str | Path | None = None,
) -> tuple[QueriesCandidates, Qrels, list[str]]:
    """Load queries, candidate sets, and qrels for a real ir_datasets dataset.

    Args:
        dataset_id: ir_datasets id, e.g. ``"msmarco-passage/dev/small"``.
        top_k: Candidates kept per query (e.g. top-100 BM25).
        limit: Optional cap on the number of queries (for quick runs).
        run_file: Optional TREC run file providing the first-stage candidates; if omitted,
            the dataset's built-in ``scoreddocs`` are used.

    Returns:
        Tuple ``(queries_candidates, qrels, query_pool)``.
    """
    import ir_datasets

    dataset = ir_datasets.load(dataset_id)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}  # build a plain dict for O(1) lookup: {query_id: query_text}
    qrels: Qrels = {}
    for qrel in dataset.qrels_iter():
        qrels.setdefault(qrel.query_id, {})[qrel.doc_id] = int(qrel.relevance)  # setdefault handles multiple relevant docs per query gracefully

    if run_file is not None:  # an explicit TREC run file takes priority over the dataset's built-in scoreddocs
        candidates = _load_run_file(run_file, top_k)
    else:
        candidates = _load_scoreddocs(dataset, top_k)  # fall back to the dataset's bundled BM25 scoreddocs when no run file is given

    docstore = dataset.docs_store()  # O(1) lookup index (pklz4 B-tree) for retrieving passage text by doc_id without scanning the corpus
    selected = [qid for qid in qrels if qid in candidates and qid in queries]  # intersection: only keep queries that have qrels, at least one candidate, AND a query string
    if skip:
        selected = selected[skip:]
    if limit is not None:
        selected = selected[:limit]  # cap the query set before docstore lookups to avoid paying per-doc I/O cost for queries we will discard

    queries_candidates: QueriesCandidates = {}
    sub_qrels: Qrels = {}
    for qid in selected:
        docs: list[tuple[str, str]] = []
        for doc_id in candidates[qid][:top_k]:
            try:
                docs.append((doc_id, docstore.get(doc_id).text))
            except KeyError:  # doc not present in this corpus slice (e.g. filtered passages); skip rather than crash
                continue
        if docs:
            queries_candidates[qid] = (queries[qid], docs)
            sub_qrels[qid] = qrels[qid]
    query_pool = [queries[qid] for qid in selected if qid in queries_candidates]
    return queries_candidates, sub_qrels, query_pool


def run_full_experiment(
    extractor: MambaProjectionExtractor,
    queries_candidates: QueriesCandidates,
    qrels: Qrels,
    query_pool: list[str],
    config: dict[str, Any],
    dataset_label: str,
    *,
    reset_checkpoint: bool = False,
) -> dict[str, dict[str, float]]:
    """Run scoring, headline eval, the full ablation suite, and persist results.

    Args:
        extractor: Configured projection extractor.
        queries_candidates: ``{query_id: (query, [(doc_id, doc_text), ...])}``.
        qrels: ``{query_id: {doc_id: relevance_label}}``.
        query_pool: Query strings used by the resample_query ablation.
        config: Loaded config dict.
        dataset_label: Human-readable dataset name for printed output.

    Returns:
        The full ablation table (including ``null_query`` and ``resample_query``).
    """
    rrf = ReciprocalRankFusion(k=config.get("rrf", {}).get("k", 60))
    eval_cfg = config.get("evaluation", {})
    evaluator = Evaluator(
        mrr_cutoffs=tuple(eval_cfg.get("mrr_cutoffs", (10, 100))),
        ndcg_cutoffs=tuple(eval_cfg.get("ndcg_cutoffs", (10, 100))),
    )
    abl_cfg = config.get("ablation", {})
    results_dir = ensure_results_dir(config)

    checkpoint_dir = results_dir / "checkpoints"
    if reset_checkpoint and checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
        print("Checkpoint cleared — starting from scratch.")
    per_query_rankings, vram_rows = run_scoring_pipeline(
        extractor,
        queries_candidates,
        checkpoint_dir=checkpoint_dir,
        qrels=qrels,
        evaluator=evaluator,
        rrf=rrf,
    )

    headline_run = build_full_run(per_query_rankings, rrf)
    headline = evaluator.evaluate(qrels, headline_run)
    print_metrics_table(f"{dataset_label} — full (headline)", headline)

    runner = AblationRunner(rrf, evaluator)
    table = runner.run_fusion_ablations(per_query_rankings, qrels)
    if not abl_cfg.get("skip_baselines", False):
        table["null_query"] = runner.run_null_query(
            DocumentScorer(extractor),
            queries_candidates,
            qrels,
            null_text=abl_cfg.get("null_query_text", "N/A"),
        )
        table["resample_query"] = runner.run_resample_query(
            DocumentScorer(extractor),
            queries_candidates,
            query_pool,
            qrels,
            n_resamples=abl_cfg.get("resample_count", 10),
            seed=config.get("seed", 42),
        )
    print_ablation_table(table)

    ablation_path = results_dir / "ablation_table.csv"
    vram_path = results_dir / "vram_log.csv"
    write_ablation_csv(table, ablation_path)
    write_vram_csv(vram_rows, vram_path)
    print(f"\nWrote {ablation_path}")
    print(f"Wrote {vram_path}")
    return table

"""Controlled ablations over the selectivity-matrix reranker.

Re-runs RRF fusion under restricted ranker subsets (delta_only ... full) and runs the two
neutral-baseline experiments (``null_query``, ``resample_query``). The gap between
``full`` and ``null_query`` is the primary evidence that Δ_t / B_t / C_t carry genuine
semantic relevance signal rather than position/length artifacts — analogous to ICR's
content-free calibration (Chen et al. 2025).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from tqdm import tqdm

from mamba_reranker.scorer import CandidateScore, PerMatrixRanker

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mamba_reranker.evaluator import Evaluator
    from mamba_reranker.rrf import ReciprocalRankFusion
    from mamba_reranker.scorer import DocumentScorer

#: Ablation name -> the per-matrix rankers fused for that condition.
ABLATION_RANKERS: dict[str, list[str]] = {
    "delta_only": ["rank_delta"],
    "B_only": ["rank_B"],
    "C_only": ["rank_C"],
    "delta_B": ["rank_delta", "rank_B"],
    "delta_C": ["rank_delta", "rank_C"],
    "B_C": ["rank_B", "rank_C"],
    "full": ["rank_delta", "rank_B", "rank_C"],
}


class AblationRunner:
    """Run fusion-subset and neutral-baseline ablations and evaluate each condition."""

    def __init__(self, rrf: ReciprocalRankFusion, evaluator: Evaluator) -> None:
        """Initialize the runner.

        Args:
            rrf: Configured :class:`ReciprocalRankFusion`.
            evaluator: Configured :class:`Evaluator`.
        """
        self.rrf = rrf
        self.evaluator = evaluator
        self.ranker = PerMatrixRanker()

    def _build_run(
        self,
        per_query_rankings: dict[str, dict[str, dict[str, int]]],
        subset: list[str],
    ) -> dict[str, dict[str, float]]:
        """Fuse the chosen ranker ``subset`` per query into a TREC-style run.

        Args:
            per_query_rankings: ``{query_id: {ranker_name: {doc_id: rank}}}``.
            subset: Ranker names to fuse (a subset of rank_delta / rank_B / rank_C).

        Returns:
            ``{query_id: {doc_id: rrf_score}}``.
        """
        run: dict[str, dict[str, float]] = {}
        for qid, rankings in per_query_rankings.items():
            chosen = {name: rankings[name] for name in subset if name in rankings}
            fused = self.rrf.rank(chosen)
            run[qid] = {doc_id: score for doc_id, score in fused}
        return run

    def run_fusion_ablations(
        self,
        per_query_rankings: dict[str, dict[str, dict[str, int]]],
        qrels: dict[str, dict[str, int]],
    ) -> dict[str, dict[str, float]]:
        """Evaluate every fusion-subset ablation (delta_only ... full).

        These reuse the already-computed per-matrix rankings, so no model calls are made.

        Args:
            per_query_rankings: ``{query_id: {ranker_name: {doc_id: rank}}}``.
            qrels: ``{query_id: {doc_id: relevance_label}}``.

        Returns:
            ``{ablation_name: metrics_dict}``.
        """
        table: dict[str, dict[str, float]] = {}
        for name, subset in ABLATION_RANKERS.items():
            run = self._build_run(per_query_rankings, subset)
            table[name] = self.evaluator.evaluate(qrels, run)
        return table

    def run_null_query(
        self,
        scorer: DocumentScorer,
        queries_candidates: dict[str, tuple[str, list[tuple[str, str]]]],
        qrels: dict[str, dict[str, int]],
        null_text: str = "N/A",
    ) -> dict[str, float]:
        """Run the full pipeline with the query replaced by a content-free placeholder.

        If Δ_t / B_t / C_t encoded only position/length artifacts, scores here would match
        the real ``full`` condition. A large drop is evidence of genuine query-document
        relevance signal (Chen et al. 2025).

        Args:
            scorer: Document scorer wrapping the extractor.
            queries_candidates: ``{query_id: (query_text, [(doc_id, doc_text), ...])}``.
            qrels: ``{query_id: {doc_id: relevance_label}}``.
            null_text: Placeholder query text.

        Returns:
            Metrics dict for the full RRF fusion under the null query.
        """
        per_query_rankings: dict[str, dict[str, dict[str, int]]] = {}
        for qid, (_query, candidates) in tqdm(queries_candidates.items(), desc="null_query", unit="q"):
            candidate_scores = scorer.score_candidates(null_text, candidates)
            per_query_rankings[qid] = self.ranker.rank_all(candidate_scores)
        run = self._build_run(per_query_rankings, ABLATION_RANKERS["full"])
        return self.evaluator.evaluate(qrels, run)

    def run_resample_query(
        self,
        scorer: DocumentScorer,
        queries_candidates: dict[str, tuple[str, list[tuple[str, str]]]],
        query_pool: list[str],
        qrels: dict[str, dict[str, int]],
        n_resamples: int = 10,
        seed: int = 42,
    ) -> dict[str, float]:
        """Run the full pipeline with each query replaced by random sampled queries.

        For every candidate set, ``n_resamples`` queries are drawn from ``query_pool`` and
        the per-matrix scores are averaged across them, marginalizing out the true query.
        This is the second neutral baseline (Chen et al. 2025).

        Args:
            scorer: Document scorer wrapping the extractor.
            queries_candidates: ``{query_id: (query_text, [(doc_id, doc_text), ...])}``.
            query_pool: Pool of query strings to sample replacements from.
            qrels: ``{query_id: {doc_id: relevance_label}}``.
            n_resamples: Number of random queries to average over.
            seed: Sampling seed for reproducibility.

        Returns:
            Metrics dict for the full RRF fusion under resampled queries.
        """
        rng = random.Random(seed)
        per_query_rankings: dict[str, dict[str, dict[str, int]]] = {}
        for qid, (_query, candidates) in tqdm(queries_candidates.items(), desc="resample_query", unit="q"):
            sampled = rng.sample(query_pool, min(n_resamples, len(query_pool)))
            sums: dict[str, list[float]] = {doc_id: [0.0, 0.0, 0.0] for doc_id, _ in candidates}
            for sampled_query in sampled:
                for cs in scorer.score_candidates(sampled_query, candidates):
                    acc = sums[cs.doc_id]
                    acc[0] += cs.score_delta
                    acc[1] += cs.score_B
                    acc[2] += cs.score_C
            count = max(1, len(sampled))
            averaged = [
                CandidateScore(
                    doc_id=doc_id,
                    score_delta=acc[0] / count,
                    score_B=acc[1] / count,
                    score_C=acc[2] / count,
                )
                for doc_id, acc in sums.items()
            ]
            per_query_rankings[qid] = self.ranker.rank_all(averaged)
        run = self._build_run(per_query_rankings, ABLATION_RANKERS["full"])
        return self.evaluator.evaluate(qrels, run)

"""Retrieval evaluation via ``pytrec_eval``.

Computes MRR@K and NDCG@K. NDCG@K comes directly from ``pytrec_eval``'s ``ndcg_cut``
measure. MRR@K is computed by truncating each run to its top-K (by score) and evaluating
``recip_rank`` on the truncated run — the standard MS MARCO MRR@K definition.
"""

from __future__ import annotations

import pytrec_eval


class Evaluator:
    """Compute MRR@K and NDCG@K for a TREC-style run against qrels."""

    def __init__(
        self,
        mrr_cutoffs: tuple[int, ...] = (10, 100),
        ndcg_cutoffs: tuple[int, ...] = (10, 100),
        positive_threshold: int = 1,
    ) -> None:
        """Initialize the evaluator.

        Args:
            mrr_cutoffs: K values for MRR@K.
            ndcg_cutoffs: K values for NDCG@K.
            positive_threshold: Minimum qrel label counted as relevant for MRR (NDCG uses
                graded labels directly).
        """
        self.mrr_cutoffs = tuple(mrr_cutoffs)
        self.ndcg_cutoffs = tuple(ndcg_cutoffs)
        self.positive_threshold = positive_threshold

    @staticmethod
    def _truncate_run(run: dict[str, dict[str, float]], k: int) -> dict[str, dict[str, float]]:
        """Keep only the top-``k`` documents per query, ranked by descending score.

        Ties are broken by ascending ``doc_id`` for determinism.
        """
        truncated: dict[str, dict[str, float]] = {}
        for qid, docs in run.items():
            top = sorted(docs.items(), key=lambda item: (-item[1], item[0]))[:k]
            truncated[qid] = dict(top)
        return truncated

    def evaluate(
        self,
        qrels: dict[str, dict[str, int]],
        run: dict[str, dict[str, float]],
    ) -> dict[str, float]:
        """Evaluate a run and return aggregate metrics.

        Args:
            qrels: Mapping ``{query_id: {doc_id: relevance_label}}``.
            run: Mapping ``{query_id: {doc_id: score}}``.

        Returns:
            Mapping such as ``{"MRR@10": ..., "MRR@100": ..., "NDCG@10": ...,
            "NDCG@100": ...}``, averaged over queries present in the run.
        """
        results: dict[str, float] = {}
        if not run:
            for k in self.mrr_cutoffs:
                results[f"MRR@{k}"] = 0.0
            for k in self.ndcg_cutoffs:
                results[f"NDCG@{k}"] = 0.0
            return results

        ndcg_measures = {f"ndcg_cut.{k}" for k in self.ndcg_cutoffs}
        ndcg_evaluator = pytrec_eval.RelevanceEvaluator(qrels, ndcg_measures)
        ndcg_per_query = ndcg_evaluator.evaluate(run)
        for k in self.ndcg_cutoffs:
            key = f"ndcg_cut_{k}"
            values = [q[key] for q in ndcg_per_query.values()]
            results[f"NDCG@{k}"] = sum(values) / len(values) if values else 0.0

        # MRR@K: binarize qrels at the positive threshold, then recip_rank on top-K runs.
        binary_qrels = {
            qid: {did: int(rel >= self.positive_threshold) for did, rel in docs.items()}
            for qid, docs in qrels.items()
        }
        for k in self.mrr_cutoffs:
            truncated = self._truncate_run(run, k)
            mrr_evaluator = pytrec_eval.RelevanceEvaluator(binary_qrels, {"recip_rank"})
            per_query = mrr_evaluator.evaluate(truncated)
            values = [q["recip_rank"] for q in per_query.values()]
            results[f"MRR@{k}"] = sum(values) / len(values) if values else 0.0

        return results

"""Candidate scoring and per-matrix ranking.

:class:`DocumentScorer` runs the :class:`~mamba_reranker.extractor.MambaProjectionExtractor`
over a query's candidate set to collect Δ_t / B_t / C_t scalar scores per document.
:class:`PerMatrixRanker` converts those scores into one ranking per selectivity matrix,
which are then fused by :class:`~mamba_reranker.rrf.ReciprocalRankFusion`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from mamba_reranker.extractor import MambaProjectionExtractor


@dataclass
class CandidateScore:
    """Per-matrix scores for one candidate document.

    Attributes:
        doc_id: Document identifier.
        score_delta: Mean-pooled Δ_t scalar over document-span tokens.
        score_B: L2 norm of the mean-pooled B_t vector over document-span tokens.
        score_C: L2 norm of the mean-pooled C_t vector over document-span tokens.
    """

    doc_id: str
    score_delta: float
    score_B: float
    score_C: float


class DocumentScorer:
    """Score a query's candidate documents with the Mamba projection extractor."""

    def __init__(self, extractor: MambaProjectionExtractor) -> None:
        """Initialize the scorer.

        Args:
            extractor: A configured :class:`MambaProjectionExtractor`.
        """
        self.extractor = extractor

    def score_candidates(
        self, query: str, candidates: list[tuple[str, str]]
    ) -> list[CandidateScore]:
        """Score every candidate against ``query``.

        Args:
            query: Query text.
            candidates: List of ``(doc_id, document_text)`` pairs (e.g., top-100 BM25).

        Returns:
            List of :class:`CandidateScore`, one per candidate, in input order.
        """
        batch_size = getattr(self.extractor, "batch_size", 1)
        results: list[CandidateScore] = []
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start : start + batch_size]
            doc_ids = [doc_id for doc_id, _ in chunk]
            documents = [doc for _, doc in chunk]
            batch_scores = self.extractor.score_batch(query, documents)
            for doc_id, scores in zip(doc_ids, batch_scores):
                results.append(
                    CandidateScore(
                        doc_id=doc_id,
                        score_delta=scores["delta"],
                        score_B=scores["B"],
                        score_C=scores["C"],
                    )
                )
        return results


class PerMatrixRanker:
    """Turn per-matrix candidate scores into 1-based rankings per selectivity matrix."""

    @staticmethod
    def rank_by(scores: dict[str, float], descending: bool = True) -> dict[str, int]:
        """Rank documents by score, returning ``{doc_id: rank}`` with 1-based ranks.

        Ties are broken by ascending ``doc_id`` so rankings are reproducible.

        Args:
            scores: Mapping ``{doc_id: score}``.
            descending: If ``True`` (default), higher scores rank first.

        Returns:
            Mapping ``{doc_id: rank}`` where the best document has rank 1.
        """
        sign = -1.0 if descending else 1.0  # negating the score converts a "largest first" requirement into the natural ascending sort that Python's sorted() uses, without needing reverse=True which would also reverse the secondary tie-break
        ordered = sorted(scores.items(), key=lambda item: (sign * item[1], item[0]))  # primary sort key: (sign * score) puts highest score first when descending=True; secondary key: doc_id string breaks score ties alphabetically, making rank assignments deterministic across runs
        return {doc_id: rank for rank, (doc_id, _) in enumerate(ordered, start=1)}

    def rank_all(self, candidate_scores: list[CandidateScore]) -> dict[str, dict[str, int]]:
        """Produce one ranking per matrix from a list of candidate scores.

        Args:
            candidate_scores: Output of :meth:`DocumentScorer.score_candidates`.

        Returns:
            Mapping ``{"rank_delta": {...}, "rank_B": {...}, "rank_C": {...}}`` where each
            value is a ``{doc_id: rank}`` mapping.
        """
        delta = {c.doc_id: c.score_delta for c in candidate_scores}  # extract the Δ_t scalar scores from the CandidateScore dataclass list into a plain {doc_id: score} dict suitable for rank_by()
        b = {c.doc_id: c.score_B for c in candidate_scores}  # same extraction for B_t norms — one dict per matrix so each gets an independent ranking
        c = {c.doc_id: c.score_C for c in candidate_scores}  # same extraction for C_t norms
        return {
            "rank_delta": self.rank_by(delta),
            "rank_B": self.rank_by(b),
            "rank_C": self.rank_by(c),
        }

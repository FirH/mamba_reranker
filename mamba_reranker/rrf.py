"""Reciprocal Rank Fusion (Cormack, Clarke & Buettcher 2009).

Fuses several per-matrix rankings (rank_delta, rank_B, rank_C) into a single ranking by
summing reciprocal ranks. RRF is robust because it depends only on rank positions, not
on the disparate raw score scales of Δ_t, B_t, and C_t.
"""

from __future__ import annotations

from collections import defaultdict


class ReciprocalRankFusion:
    """Fuse multiple rankings using the standard RRF formula.

    ``RRF_score(d) = Σ_r 1 / (k + r(d))`` over rankers ``r``, where ``r(d)`` is the
    1-based rank of document ``d`` under ranker ``r`` (Cormack et al. 2009). The default
    ``k = 60`` is the value recommended in that paper.
    """

    def __init__(self, k: int = 60) -> None:
        """Initialize the fuser.

        Args:
            k: RRF damping constant. Larger ``k`` flattens the contribution of top ranks.
        """
        if k <= 0:
            raise ValueError("RRF k must be positive.")
        self.k = k

    def fuse(self, rankings: dict[str, dict[str, int]]) -> dict[str, float]:
        """Compute RRF scores for every document across the given rankers.

        A document missing from a ranker contributes nothing from that ranker (it is
        treated as unranked by it).

        Args:
            rankings: Mapping ``{ranker_name: {doc_id: rank}}`` with 1-based ranks.

        Returns:
            Mapping ``{doc_id: rrf_score}``.
        """
        scores: dict[str, float] = defaultdict(float)
        for doc_ranks in rankings.values():  # iterate over each ranker's {doc_id: rank} dict independently; a document absent from a ranker contributes nothing to the sum for that ranker (it simply never appears as a key), which is equivalent to treating it as infinitely ranked
            for doc_id, rank in doc_ranks.items():
                scores[doc_id] += 1.0 / (self.k + rank)  # RRF formula from Cormack et al. (2009): contribution of rank r under one ranker is 1/(k+r); summing across rankers gives RRF_score(d) = Σ_r 1/(k+r(d))
        return dict(scores)

    def rank(self, rankings: dict[str, dict[str, int]]) -> list[tuple[str, float]]:
        """Fuse and return documents sorted by descending RRF score.

        Ties are broken by ascending ``doc_id`` for deterministic, reproducible output.

        Args:
            rankings: Mapping ``{ranker_name: {doc_id: rank}}`` with 1-based ranks.

        Returns:
            List of ``(doc_id, rrf_score)`` sorted best-first.
        """
        scores = self.fuse(rankings)
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))

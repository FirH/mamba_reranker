"""Input construction from MS MARCO / TREC DL19 qrel labels.

Builds the three evaluation pair types described in the project spec:

* **Positive pair** (``qrel_label >= 1``): a (query, relevant document) pair.
* **Negative pair** (``qrel_label == 0``): a (query, irrelevant / BM25 hard-negative) pair.
* **Graded relevance pair** (TREC DL19 labels 0/1/2/3): one pair per grade level, forming
  a within-query relevance gradient.

The model input string follows the RankMamba convention
``f"{query} <|endoftext|> {document}"`` (GPT-NeoX tokenizer).
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class Pair:
    """A single (query, document) example with its qrel label and pair type.

    Attributes:
        query_id: Query identifier.
        query: Query text.
        doc_id: Document identifier.
        document: Document/passage text.
        label: Original qrel relevance label.
        pair_type: One of ``"positive"``, ``"negative"``, ``"graded"``.
    """

    query_id: str
    query: str
    doc_id: str
    document: str
    label: int
    pair_type: str


class PairBuilder:
    """Construct positive / negative / graded pairs and format model inputs."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    GRADED = "graded"

    def __init__(self, separator: str = "<|endoftext|>", seed: int = 42) -> None:
        """Initialize the builder.

        Args:
            separator: Separator string between query and document.
            seed: Seed for deterministic sampling in :meth:`build_graded`.
        """
        self.separator = separator
        self._rng = random.Random(seed)  # instance-private RNG: using random.Random(seed) instead of seeding the global random module means this builder's sampling sequence is fully isolated and won't disturb or be disturbed by other code that also calls random.*

    def format_input(self, query: str, document: str) -> str:
        """Return the model input string ``f"{query} <sep> {document}"``.

        Args:
            query: Query text.
            document: Document/passage text.

        Returns:
            The formatted input string.
        """
        return f"{query} {self.separator} {document}"

    @staticmethod
    def classify_label(label: int) -> str:
        """Map a qrel label to a binary pair type.

        Args:
            label: qrel relevance label.

        Returns:
            ``"positive"`` if ``label >= 1`` else ``"negative"``.
        """
        return PairBuilder.POSITIVE if label >= 1 else PairBuilder.NEGATIVE

    def build_pair(self, query_id: str, query: str, doc_id: str, document: str, label: int) -> Pair:
        """Build a single positive/negative pair from a qrel label.

        Args:
            query_id: Query identifier.
            query: Query text.
            doc_id: Document identifier.
            document: Document/passage text.
            label: qrel relevance label (``>= 1`` -> positive, ``0`` -> negative).

        Returns:
            A :class:`Pair` with ``pair_type`` set by :meth:`classify_label`.
        """
        return Pair(
            query_id=query_id,
            query=query,
            doc_id=doc_id,
            document=document,
            label=label,
            pair_type=self.classify_label(label),
        )

    def build_graded(
        self,
        query_id: str,
        query: str,
        graded_docs: list[tuple[int, str, str]],
    ) -> list[Pair]:
        """Build one graded pair per distinct relevance grade for a query.

        Used for TREC DL19's 4-level judgments (0/1/2/3): exactly one document is sampled
        per grade present, yielding a within-query relevance gradient.

        Args:
            query_id: Query identifier.
            query: Query text.
            graded_docs: List of ``(grade, doc_id, document)`` tuples for this query.

        Returns:
            One :class:`Pair` per distinct grade, ordered by ascending grade. Each has
            ``pair_type == "graded"`` and ``label`` equal to its grade.
        """
        by_grade: dict[int, list[tuple[str, str]]] = {}
        for grade, doc_id, document in graded_docs:
            by_grade.setdefault(grade, []).append((doc_id, document))  # setdefault initialises the list on first encounter and appends on subsequent ones, grouping all docs for each distinct grade level under a single key

        pairs: list[Pair] = []
        for grade in sorted(by_grade):  # sorted() gives ascending grade order (0→1→2→3 for TREC DL19) for deterministic iteration — dict ordering alone is insertion-order and could vary
            doc_id, document = self._rng.choice(by_grade[grade])  # sample exactly one document per grade using the instance-isolated RNG so repeated calls are reproducible and the global random state is unaffected
            pairs.append(
                Pair(
                    query_id=query_id,
                    query=query,
                    doc_id=doc_id,
                    document=document,
                    label=grade,
                    pair_type=self.GRADED,
                )
            )
        return pairs

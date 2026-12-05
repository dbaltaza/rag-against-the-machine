"""Loads the persisted index and answers queries with ranked sources."""

from __future__ import annotations

from pathlib import Path
from typing import List

from src.index.bm25 import BM25Index
from src.index.store import IndexStore
from src.models import Chunk, ScoredSource


class Retriever:
    """Ranks index chunks against a query with BM25.

    Args:
        processed_directory: Directory holding the index.
        k1: BM25 saturation parameter.
        b: BM25 length normalisation parameter.
    """

    def __init__(
        self,
        processed_directory: str | Path,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.store = IndexStore(processed_directory)
        self.chunks: List[Chunk] = self.store.load_chunks()
        self.bm25 = BM25Index(
            self.store.load_term_frequencies(),
            self.store.load_vocabulary(),
            k1=k1,
            b=b,
        )
        self.manifest = self.store.load_manifest()
        self.file_paths: List[str] = sorted(
            {chunk.file_path for chunk in self.chunks}
        )

    def search(self, query: str, k: int) -> List[ScoredSource]:
        """Return the top-``k`` sources for a query.

        Args:
            query: The question.
            k: Number of sources wanted.

        Returns:
            Ranked sources with scores, best first.
        """
        return [
            self._scored(row, score)
            for row, score in self.bm25.search(query, k)
        ]

    def _scored(self, row: int, score: float) -> ScoredSource:
        """Build a ScoredSource from a chunk row and its score."""
        chunk = self.chunks[row]
        return ScoredSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index,
            score=score,
            text=chunk.text,
        )

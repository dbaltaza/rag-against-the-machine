"""The Index: every chunk of the corpus and the BM25 weights that rank them.

An Index lives in memory; ``save`` and ``load`` move it to and from four
files under ``data/processed/``.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Callable, Dict, List, TypeVar
from zipfile import BadZipFile

import scipy.sparse as sp

from src.index.bm25 import BM25Index
from src.io_utils import InputError, project_relative_path
from src.models import Chunk, IndexManifest, ScoredSource

CHUNKS_FILE = "chunks.jsonl"
TF_FILE = "term_frequencies.npz"
VOCAB_FILE = "vocabulary.json"
MANIFEST_FILE = "manifest.json"
FILES = (CHUNKS_FILE, TF_FILE, VOCAB_FILE, MANIFEST_FILE)

T = TypeVar("T")


class Index:
    """Every chunk of the corpus, ranked against a query with BM25.

    Args:
        chunks: The chunks, one per row of ``term_frequencies``.
        term_frequencies: CSR matrix (chunks x terms) of raw term counts.
        vocabulary: Term to column mapping.
        manifest: How the index was built.
    """

    def __init__(
        self,
        chunks: List[Chunk],
        term_frequencies: sp.csr_matrix,
        vocabulary: Dict[str, int],
        manifest: IndexManifest,
    ) -> None:
        self.chunks = chunks
        self.manifest = manifest
        self.bm25 = BM25Index(term_frequencies, vocabulary)
        self.file_paths: List[str] = sorted(
            {chunk.file_path for chunk in chunks}
        )

    def search(self, query: str, k: int) -> List[ScoredSource]:
        """Return the ``k`` best chunks for a query, best first."""
        hits: List[ScoredSource] = []
        for row, score in self.bm25.search(query, k):
            chunk = self.chunks[row]
            hits.append(
                ScoredSource(
                    file_path=chunk.file_path,
                    first_character_index=chunk.first_character_index,
                    last_character_index=chunk.last_character_index,
                    score=score,
                    text=chunk.text,
                )
            )
        return hits

    def save(self, directory: str | Path) -> None:
        """Write the index as four files under ``directory``."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        with (target / CHUNKS_FILE).open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(chunk.model_dump_json() + "\n")
        sp.save_npz(target / TF_FILE, self.bm25.term_frequencies)
        with (target / VOCAB_FILE).open("w", encoding="utf-8") as f:
            json.dump(self.bm25.vocabulary, f)
        with (target / MANIFEST_FILE).open("w", encoding="utf-8") as f:
            f.write(self.manifest.model_dump_json(indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "Index":
        """Read an index written by ``save``.

        Raises:
            InputError: When a file is missing ("No index found") or
                cannot be parsed, or the files do not match each other
                ("Corrupted index").
        """
        source = Path(directory)
        if not all((source / name).is_file() for name in FILES):
            raise InputError(
                f"No index found under {source}: run 'index' first"
            )
        chunks = _read(source / CHUNKS_FILE, _parse_chunks)
        matrix = _read(
            source / TF_FILE, lambda path: sp.load_npz(path).tocsr()
        )
        vocabulary = _read(source / VOCAB_FILE, _parse_vocabulary)
        manifest = _read(
            source / MANIFEST_FILE,
            lambda path: IndexManifest.model_validate_json(
                path.read_text(encoding="utf-8")
            ),
        )
        if matrix.shape != (len(chunks), len(vocabulary)):
            raise InputError(
                f"Corrupted index: the files under {source} do not match "
                "each other, run 'index' again"
            )
        return cls(chunks, matrix, vocabulary, manifest)


def _read(path: Path, parse: Callable[[Path], T]) -> T:
    """Parse one index file, reporting any failure as a corrupted index."""
    try:
        return parse(path)
    except (
        OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile,
        zlib.error,
    ) as error:
        raise InputError(
            f"Corrupted index: Cannot read {path}: {error}"
        ) from error


def _parse_chunks(path: Path) -> List[Chunk]:
    """Read chunks and normalize paths from older indexes."""
    with path.open("r", encoding="utf-8") as f:
        chunks = [
            Chunk.model_validate_json(line) for line in f if line.strip()
        ]
    for chunk in chunks:
        if Path(chunk.file_path).is_absolute():
            chunk.file_path = project_relative_path(chunk.file_path)
    return chunks


def _parse_vocabulary(path: Path) -> Dict[str, int]:
    """A JSON object mapping each term to its column."""
    with path.open("r", encoding="utf-8") as f:
        vocabulary = json.load(f)
    if not isinstance(vocabulary, dict):
        raise ValueError("not a mapping")
    return {str(term): int(column) for term, column in vocabulary.items()}

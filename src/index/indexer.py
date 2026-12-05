"""Walks the raw corpus, chunks every file and builds the index."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from src.chunking import chunk_file
from src.chunking.base import strategy_for
from src.index.bm25 import term_frequency_matrix
from src.index.store import IndexStore
from src.models import Chunk, IndexManifest

DEFAULT_EXCLUDED_DIRS: Tuple[str, ...] = (
    ".git",
    ".github",
    ".buildkite",
    "tests",
    "benchmarks",
    "__pycache__",
)


PATH_WEIGHT = 2


def index_text_for(chunk: Chunk) -> str:
    """Text actually indexed for a chunk: its path followed by its body.

    Prepending the path lets a question that names a module or a doc page
    (``triton_flash_attention``, ``lora``) match every chunk of that file.
    The path is repeated ``PATH_WEIGHT`` times to boost those terms.
    """
    relative = chunk.file_path.split("/", 2)[-1]
    header = "\n".join([relative] * PATH_WEIGHT)
    return f"{header}\n{chunk.text}"


def read_text(path: Path) -> Optional[str]:
    """Read a file as UTF-8, returning None when it cannot be decoded."""
    try:
        with path.open("r", encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None


class Indexer:
    """Builds the lexical index from a raw corpus directory.

    Args:
        raw_directory: Root of the corpus (``data/raw``).
        processed_directory: Where the index is written
            (``data/processed``).
        max_chunk_size: Maximum chunk size in characters.
        min_chunk_size: Size under which neighbouring chunks are merged.
        excluded_dirs: Directory names skipped during the walk.
    """

    def __init__(
        self,
        raw_directory: str | Path,
        processed_directory: str | Path,
        max_chunk_size: int = 2000,
        min_chunk_size: int = 800,
        excluded_dirs: Sequence[str] = DEFAULT_EXCLUDED_DIRS,
    ) -> None:
        self.raw_directory = Path(raw_directory)
        self.store = IndexStore(processed_directory)
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min(min_chunk_size, max_chunk_size)
        self.excluded_dirs: Set[str] = set(excluded_dirs)

    def corpus_files(self) -> List[Path]:
        """List the indexable files of the corpus, sorted."""
        files: List[Path] = []
        for path in self.raw_directory.rglob("*"):
            if not path.is_file() or strategy_for(path.name) is None:
                continue
            relative_parts = path.relative_to(self.raw_directory).parts
            if any(part in self.excluded_dirs for part in relative_parts):
                continue
            files.append(path)
        return sorted(files)

    def build(self) -> IndexManifest:
        """Chunk and tokenize the whole corpus, then write the index.

        Returns:
            The manifest of the index that was written.
        """
        started = time.perf_counter()
        chunks: List[Chunk] = []
        file_count = 0
        for path in tqdm(self.corpus_files(), desc="Chunking", unit="file"):
            text = read_text(path)
            if text is None:
                continue
            file_count += 1
            chunks.extend(
                chunk_file(
                    path.as_posix(), text, self.max_chunk_size,
                    self.min_chunk_size,
                )
            )
        matrix, vocabulary = term_frequency_matrix(
            tqdm(
                (index_text_for(chunk) for chunk in chunks),
                total=len(chunks),
                desc="Tokenizing",
                unit="chunk",
            )
        )
        manifest = IndexManifest(
            max_chunk_size=self.max_chunk_size,
            raw_directory=self.raw_directory.as_posix(),
            chunk_count=len(chunks),
            file_count=file_count,
        )
        self.store.save(chunks, matrix, vocabulary, manifest)
        elapsed = time.perf_counter() - started
        print(
            f"Indexed {file_count} files into {len(chunks)} chunks "
            f"in {elapsed:.1f}s"
        )
        return manifest

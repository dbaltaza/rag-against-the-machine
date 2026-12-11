"""Walks the raw corpus, chunks every file and builds an Index."""

from __future__ import annotations

import time
from pathlib import Path
from typing import FrozenSet, List, Optional

from tqdm import tqdm

from src.chunking import chunk_file
from src.chunking.base import strategy_for
from src.index.bm25 import term_frequency_matrix
from src.index.index import Index
from src.io_utils import project_relative_path
from src.models import Chunk, IndexManifest

EXCLUDED_DIRS: FrozenSet[str] = frozenset({
    ".git",
    ".github",
    ".buildkite",
    "tests",
    "benchmarks",
    "__pycache__",
})
MIN_CHUNK_SIZE = 800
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


def corpus_files(raw_directory: Path) -> List[Path]:
    """List the indexable files of the corpus, sorted."""
    files: List[Path] = []
    root = raw_directory.resolve()
    for path in raw_directory.rglob("*"):
        if not path.is_file() or strategy_for(path.name) is None:
            continue
        relative_parts = path.relative_to(raw_directory).parts
        if any(part in EXCLUDED_DIRS for part in relative_parts):
            continue
        if path.is_symlink() and not path.resolve().is_relative_to(root):
            continue
        files.append(path)
    return sorted(files)


def build_index(raw_directory: str | Path, max_chunk_size: int) -> Index:
    """Chunk and tokenize the whole corpus into an Index.

    Args:
        raw_directory: Root of the corpus (``data/raw``).
        max_chunk_size: Maximum chunk size in characters.

    Returns:
        The Index, in memory: ``Index.save`` writes it.
    """
    started = time.perf_counter()
    root = Path(raw_directory)
    min_chunk_size = min(MIN_CHUNK_SIZE, max_chunk_size)
    chunks: List[Chunk] = []
    file_count = 0
    for path in tqdm(corpus_files(root), desc="Chunking", unit="file"):
        text = read_text(path)
        if text is None:
            continue
        file_count += 1
        chunks.extend(
            chunk_file(
                project_relative_path(path), text, max_chunk_size,
                min_chunk_size,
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
        max_chunk_size=max_chunk_size,
        raw_directory=root.as_posix(),
        chunk_count=len(chunks),
        file_count=file_count,
    )
    elapsed = time.perf_counter() - started
    print(
        f"Indexed {file_count} files into {len(chunks)} chunks "
        f"in {elapsed:.1f}s"
    )
    return Index(chunks, matrix, vocabulary, manifest)

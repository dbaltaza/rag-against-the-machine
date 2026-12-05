"""Tests for the Index: build in memory, save, load."""

from pathlib import Path

import pytest

from src.index import Index, build_index
from src.index.index import CHUNKS_FILE
from src.io_utils import InputError


def test_built_index_ranks_without_disk(corpus: Path, tmp_path: Path) -> None:
    index = build_index(corpus, max_chunk_size=400)
    hits = index.search("install sprockets", 2)
    assert hits[0].file_path.endswith("sprockets.md")
    assert "pip install sprocket" in hits[0].text
    assert index.manifest.file_count == 2
    assert not (tmp_path / "data" / "processed").exists()


def test_save_then_load_searches_the_same(
    corpus: Path, tmp_path: Path
) -> None:
    built = build_index(corpus, max_chunk_size=400)
    built.save(tmp_path / "processed")
    loaded = Index.load(tmp_path / "processed")
    assert loaded.manifest == built.manifest
    assert loaded.file_paths == built.file_paths
    for query in ("install sprockets", "register a widget", "gizmo"):
        assert loaded.search(query, 3) == built.search(query, 3)


def test_missing_index(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="No index found"):
        Index.load(tmp_path / "nowhere")


def test_corrupted_index(corpus: Path, tmp_path: Path) -> None:
    build_index(corpus, max_chunk_size=400).save(tmp_path / "processed")
    (tmp_path / "processed" / CHUNKS_FILE).write_text("{not json\n")
    with pytest.raises(InputError, match="Corrupted index"):
        Index.load(tmp_path / "processed")

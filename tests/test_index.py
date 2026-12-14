"""Tests for the Index: build in memory, save, load."""

from pathlib import Path

import pytest

from src.index import Index, build_index
from src.index.index import CHUNKS_FILE, TF_FILE, VOCAB_FILE
from src.io_utils import PROJECT_ROOT, InputError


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


def test_source_paths_are_relative_to_the_project(
    corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absolute and relative corpus arguments produce the same paths."""
    monkeypatch.chdir(tmp_path)
    absolute = build_index(corpus, max_chunk_size=400)
    relative = build_index(corpus.relative_to(tmp_path), max_chunk_size=400)
    assert absolute.file_paths == relative.file_paths
    for path in absolute.file_paths:
        assert not Path(path).is_absolute()
        assert (PROJECT_ROOT / path).resolve().is_relative_to(corpus.resolve())

    for chunk in absolute.chunks:
        chunk.file_path = str((PROJECT_ROOT / chunk.file_path).resolve())
    absolute.save(tmp_path / "legacy-index")
    loaded = Index.load(tmp_path / "legacy-index")
    assert loaded.file_paths == relative.file_paths


def test_missing_index(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="No index found"):
        Index.load(tmp_path / "nowhere")


def test_corrupted_index(corpus: Path, tmp_path: Path) -> None:
    build_index(corpus, max_chunk_size=400).save(tmp_path / "processed")
    (tmp_path / "processed" / CHUNKS_FILE).write_text("{not json\n")
    with pytest.raises(InputError, match="Corrupted index"):
        Index.load(tmp_path / "processed")


@pytest.mark.parametrize("content", [b"", b"junk", b"PK\x03\x04truncated"])
def test_corrupted_matrix(
    corpus: Path, tmp_path: Path, content: bytes
) -> None:
    build_index(corpus, max_chunk_size=400).save(tmp_path / "processed")
    (tmp_path / "processed" / TF_FILE).write_bytes(content)
    with pytest.raises(InputError, match="Corrupted index"):
        Index.load(tmp_path / "processed")


@pytest.mark.parametrize(
    "name, content", [(CHUNKS_FILE, ""), (VOCAB_FILE, "{}")]
)
def test_index_files_that_do_not_match(
    corpus: Path, tmp_path: Path, name: str, content: str
) -> None:
    build_index(corpus, max_chunk_size=400).save(tmp_path / "processed")
    (tmp_path / "processed" / name).write_text(content)
    with pytest.raises(InputError, match="Corrupted index"):
        Index.load(tmp_path / "processed")

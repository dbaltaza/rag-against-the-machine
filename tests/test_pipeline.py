"""End-to-end tests of the pipeline on a tiny corpus (no LLM)."""

import json
from pathlib import Path

import pytest

from src.cli import RagCli
from src.io_utils import InputError
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    UnansweredQuestion,
)
from src.pipeline import RagPipeline


def test_index_and_search(pipeline: RagPipeline) -> None:
    hits = pipeline.search("how to install sprockets", 3)
    assert hits and hits[0].file_path.endswith("docs/sprockets.md")
    assert "Installing sprockets" in hits[0].text
    code_hits = pipeline.search("register a widget", 3)
    assert code_hits[0].file_path.endswith("pkg/widgets.py")


def test_degenerate_queries(pipeline: RagPipeline) -> None:
    assert pipeline.search("", 3) == []
    assert pipeline.search("   ", 3) == []
    assert pipeline.search("sprocket", 0) == []
    assert pipeline.search("qqq zzz", 3) == []


def test_search_dataset_and_evaluate(
    pipeline: RagPipeline, tmp_path: Path
) -> None:
    dataset = RagDataset(
        rag_questions=[
            UnansweredQuestion(question_id="1", question="install sprockets"),
            UnansweredQuestion(question_id="2", question="count gizmos"),
        ]
    )
    dataset_path = tmp_path / "dataset_test.json"
    dataset_path.write_text(dataset.model_dump_json())
    out = pipeline.search_dataset(dataset_path, 2, tmp_path / "out")
    assert out == tmp_path / "out" / "dataset_test.json"
    results = StudentSearchResults.model_validate_json(out.read_text())
    assert results.k == 2 and len(results.search_results) == 2
    assert all(
        len(entry.retrieved_sources) <= 2 for entry in results.search_results
    )


def test_missing_and_malformed_inputs(
    pipeline: RagPipeline, tmp_path: Path
) -> None:
    with pytest.raises(InputError, match="File not found"):
        pipeline.search_dataset(tmp_path / "nope.json", 3, tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(InputError, match="RagDataset"):
        pipeline.search_dataset(bad, 3, tmp_path)
    empty = tmp_path / "empty.json"
    empty.write_text("")
    with pytest.raises(InputError, match="empty"):
        pipeline.search_dataset(empty, 3, tmp_path)


def test_missing_index(tmp_path: Path) -> None:
    pipe = RagPipeline(
        raw_directory=tmp_path, processed_directory=tmp_path / "none"
    )
    with pytest.raises(InputError, match="No index found"):
        pipe.search("anything", 3)


def test_single_query_writes_json(
    pipeline: RagPipeline, tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    """Single-query commands write the same wrappers as batch commands."""
    cli = RagCli(
        str(pipeline.raw_directory), str(pipeline.processed_directory)
    )
    directory = tmp_path / "test-output"
    output = directory / "query.json"
    cli.search("install sprockets", k=1, save_directory=str(directory))
    search = StudentSearchResults.model_validate_json(output.read_text())
    assert search.k == 1 and len(search.search_results) == 1
    assert len(search.search_results[0].retrieved_sources) == 1
    capsys.readouterr()

    cli.answer(
        "install sprockets", k=0, as_json=True, save_directory=str(directory)
    )
    answer = StudentSearchResultsAndAnswer.model_validate_json(
        output.read_text()
    )
    assert answer.k == 0 and len(answer.search_results) == 1
    assert answer.search_results[0].retrieved_sources == []
    assert json.loads(capsys.readouterr().out) == answer.model_dump()


@pytest.mark.parametrize(
    ("name", "end", "error"),
    [
        ("source", 2001, "2001 characters wide"),
        ("source", 0, "invalid span"),
        ("source", 2000, "exceeds the file length"),
        ("missing", 5, "Cannot read source"),
        ("outside", 5, "outside the corpus"),
        ("symlink", 5, "outside the corpus"),
    ],
)
def test_answer_dataset_rejects_invalid_sources(
    pipeline: RagPipeline, tmp_path: Path, name: str, end: int, error: str,
) -> None:
    """Reject invalid sources even when the prompt source limit is zero."""
    outside = tmp_path / "outside.md"
    outside.write_text("Outside the corpus.")
    symlink = pipeline.raw_directory / "link.md"
    symlink.symlink_to(outside)
    files = {
        "source": pipeline.raw_directory / "repo" / "docs" / "sprockets.md",
        "missing": pipeline.raw_directory / "missing.md",
        "outside": outside,
        "symlink": symlink,
    }
    source = MinimalSource(
        file_path=str(files[name]),
        first_character_index=0,
        last_character_index=end,
    )
    entry = MinimalSearchResults(
        question_id="q1", question="install sprockets",
        retrieved_sources=[source],
    )
    results = StudentSearchResults(search_results=[entry], k=1)
    path = tmp_path / "invalid.json"
    path.write_text(results.model_dump_json())
    directory = tmp_path / "answers"
    with pytest.raises(InputError, match=error):
        pipeline.answer_dataset(path, directory, max_sources=0)
    assert not directory.exists()


@pytest.mark.parametrize("port", [-1, 0, 65536, 99999, "abc"])
def test_serve_rejects_invalid_ports(
    port: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("src.api.serve", lambda *args: None)
    with pytest.raises(InputError, match="--port"):
        RagCli().serve(port=port)  # type: ignore[arg-type]

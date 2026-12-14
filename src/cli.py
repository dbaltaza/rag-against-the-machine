"""Command-line interface, exposed through Python Fire.

Every command validates its arguments and raises ``InputError`` with a
distinct message on bad input; ``__main__`` turns those into a clean
error line and a non-zero exit code.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from src.io_utils import InputError, save_model
from src.models import (
    MAX_CONTEXT_LENGTH,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.pipeline import RagPipeline

MAX_PORT = 65535


def _as_int(value: Any, name: str, minimum: int = 0) -> int:
    """Coerce a CLI value to an int at least ``minimum``."""
    if isinstance(value, bool):
        raise InputError(f"--{name} must be an integer, got '{value}'")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise InputError(
            f"--{name} must be an integer, got '{value}'"
        ) from error
    if number < minimum:
        raise InputError(f"--{name} must be at least {minimum}, got {number}")
    return number


def _as_query(value: Any) -> str:
    """Coerce a CLI value to a non-blank query string."""
    if value is None:
        raise InputError("A query is required")
    query = str(value).strip()
    if not query:
        raise InputError("The query is empty")
    return query


def _as_path(value: Any, name: str) -> str:
    """Coerce a CLI value to a non-empty path string."""
    if value is None or not str(value).strip():
        raise InputError(f"--{name} is required")
    return str(value)


class RagCli:
    """RAG against the machine: question answering over the vLLM codebase.

    Run ``uv run python -m src <command> --help`` for the options of a
    command.

    Args:
        raw_directory: Corpus root (default ``data/raw``).
        processed_directory: Index directory (default ``data/processed``).
        model_name: Language model used for answer generation.
    """

    def __init__(
        self,
        raw_directory: str = "data/raw",
        processed_directory: str = "data/processed",
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        self._pipeline = RagPipeline(
            raw_directory=_as_path(raw_directory, "raw_directory"),
            processed_directory=_as_path(
                processed_directory, "processed_directory"
            ),
            model_name=str(model_name),
        )

    def index(self, max_chunk_size: int = 2000) -> None:
        """Ingest the raw corpus and build the index.

        Args:
            max_chunk_size: Maximum chunk size in characters (1..2000).
        """
        size = _as_int(max_chunk_size, "max_chunk_size", minimum=1)
        if size > MAX_CONTEXT_LENGTH:
            raise InputError(
                f"--max_chunk_size must be at most {MAX_CONTEXT_LENGTH}: the "
                "moulinette rejects longer sources"
            )
        manifest = self._pipeline.build_index(max_chunk_size=size).manifest
        print(
            f"Ingestion complete! Indices saved under "
            f"{self._pipeline.processed_directory}/ "
            f"({manifest.chunk_count} chunks from {manifest.file_count} files)"
        )

    def search(
        self,
        query: Optional[str] = None,
        k: int = 10,
        as_json: bool = False,
        save_directory: str = "data/output/search_results",
    ) -> None:
        """Return the top-k sources for a single query.

        Args:
            query: The question to search for.
            k: Number of sources to return.
            as_json: Print a StudentSearchResults JSON instead of a list.
            save_directory: Directory receiving query.json.
        """
        text = _as_query(query)
        count = _as_int(k, "k")
        directory = _as_path(save_directory, "save_directory")
        hits = self._pipeline.search(text, count)
        entry = MinimalSearchResults(
            question_id="query",
            question=text,
            retrieved_sources=[hit.to_minimal() for hit in hits],
        )
        output = StudentSearchResults(search_results=[entry], k=count)
        save_model(directory, "query.json", output)
        if as_json:
            print(output.model_dump_json(indent=2))
            return
        if not hits:
            print("No matching source found.")
            return
        for rank, hit in enumerate(hits, start=1):
            preview = " ".join(hit.text.split())[:100]
            print(
                f"{rank:2d}. [{hit.score:6.2f}] {hit.file_path} "
                f"[{hit.first_character_index}:{hit.last_character_index}]"
            )
            print(f"      {preview}")

    def search_dataset(
        self,
        dataset_path: Optional[str] = None,
        k: int = 10,
        save_directory: Optional[str] = None,
    ) -> None:
        """Run search over a whole dataset and write a results JSON file.

        Args:
            dataset_path: Path of a RagDataset JSON file.
            k: Number of sources per question.
            save_directory: Directory receiving the StudentSearchResults
                file (named after the dataset file).
        """
        path = self._pipeline.search_dataset(
            _as_path(dataset_path, "dataset_path"),
            _as_int(k, "k"),
            _as_path(save_directory, "save_directory"),
        )
        print(f"Saved student_search_results to {path}")

    def answer(
        self,
        query: Optional[str] = None,
        k: int = 5,
        as_json: bool = False,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Answer a single query using the retrieved context.

        Args:
            query: The question to answer.
            k: Number of sources retrieved as context.
            as_json: Print the StudentSearchResultsAndAnswer JSON.
            save_directory: Directory receiving query.json.
        """
        count = _as_int(k, "k")
        directory = _as_path(save_directory, "save_directory")
        result = self._pipeline.answer(_as_query(query), count)
        output = StudentSearchResultsAndAnswer(
            search_results=[result], k=count
        )
        save_model(directory, "query.json", output)
        if as_json:
            print(output.model_dump_json(indent=2))
            return
        print("Sources:")
        for rank, source in enumerate(result.retrieved_sources, start=1):
            print(
                f"{rank:2d}. {source.file_path} "
                f"[{source.first_character_index}:"
                f"{source.last_character_index}]"
            )
        print("\nAnswer:")
        print(result.answer)

    def answer_dataset(
        self,
        student_search_results_path: Optional[str] = None,
        save_directory: Optional[str] = None,
        max_sources: Optional[int] = None,
    ) -> None:
        """Generate answers for a dataset of search results.

        Args:
            student_search_results_path: A StudentSearchResults JSON file.
            save_directory: Directory receiving the
                StudentSearchResultsAndAnswer file (same file name).
            max_sources: Cap on the sources used per answer.
        """
        limit = (
            None if max_sources is None
            else _as_int(max_sources, "max_sources")
        )
        path = self._pipeline.answer_dataset(
            _as_path(
                student_search_results_path, "student_search_results_path"
            ),
            _as_path(save_directory, "save_directory"),
            limit,
        )
        print(f"Saved student_search_results_and_answer to {path}")

    def evaluate(
        self,
        student_search_results_path: Optional[str] = None,
        dataset_path: Optional[str] = None,
        max_context_length: int = MAX_CONTEXT_LENGTH,
    ) -> None:
        """Report recall@k of a results file against a ground-truth dataset.

        Args:
            student_search_results_path: A StudentSearchResults JSON file.
            dataset_path: The AnsweredQuestions RagDataset file.
            max_context_length: Maximum allowed source width.
        """
        recalls = self._pipeline.evaluate(
            _as_path(
                student_search_results_path, "student_search_results_path"
            ),
            _as_path(dataset_path, "dataset_path"),
            _as_int(max_context_length, "max_context_length", minimum=1),
        )
        print("Evaluation Results")
        print("=" * 40)
        print(
            "  ".join(
                f"Recall@{k}: {value:.3f}" for k, value in recalls.items()
            )
        )

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Expose search and answer over a local HTTP API (bonus).

        Args:
            host: Interface to bind.
            port: TCP port to listen on (1..65535).
        """
        number = _as_int(port, "port", minimum=1)
        if number > MAX_PORT:
            raise InputError(
                f"--port must be at most {MAX_PORT}, got {number}"
            )
        from src.api import serve

        serve(self._pipeline, str(host), number)

    def version(self) -> None:
        """Print the project version."""
        from src import __version__

        print(json.dumps({"version": __version__}))

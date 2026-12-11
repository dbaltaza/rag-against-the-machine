"""Orchestration of the RAG stages: index, retrieve, generate, evaluate."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from src.evaluation import DEFAULT_KS, evaluate_recall, validate_results
from src.generation import Generator
from src.index import Index, build_index
from src.io_utils import (
    PROJECT_ROOT,
    InputError,
    load_model,
    project_relative_path,
    save_model,
)
from src.models import (
    MAX_CONTEXT_LENGTH,
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    ScoredSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)


class RagPipeline:
    """Ties the stages together and owns the lazily-loaded components.

    Args:
        raw_directory: Corpus root (``data/raw``).
        processed_directory: Index directory (``data/processed``).
        model_name: Language model used for answers.
    """

    def __init__(
        self,
        raw_directory: str | Path = "data/raw",
        processed_directory: str | Path = "data/processed",
        model_name: str = "Qwen/Qwen3-0.6B",
    ) -> None:
        self.raw_directory = Path(raw_directory)
        self.processed_directory = Path(processed_directory)
        self.model_name = model_name
        self._index: Optional[Index] = None
        self._generator: Optional[Generator] = None

    # -- components ------------------------------------------------------

    @property
    def index(self) -> Index:
        """The Index, loaded from disk on first access."""
        if self._index is None:
            self._index = Index.load(self.processed_directory)
        return self._index

    @property
    def generator(self) -> Generator:
        """The answer generator, loaded on first access."""
        if self._generator is None:
            self._generator = Generator(model_name=self.model_name)
        return self._generator

    # -- indexing --------------------------------------------------------

    def build_index(self, max_chunk_size: int = 2000) -> Index:
        """Build the Index from the raw corpus, save it and keep it.

        Args:
            max_chunk_size: Maximum chunk size in characters.

        Returns:
            The new Index, already written under ``processed_directory``.
        """
        if not self.raw_directory.is_dir():
            raise InputError(
                f"Raw corpus directory not found: {self.raw_directory}"
            )
        index = build_index(self.raw_directory, max_chunk_size)
        index.save(self.processed_directory)
        self._index = index
        return index

    # -- retrieval -------------------------------------------------------

    def search(self, query: str, k: int) -> List[ScoredSource]:
        """Retrieve the top-``k`` sources for one query."""
        if k <= 0 or not query.strip():
            return []
        return self.index.search(query, k)

    def search_dataset(
        self,
        dataset_path: str | Path,
        k: int,
        save_directory: str | Path,
    ) -> Path:
        """Search every question of a dataset and write the results.

        Returns:
            The path of the written StudentSearchResults file.
        """
        dataset = load_model(dataset_path, RagDataset)
        entries: List[MinimalSearchResults] = []
        for question in tqdm(
            dataset.rag_questions, desc="Searching", unit="question"
        ):
            hits = self.search(question.question, k)
            entries.append(
                MinimalSearchResults(
                    question_id=question.question_id,
                    question=question.question,
                    retrieved_sources=[hit.to_minimal() for hit in hits],
                )
            )
        results = StudentSearchResults(search_results=entries, k=k)
        return save_model(save_directory, Path(dataset_path).name, results)

    # -- generation ------------------------------------------------------

    def answer(self, query: str, k: int) -> MinimalAnswer:
        """Retrieve sources for a query and generate an answer."""
        hits = self.search(query, k)
        text = self.generator.answer(query, hits)
        return MinimalAnswer(
            question=query,
            retrieved_sources=[hit.to_minimal() for hit in hits],
            answer=text,
            question_id=_new_id(),
        )

    def answer_dataset(
        self,
        student_search_results_path: str | Path,
        save_directory: str | Path,
        max_sources: Optional[int] = None,
    ) -> Path:
        """Generate an answer for every entry of a search results file.

        Validate every source against the configured corpus before
        generation. Read each corpus file once.

        Returns:
            The path of the written StudentSearchResultsAndAnswer file.
        """
        results = load_model(student_search_results_path, StudentSearchResults)
        problems = validate_results(results, MAX_CONTEXT_LENGTH)
        if problems:
            raise InputError(f"Invalid search results: {problems[0]}")

        corpus_root = self.raw_directory.resolve()
        file_texts: Dict[str, str] = {}
        source_batches = [
            [
                self._read_source(source, corpus_root, file_texts)
                for source in entry.retrieved_sources
            ]
            for entry in results.search_results
        ]
        answers: List[MinimalAnswer] = []
        for entry, sources in tqdm(
            zip(results.search_results, source_batches),
            total=len(results.search_results),
            desc="Answering",
            unit="question",
        ):
            text = self.generator.answer(entry.question, sources[:max_sources])
            answers.append(
                MinimalAnswer(
                    question_id=entry.question_id,
                    question=entry.question,
                    retrieved_sources=[
                        source.to_minimal() for source in sources
                    ],
                    answer=text,
                )
            )
        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        )
        return save_model(
            save_directory, Path(student_search_results_path).name, output
        )

    def _read_source(
        self, source: MinimalSource, corpus_root: Path,
        file_texts: Dict[str, str],
    ) -> ScoredSource:
        """Read a validated span from a file inside the corpus."""
        path = PROJECT_ROOT / source.file_path
        if source.file_path not in file_texts:
            try:
                target = path.resolve(strict=True)
                if not target.is_relative_to(corpus_root):
                    raise InputError(f"Source is outside the corpus: {path}")
                if not target.is_file():
                    raise InputError(f"Source is not a file: {path}")
                file_texts[source.file_path] = target.read_text(
                    encoding="utf-8"
                )
            except (OSError, RuntimeError, ValueError) as error:
                raise InputError(
                    f"Cannot read source {source.file_path}: {error}"
                ) from error
        content = file_texts[source.file_path]
        start = source.first_character_index
        end = source.last_character_index
        if end > len(content):
            raise InputError(
                f"Source span {start}:{end} exceeds the file length "
                f"({len(content)}): {source.file_path}"
            )
        return ScoredSource(
            file_path=project_relative_path(path),
            first_character_index=start,
            last_character_index=end,
            score=0.0,
            text=content[start:end],
        )

    # -- evaluation ------------------------------------------------------

    def evaluate(
        self,
        student_search_results_path: str | Path,
        dataset_path: str | Path,
        max_context_length: int = MAX_CONTEXT_LENGTH,
    ) -> Dict[int, float]:
        """Validate a results file and compute recall@k against a dataset.

        Returns:
            Mapping from k to recall.
        """
        results = load_model(student_search_results_path, StudentSearchResults)
        dataset = load_model(dataset_path, RagDataset)
        problems = validate_results(results, max_context_length)
        print(f"Student data is valid: {not problems}")
        for problem in problems[:10]:
            print(f"  - {problem}")
        if len(problems) > 10:
            print(f"  ... and {len(problems) - 10} more problems")
        recalls = evaluate_recall(results, dataset, DEFAULT_KS)
        return recalls


def _new_id() -> str:
    """Return a fresh question identifier."""
    import uuid

    return str(uuid.uuid4())

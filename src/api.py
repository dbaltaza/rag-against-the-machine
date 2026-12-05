"""Local HTTP API exposing search and answer generation (bonus)."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Dict

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.io_utils import InputError
from src.models import MinimalAnswer, MinimalSearchResults
from src.pipeline import RagPipeline


class Request(BaseModel):
    """Base of every request body: unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class QueryRequest(Request):
    """Body of the search and answer endpoints."""

    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=0, le=100)


def create_router(
    pipeline: RagPipeline,
    lock: AbstractContextManager[Any] | None = None,
) -> APIRouter:
    """The ``/search`` and ``/answer`` endpoints around a pipeline.

    Args:
        pipeline: The pipeline both endpoints delegate to.
        lock: Held while the pipeline runs, for servers that also rebuild
            the index concurrently.  No locking when omitted.
    """
    router = APIRouter()
    guard = lock if lock is not None else nullcontext()

    @router.post("/search", response_model=MinimalSearchResults)
    def search(request: QueryRequest) -> MinimalSearchResults:
        """Return the top-k sources for a query."""
        try:
            with guard:
                hits = pipeline.search(request.query.strip(), request.k)
        except (InputError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=str(error))
        return MinimalSearchResults(
            question_id="query",
            question=request.query,
            retrieved_sources=[hit.to_minimal() for hit in hits],
        )

    @router.post("/answer", response_model=MinimalAnswer)
    def answer(request: QueryRequest) -> MinimalAnswer:
        """Retrieve sources and generate an answer."""
        try:
            with guard:
                return pipeline.answer(request.query.strip(), request.k)
        except (InputError, RuntimeError) as error:
            raise HTTPException(status_code=503, detail=str(error))

    return router


def create_app(pipeline: RagPipeline) -> FastAPI:
    """Build the FastAPI application around a pipeline."""
    app = FastAPI(title="RAG against the machine", version="1.0.0")

    @app.get("/health")
    def health() -> Dict[str, Any]:
        """Liveness probe with index statistics."""
        try:
            manifest = pipeline.retriever.manifest
        except InputError as error:
            raise HTTPException(status_code=503, detail=str(error))
        return {
            "status": "ok",
            "chunks": manifest.chunk_count,
            "files": manifest.file_count,
        }

    app.include_router(create_router(pipeline))
    return app


def serve(pipeline: RagPipeline, host: str, port: int) -> None:
    """Run the API with uvicorn until interrupted."""
    import uvicorn

    uvicorn.run(create_app(pipeline), host=host, port=port, log_level="info")

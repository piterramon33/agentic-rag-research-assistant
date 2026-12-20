"""HTTP API and web UI.

Read-only by design: documents are ingested with the CLI, not over HTTP. The server has
no authentication of its own, so keep it on localhost or put it behind your organization's
access controls. Question text is never written to logs.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .agent.database import DEFAULT_DB_PATH, DatabaseTool
from .agent.models import Limits, Mode, ResearchAnswer
from .agent.runner import ResearchAgent, build_agent_model
from .agent.tools import web_tool_from_env
from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH
from .models import Answer, DocType, SourceDocument
from .pipeline import SinglePassRAG, open_rag

STATIC_DIR = Path(__file__).parent / "static"


class ResearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    # auto: use the agent only when the question needs it.
    mode: Mode = "auto"
    # A caller may tighten the limits for one question but never raise them past these caps.
    max_steps: int | None = Field(default=None, ge=1, le=40)
    max_tokens: int | None = Field(default=None, ge=1, le=200_000)
    max_cost_usd: float | None = Field(default=None, gt=0, le=2.0)


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    doc_types: list[DocType] | None = None
    min_year: int | None = Field(default=None, ge=1900, le=2100)


class Health(BaseModel):
    status: str
    documents: int
    chunks: int
    generator: str


def load_rag(index_path: Path | None = None) -> SinglePassRAG:
    path = Path(index_path or os.environ.get("AGENTRAG_INDEX") or DEFAULT_INDEX_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"No index at {path}. Build one first: agentrag ingest <folder-of-documents>"
        )
    return open_rag(path)


def create_app(rag: SinglePassRAG | None = None, agent: ResearchAgent | None = None) -> FastAPI:
    app = FastAPI(
        title="Agentic RAG Research Assistant",
        version="0.1.0",
        description="An agent plans sub-questions, routes each to documents, a database or the "
        "web, grades the evidence and answers with citations, within step, token and cost "
        "limits. Decision support for professionals; not a medical device.",
    )
    state: dict[str, object] = {}

    def get_rag() -> SinglePassRAG:
        if "rag" not in state:
            try:
                state["rag"] = (agent.rag if agent else None) or rag or load_rag()
            except FileNotFoundError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["rag"]

    def get_agent() -> ResearchAgent:
        if "agent" not in state:
            current = get_rag()
            # Web search stays off unless AGENTRAG_WEB=on: it sends sub-queries off the machine.
            state["agent"] = agent or ResearchAgent(
                current,
                build_agent_model(None, current),
                database=DatabaseTool(Path(os.environ.get("AGENTRAG_DB") or DEFAULT_DB_PATH)),
                web=web_tool_from_env(),
            )
        return state["agent"]

    @app.post("/research", response_model=ResearchAnswer)
    def research(request: ResearchRequest) -> ResearchAnswer:
        """Answer with the agent. The response carries the plan, the trace and the spend."""
        current = get_agent()
        limits = Limits(
            max_steps=min(request.max_steps or current.limits.max_steps, current.limits.max_steps),
            max_tokens=min(request.max_tokens or current.limits.max_tokens, current.limits.max_tokens),
            max_cost_usd=min(request.max_cost_usd or current.limits.max_cost_usd, current.limits.max_cost_usd),
            max_retries=current.limits.max_retries,
            max_parallel=current.limits.max_parallel,
            max_sub_questions=current.limits.max_sub_questions,
        )
        try:
            return current.ask(request.question, mode=request.mode, limits=limits)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/health", response_model=Health)
    def health() -> Health:
        current = get_rag()
        return Health(
            status="ok",
            documents=len(current.index.documents),
            chunks=len(current.index.chunks),
            generator=current.generator.name,
        )

    @app.get("/documents", response_model=list[SourceDocument])
    def documents() -> list[SourceDocument]:
        return sorted(get_rag().index.documents.values(), key=lambda d: d.title.lower())

    @app.post("/query", response_model=Answer)
    def query(request: QueryRequest) -> Answer:
        try:
            return get_rag().ask(
                request.question,
                top_k=request.top_k,
                doc_types=request.doc_types,
                min_year=request.min_year,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except GenerationError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/", include_in_schema=False)
    def ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

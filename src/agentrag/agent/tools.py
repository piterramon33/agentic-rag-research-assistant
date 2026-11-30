"""The agent's sources: the document library and web search. (The database is in database.py.)

Every tool has the same small surface: ``spec()`` tells the planner what the source holds
and whether it can be used right now, and ``run(call)`` returns evidence items. A tool that
cannot run raises ``ToolError``; it never invents results.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Protocol

from ..retrieval import HybridRetriever
from .database import ToolError
from .models import Evidence, ToolCall, ToolSpec

# Tavily bills one credit per basic search. This is the pay-as-you-go price of a credit at
# the time of writing and is only an assumption: set AGENTRAG_WEB_COST_PER_SEARCH to the
# rate on your plan so the cost limit counts web searches correctly.
DEFAULT_WEB_COST_PER_SEARCH = 0.008


class Tool(Protocol):
    name: str
    # Dollars charged per call by the source itself (model tokens are counted separately).
    cost_per_call: float

    def spec(self) -> ToolSpec: ...

    def run(self, call: ToolCall) -> list[Evidence]: ...


class DocumentSearchTool:
    """Search the indexed document library with the hybrid retriever."""

    name = "documents"
    cost_per_call = 0.0

    def __init__(self, retriever: HybridRetriever, *, top_k: int = 4) -> None:
        self.retriever = retriever
        self.top_k = top_k

    def spec(self) -> ToolSpec:
        documents = sorted(self.retriever.index.documents.values(), key=lambda d: d.title.lower())
        listed = "\n".join(
            f"- {d.title} ({d.doc_type.value.replace('_', ' ')}"
            + (f", {d.year}" if d.year else "")
            + ")"
            for d in documents[:40]
        )
        more = f"\n- ... and {len(documents) - 40} more" if len(documents) > 40 else ""
        return ToolSpec(
            name="documents",
            description="The organization's own library of guidelines, research papers and "
            "protocols, searched by keyword. The most trusted source for clinical content. "
            f"It holds {len(documents)} document(s):\n{listed}{more}",
            available=bool(documents),
            unavailable_reason=None if documents else "The document index is empty.",
        )

    def run(self, call: ToolCall) -> list[Evidence]:
        weights = self.retriever.term_weights(call.query)
        evidence: list[Evidence] = []
        for item in self.retriever.retrieve(call.query, self.top_k):
            document, chunk = item.document, item.chunk
            evidence.append(
                Evidence(
                    id=chunk.chunk_id,
                    kind="documents",
                    title=document.title,
                    text=chunk.text,
                    locator=chunk.section or (f"p. {chunk.page}" if chunk.page else None),
                    url=document.url,
                    score=item.query_coverage,
                    synthetic=document.synthetic,
                    metadata={
                        "doc_id": document.doc_id,
                        "doc_type": document.doc_type.value,
                        "organization": document.organization,
                        "year": document.year,
                        "evidence_level": document.evidence_level,
                        "matched_terms": item.matched_terms,
                        "term_weights": weights,
                        "dense_similarity": item.dense_similarity,
                    },
                )
            )
        return evidence


class WebSearchTool:
    """Search the public web through Tavily.

    Off unless explicitly enabled: every query it runs leaves the machine. Results are
    unvetted pages, so the agent labels them as such and the planner is told to prefer the
    document library for clinical content.
    """

    name = "web"

    def __init__(
        self,
        client: Any | None = None,
        *,
        enabled: bool = False,
        api_key: str | None = None,
        max_results: int = 4,
        include_domains: list[str] | None = None,
        cost_per_call: float | None = None,
    ) -> None:
        self.enabled = enabled
        self.max_results = max_results
        self.include_domains = include_domains or []
        self.cost_per_call = (
            cost_per_call
            if cost_per_call is not None
            else float(os.environ.get("AGENTRAG_WEB_COST_PER_SEARCH", DEFAULT_WEB_COST_PER_SEARCH))
        )
        self._client = client
        self._api_key = api_key or os.environ.get("TAVILY_API_KEY")
        self._reason: str | None = None
        if not enabled:
            self._reason = "Web search is switched off. Enable it with --web or AGENTRAG_WEB=on."
        elif client is None and not self._api_key:
            self._reason = "Web search needs TAVILY_API_KEY."
        elif client is None:
            try:
                from tavily import TavilyClient
            except ImportError:
                self._reason = "Web search needs the 'web' extra: pip install 'agentrag[web]'"
            else:
                self._client = TavilyClient(api_key=self._api_key)

    def spec(self) -> ToolSpec:
        scope = (
            f" Restricted to: {', '.join(self.include_domains)}." if self.include_domains else ""
        )
        return ToolSpec(
            name="web",
            description="Public web search. Use only for what the library and the database "
            "cannot hold: recent developments, or topics outside the library. Results are "
            f"unvetted web pages.{scope}",
            available=self._reason is None,
            unavailable_reason=self._reason,
            keywords=["latest", "recent", "recently", "news", "new", "update", "updated", "today"],
        )

    def run(self, call: ToolCall) -> list[Evidence]:
        if self._reason is not None:
            raise ToolError(self._reason)
        options: dict[str, Any] = {"max_results": self.max_results, "search_depth": "basic"}
        if self.include_domains:
            options["include_domains"] = self.include_domains
        try:
            response = self._client.search(call.query, **options)
        except Exception as exc:  # The client raises its own error types; none carry the query.
            raise ToolError(f"Web search failed: {type(exc).__name__}.") from exc
        evidence: list[Evidence] = []
        for result in response.get("results", []):
            url = str(result.get("url") or "")
            content = str(result.get("content") or "").strip()
            if not url or not content:
                continue
            evidence.append(
                Evidence(
                    id=f"web:{hashlib.sha256(url.encode()).hexdigest()[:10]}",
                    kind="web",
                    title=str(result.get("title") or url),
                    text=content,
                    locator=url,
                    url=url,
                    score=float(result.get("score") or 0.0),
                )
            )
        return evidence


def web_tool_from_env(enabled: bool | None = None) -> WebSearchTool:
    """Build the web tool from ``AGENTRAG_WEB`` and ``AGENTRAG_WEB_DOMAINS``."""
    if enabled is None:
        enabled = os.environ.get("AGENTRAG_WEB", "off").lower() in {"on", "1", "true", "yes"}
    domains = [d.strip() for d in os.environ.get("AGENTRAG_WEB_DOMAINS", "").split(",") if d.strip()]
    return WebSearchTool(enabled=enabled, include_domains=domains)

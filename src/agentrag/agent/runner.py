"""The research assistant: a complexity gate in front of two ways to answer.

* ``single_pass``: retrieve once, generate once. Cheap, and enough for most questions.
* ``research``: the agent loop. Plans sub-questions, routes each to a source, grades the
  evidence, retries weak retrievals, and writes one cited answer.

``ask`` picks between them. The gate uses only free, local signals (how many parts the
question has, whether it asks for something only the database or the web holds, how well
one retrieval covers it), so deciding costs nothing.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from langgraph.errors import GraphRecursionError

from ..models import Statement
from ..pipeline import NO_EVIDENCE, SinglePassRAG, open_rag
from ..usage import Usage
from .claude import AgentModelError, ClaudeAgentModel
from .database import DEFAULT_DB_PATH, DatabaseTool
from .graph import LIMIT_NAMES, AgentModel, RunContext, build_graph, initial_state
from .heuristic import HeuristicAgentModel, mentions, split_clauses
from .models import (
    Evidence, EvidenceCitation, GateDecision, Limits, Metrics, Mode, ResearchAnswer, Synthesis,
    ToolSpec, TraceStep,
)
from .tools import DocumentSearchTool, Tool, WebSearchTool, web_tool_from_env

_CITATION_DETAILS = ("doc_id", "doc_type", "organization", "year", "evidence_level")


class ResearchAgent:
    def __init__(
        self,
        rag: SinglePassRAG,
        model: AgentModel | None = None,
        *,
        database: DatabaseTool | None = None,
        web: WebSearchTool | None = None,
        limits: Limits | None = None,
        documents_top_k: int = 4,
        weak_retrieval_coverage: float = 0.5,
    ) -> None:
        self.rag = rag
        self.model: AgentModel = model or HeuristicAgentModel(rag.retriever.term_weights)
        self.tools: dict[str, Tool] = {
            "documents": DocumentSearchTool(rag.retriever, top_k=documents_top_k)
        }
        if database is not None:
            self.tools["database"] = database
        if web is not None:
            self.tools["web"] = web
        self.limits = limits or Limits()
        self.weak_retrieval_coverage = weak_retrieval_coverage
        self.graph = build_graph(self.model, self.tools)

    def specs(self) -> list[ToolSpec]:
        return [tool.spec() for tool in self.tools.values()]

    # --- gate ---------------------------------------------------------------------------

    def gate(self, question: str) -> GateDecision:
        """Decide whether the question needs the agent, using free local signals only."""
        reasons: list[str] = []
        clauses = split_clauses(question)
        if len(clauses) > 1:
            reasons.append(f"The question has {len(clauses)} parts.")
        for spec in self.specs():
            if spec.name != "documents" and spec.available and mentions(question, spec.keywords):
                reasons.append(f"It asks for something only the {spec.name} holds.")
        retrieved = self.rag.retriever.retrieve(question, self.rag.top_k)
        best = max((item.query_coverage for item in retrieved), default=0.0)
        if best < self.weak_retrieval_coverage:
            reasons.append(
                f"One retrieval looks weak: the best passage covers {best:.0%} of the "
                "question's key terms, so a rewritten query may do better."
            )
        if reasons:
            return GateDecision(use_agent=True, reasons=reasons)
        return GateDecision(
            use_agent=False,
            reasons=["One part, and one retrieval covers it: a single pass is enough."],
        )

    # --- entry point --------------------------------------------------------------------

    def ask(self, question: str, mode: Mode = "auto", limits: Limits | None = None) -> ResearchAnswer:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        started = time.perf_counter()
        gate: GateDecision | None = None
        if mode == "auto":
            gate = self.gate(question)
            use_agent = gate.use_agent
        else:
            use_agent = mode == "agent"
        answer = self.research(question, limits) if use_agent else self.single_pass(question)
        if gate is not None:
            verdict = "agent" if gate.use_agent else "single pass"
            answer.gate = gate
            answer.trace.insert(0, TraceStep(node="gate", summary=f"{verdict}: {' '.join(gate.reasons)}"))
        answer.metrics.latency_s = time.perf_counter() - started
        return answer

    # --- single pass --------------------------------------------------------------------

    def single_pass(self, question: str) -> ResearchAnswer:
        """Answer with one retrieval and one generation: the baseline."""
        started = time.perf_counter()
        answer = self.rag.ask(question)
        usage = Usage.from_counts(answer.model, answer.usage)
        # The pipeline abstains before generating when retrieval finds nothing usable.
        generated = bool(answer.citations) or bool(usage.calls) or not answer.abstained
        trace = [
            TraceStep(
                node="retrieve", tool="documents", query=question, results=len(answer.retrieved),
                counted=True, summary=f"{len(answer.retrieved)} passage(s) in one retrieval",
            )
        ]
        if generated:
            trace.append(
                TraceStep(
                    node="synthesize", counted=True, usage=usage,
                    summary=f"Answered with the {answer.generator} generator",
                )
            )
        else:
            trace.append(TraceStep(node="synthesize", summary="Retrieval found too little: abstained without generating."))
        return ResearchAnswer(
            question=question,
            path="single_pass",
            model=answer.generator,
            statements=answer.statements,
            citations=[
                EvidenceCitation(
                    number=c.number, evidence_id=c.chunk_id, kind="documents", title=c.title,
                    locator=c.section or (f"p. {c.page}" if c.page else None), url=c.url,
                    synthetic=c.synthetic, quotes=c.quotes,
                    details={k: v for k, v in c.model_dump(mode="json").items() if k in _CITATION_DETAILS and v},
                )
                for c in answer.citations
            ],
            abstained=answer.abstained,
            warnings=answer.warnings,
            trace=trace,
            metrics=Metrics(
                steps=1 + int(generated),
                model_calls=int(generated),
                tool_calls=1,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=usage.cost_usd,
                latency_s=time.perf_counter() - started,
                price_assumed=usage.price_assumed,
            ),
        )

    # --- agent --------------------------------------------------------------------------

    def research(self, question: str, limits: Limits | None = None) -> ResearchAnswer:
        """Answer with the agent loop, within the given limits."""
        limits = limits or self.limits
        started = time.perf_counter()
        # Each attempt at a sub-question walks at most four nodes; the step limit bounds the
        # attempts. The recursion limit is a backstop that should never be the one to fire.
        config = {"recursion_limit": 4 * limits.max_steps + 2 * limits.max_sub_questions + 10}
        try:
            state = self.graph.invoke(initial_state(question), config, context=RunContext(limits=limits))
        except GraphRecursionError as exc:  # pragma: no cover - guarded by the step limit
            raise RuntimeError("The agent graph exceeded its recursion limit.") from exc

        synthesis: Synthesis = state["synthesis"] or Synthesis(abstained=True)
        evidence: dict[str, Evidence] = state["evidence"]
        warnings: list[str] = list(state["warnings"])
        statements, citations = self._resolve_citations(synthesis, evidence, warnings)

        # Branches of one wave finish in any order; report sub-questions in plan order.
        order = {sub.id: n for n, sub in enumerate(state["plan"].sub_questions)} if state["plan"] else {}
        results = sorted(state["results"], key=lambda r: order.get(r.id, len(order)))
        open_items = [r for r in results if r.status != "answered"]
        abstained = synthesis.abstained or not citations
        if abstained:
            explanation = "".join(s.text for s in synthesis.statements).strip() if synthesis.abstained else ""
            statements = [Statement(text=explanation or NO_EVIDENCE)]
            citations = []
            if not synthesis.abstained and synthesis.statements:
                warnings.append("The generated answer had no valid citations and was withheld.")
        for result in open_items:
            warnings.append(f"No answer was found for: \"{result.text}\" ({result.reason})")
        if state["stopped_by"] in ("max_steps", "max_tokens", "max_cost_usd"):
            warnings.append(
                f"The {LIMIT_NAMES[state['stopped_by']]} was reached, so the search stopped early. "
                "The answer uses only the evidence gathered before that."
            )
        if any(c.synthetic for c in citations):
            warnings.append("At least one cited source is synthetic demo content, not real clinical evidence.")
        if any(c.kind == "web" for c in citations):
            warnings.append("At least one cited source is a public web page that has not been vetted.")

        usage: Usage = state["usage"]
        if usage.price_assumed:
            warnings.append(
                "The model has no listed price, so cost was counted at the highest listed rate. "
                "Set AGENTRAG_PRICE_INPUT and AGENTRAG_PRICE_OUTPUT to correct it."
            )
        return ResearchAnswer(
            question=question,
            path="agent",
            model=self.model.name,
            statements=statements,
            citations=citations,
            abstained=abstained,
            warnings=warnings,
            plan=state["plan"],
            sub_questions=results,
            trace=state["trace"],
            metrics=Metrics(
                steps=state["steps"],
                model_calls=state["model_calls"],
                tool_calls=state["tool_calls"],
                retries=state["retries"],
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=usage.cost_usd + state["tool_cost"],
                latency_s=time.perf_counter() - started,
                stopped_by=state["stopped_by"],
                price_assumed=usage.price_assumed,
            ),
        )

    @staticmethod
    def _resolve_citations(
        synthesis: Synthesis, evidence: dict[str, Evidence], warnings: list[str]
    ) -> tuple[list[Statement], list[EvidenceCitation]]:
        """Number citations in order of first use, rejecting anything not retrieved this run."""
        citations: dict[str, EvidenceCitation] = {}
        statements: list[Statement] = []
        for draft in synthesis.statements:
            numbers: list[int] = []
            for evidence_id in draft.evidence_ids:
                item = evidence.get(evidence_id)
                if item is None:
                    warnings.append(f"Dropped a citation to evidence that was never retrieved ({evidence_id}).")
                    continue
                if evidence_id not in citations:
                    citations[evidence_id] = EvidenceCitation(
                        number=len(citations) + 1, evidence_id=evidence_id, kind=item.kind,
                        title=item.title, locator=item.locator, url=item.url, synthetic=item.synthetic,
                        details={k: item.metadata[k] for k in _CITATION_DETAILS if item.metadata.get(k)},
                    )
                citation = citations[evidence_id]
                for quote in draft.quotes.get(evidence_id, []):
                    if quote not in citation.quotes:
                        citation.quotes.append(quote)
                if citation.number not in numbers:
                    numbers.append(citation.number)
            statements.append(Statement(text=draft.text, citations=numbers))
        return statements, list(citations.values())


def build_agent_model(kind: str | None, rag: SinglePassRAG) -> AgentModel:
    """Choose the agent's model: ``claude``, ``gemini``, ``heuristic``, or ``auto`` (the default).

    ``auto`` uses Claude when an API credential is present and the ``anthropic`` package is
    installed, and the offline heuristic otherwise. Gemini is only used when asked for by
    name, since its free tier may use what is sent to improve Google's products.
    """
    kind = (kind or os.environ.get("AGENTRAG_AGENT_MODEL") or "auto").lower()
    if kind not in {"auto", "claude", "gemini", "heuristic"}:
        raise ValueError(f"Unknown agent model '{kind}'. Use auto, claude, gemini or heuristic.")
    if kind == "gemini":
        from .gemini import GeminiAgentModel

        return GeminiAgentModel()
    has_credential = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    if kind == "heuristic" or (kind == "auto" and not has_credential):
        return HeuristicAgentModel(rag.retriever.term_weights)
    try:
        return ClaudeAgentModel()
    except AgentModelError:
        if kind == "claude":
            raise
        return HeuristicAgentModel(rag.retriever.term_weights)


def open_agent(
    index_path: Path,
    *,
    db_path: Path | None = None,
    agent_model: str | None = None,
    generator: str | None = None,
    web: bool | None = None,
    limits: Limits | None = None,
) -> ResearchAgent:
    """Load an index from disk and wire up the agent, its tools and its model."""
    rag = open_rag(Path(index_path), generator)
    db_path = Path(db_path or os.environ.get("AGENTRAG_DB") or DEFAULT_DB_PATH)
    return ResearchAgent(
        rag,
        build_agent_model(agent_model, rag),
        database=DatabaseTool(db_path),
        web=web_tool_from_env(web),
        limits=limits,
    )

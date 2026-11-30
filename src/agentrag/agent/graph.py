"""The agent loop as a LangGraph state machine.

    plan -> route -> retrieve -> grade -+-> (next sub-question) route
                        ^               +-> rewrite -> retrieve      (evidence was weak)
                        |               +-> synthesize -> END        (all sub-questions done)
                        +---------------+

Each node does one thing and appends one entry to the trace. Before every model call and
every tool call the node checks the step, token and cost limits; when one is reached the
graph stops gathering and goes straight to ``synthesize``, which answers from whatever
evidence was already graded sufficient. A limit never raises: the caller always gets an
answer, a partial answer, or an abstention, with the reason recorded.
"""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from typing_extensions import TypedDict

from ..usage import Usage
from .claude import AgentModelError
from .database import ToolError
from .heuristic import extractive_synthesis
from .models import (
    Attempt, Evidence, Grade, Limits, Plan, SubQuestion, SubQuestionResult, Synthesis, ToolCall,
    ToolSpec, TraceStep,
)
from .tools import Tool

LIMIT_NAMES = {
    "max_steps": "step limit",
    "max_tokens": "token limit",
    "max_cost_usd": "cost limit",
    "model_error": "model failure",
}


class AgentModel(Protocol):
    """The four decisions the agent delegates. Implemented by Claude and by a heuristic."""

    name: str

    def plan(self, question: str, tools: list[ToolSpec], max_sub_questions: int) -> tuple[Plan, Usage]: ...

    def formulate(
        self, question: str, sub_question: SubQuestion, tool: ToolSpec,
        findings: dict[str, str], attempts: list[Attempt],
        alternatives: list[ToolSpec] | None = None,
    ) -> tuple[ToolCall, Usage]: ...

    def grade(
        self, sub_question: SubQuestion, call: ToolCall, evidence: list[Evidence]
    ) -> tuple[Grade, Usage]: ...

    def synthesize(
        self, question: str, results: list[SubQuestionResult], evidence: dict[str, Evidence]
    ) -> tuple[Synthesis, Usage]: ...


@dataclass
class RunContext:
    """Per-question settings, passed to the graph at invoke time."""

    limits: Limits


class AgentState(TypedDict, total=False):
    question: str
    plan: Plan | None
    # Index of the sub-question being worked on.
    position: int
    call: ToolCall | None
    attempts: dict[str, list[Attempt]]
    evidence: dict[str, Evidence]
    results: list[SubQuestionResult]
    findings: dict[str, str]
    synthesis: Synthesis | None
    stopped_by: str | None
    next: str
    # Accumulated across nodes: each node returns only what it adds.
    trace: Annotated[list[TraceStep], operator.add]
    warnings: Annotated[list[str], operator.add]
    usage: Annotated[Usage, operator.add]
    steps: Annotated[int, operator.add]
    model_calls: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    retries: Annotated[int, operator.add]
    tool_cost: Annotated[float, operator.add]


def initial_state(question: str) -> AgentState:
    return AgentState(
        question=question, plan=None, position=0, call=None, attempts={}, evidence={},
        results=[], findings={}, synthesis=None, stopped_by=None, next="plan", trace=[],
        warnings=[], usage=Usage(), steps=0, model_calls=0, tool_calls=0, retries=0, tool_cost=0.0,
    )


def limit_reached(state: AgentState, limits: Limits, *, reserve_step: bool = True) -> str | None:
    """Name the limit that forbids another call, if any.

    While gathering evidence one step is held back, so there is always room for the call
    that writes the answer.
    """
    usage = state["usage"]
    if state["steps"] >= limits.max_steps - (1 if reserve_step else 0):
        return "max_steps"
    if usage.total_tokens >= limits.max_tokens:
        return "max_tokens"
    if usage.cost_usd + state["tool_cost"] >= limits.max_cost_usd:
        return "max_cost_usd"
    return None


def _same_call(a: ToolCall, b: ToolCall) -> bool:
    def norm(text: str | None) -> str:
        return " ".join((text or "").lower().split())

    if a.tool != b.tool:
        return False
    return norm(a.sql) == norm(b.sql) if a.tool == "database" else norm(a.query) == norm(b.query)


def build_graph(model: AgentModel, tools: dict[str, Tool]) -> Any:
    """Compile the agent graph for a model and a set of tools."""

    def specs() -> dict[str, ToolSpec]:
        return {name: tool.spec() for name, tool in tools.items()}

    def fallback_tool(available: dict[str, ToolSpec]) -> str:
        usable = [name for name, spec in available.items() if spec.available]
        return "documents" if "documents" in usable else (usable[0] if usable else "documents")

    def current(state: AgentState) -> SubQuestion:
        return state["plan"].sub_questions[state["position"]]

    def after(state: AgentState, position: int) -> str:
        return "route" if position < len(state["plan"].sub_questions) else "synthesize"

    def stop(state: AgentState, reason: str, detail: str = "") -> dict[str, Any]:
        """Stop gathering: record why and mark every unfinished sub-question."""
        done = {result.id for result in state["results"]}
        plan = state["plan"]
        unfinished = [s for s in (plan.sub_questions if plan else []) if s.id not in done]
        label = LIMIT_NAMES[reason]
        results = list(state["results"]) + [
            SubQuestionResult(
                id=sub.id, text=sub.text, tool=sub.tool,
                status="unresolved" if state["attempts"].get(sub.id) else "skipped",
                attempts=len(state["attempts"].get(sub.id, [])),
                reason=f"Stopped by the {label} before this was answered.",
            )
            for sub in unfinished
        ]
        summary = f"Stopped by the {label}" + (f": {detail}" if detail else "")
        return {
            "results": results,
            "stopped_by": reason,
            "next": "synthesize",
            "trace": [TraceStep(node="limit", summary=f"{summary}. Answering from the evidence gathered so far.")],
        }

    def failed(state: AgentState, exc: AgentModelError) -> dict[str, Any]:
        update = stop(state, "model_error", str(exc))
        update.update(usage=exc.usage, warnings=[f"A model call failed: {exc}"])
        if exc.usage.calls:
            update.update(steps=1, model_calls=1)
        return update

    # --- nodes --------------------------------------------------------------------------

    def plan_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        limits = runtime.context.limits
        if reason := limit_reached(state, limits):
            return stop(state, reason)
        available = specs()
        started = time.perf_counter()
        try:
            plan, usage = model.plan(state["question"], list(available.values()), limits.max_sub_questions)
        except AgentModelError as exc:
            return failed(state, exc)

        notes: list[str] = []
        subs: list[SubQuestion] = []
        for sub in plan.sub_questions[: limits.max_sub_questions]:
            tool = sub.tool
            if tool not in available or not available[tool].available:
                reason = available[tool].unavailable_reason if tool in available else "not configured"
                tool = fallback_tool(available)
                notes.append(f"{sub.id} was planned for {sub.tool}, which is unavailable ({reason}); using {tool}.")
            known = {earlier.id for earlier in subs}
            subs.append(
                sub.model_copy(update={"tool": tool, "depends_on": [d for d in sub.depends_on if d in known]})
            )
        if len(plan.sub_questions) > limits.max_sub_questions:
            notes.append(f"The plan had {len(plan.sub_questions)} sub-questions; kept the first {limits.max_sub_questions}.")
        if not subs:
            subs = [SubQuestion(id="q1", text=state["question"], tool=fallback_tool(available), depends_on=[], rationale="The plan was empty; searching for the question as asked.")]
        plan = Plan(reasoning=plan.reasoning, sub_questions=subs)
        listed = "; ".join(f"{s.id} -> {s.tool}" for s in subs)
        return {
            "plan": plan,
            "next": "route",
            "usage": usage,
            "steps": 1,
            "model_calls": 1,
            "warnings": notes,
            "trace": [
                TraceStep(
                    node="plan", summary=f"{len(subs)} sub-question(s): {listed}. {plan.reasoning}".strip(),
                    counted=True, usage=usage, latency_s=time.perf_counter() - started,
                )
            ],
        }

    def route_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        sub = current(state)
        blocked = [d for d in sub.depends_on if d not in state["findings"]]
        if blocked:
            position = state["position"] + 1
            reason = f"It depends on {', '.join(blocked)}, which found nothing."
            return {
                "results": list(state["results"]) + [
                    SubQuestionResult(id=sub.id, text=sub.text, tool=sub.tool, status="skipped", reason=reason)
                ],
                "position": position,
                "next": after(state, position),
                "trace": [TraceStep(node="route", sub_question=sub.id, tool=sub.tool, summary=f"Skipped {sub.id}: {reason}")],
            }

        # A stand-alone search needs no model call: the sub-question is the query.
        if sub.tool != "database" and not sub.depends_on:
            call = ToolCall(tool=sub.tool, query=sub.text, sql=None)
            return {
                "call": call,
                "next": "retrieve",
                "trace": [
                    TraceStep(node="route", sub_question=sub.id, tool=sub.tool, query=call.query,
                              summary=f"{sub.id} -> {sub.tool}: {sub.rationale}".strip())
                ],
            }

        if reason := limit_reached(state, runtime.context.limits):
            return stop(state, reason)
        started = time.perf_counter()
        try:
            call, usage = model.formulate(state["question"], sub, specs()[sub.tool], state["findings"], [])
        except AgentModelError as exc:
            return failed(state, exc)
        call = call.model_copy(update={"tool": sub.tool})
        return {
            "call": call,
            "next": "retrieve",
            "usage": usage,
            "steps": 1,
            "model_calls": 1,
            "trace": [
                TraceStep(
                    node="route", sub_question=sub.id, tool=sub.tool, query=call.query, sql=call.sql,
                    summary=f"{sub.id} -> {sub.tool}: {sub.rationale}".strip(),
                    counted=True, usage=usage, latency_s=time.perf_counter() - started,
                )
            ],
        }

    def retrieve_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        if reason := limit_reached(state, runtime.context.limits):
            return stop(state, reason)
        sub, call = current(state), state["call"]
        tool = tools[call.tool]
        started = time.perf_counter()
        error: str | None = None
        try:
            items = tool.run(call)
        except ToolError as exc:
            items, error = [], str(exc)
        evidence = dict(state["evidence"])
        evidence.update({item.id: item for item in items})
        attempts = dict(state["attempts"])
        attempts[sub.id] = attempts.get(sub.id, []) + [
            Attempt(call=call, evidence_ids=[item.id for item in items], error=error)
        ]
        return {
            "evidence": evidence,
            "attempts": attempts,
            "next": "grade",
            "steps": 1,
            "tool_calls": 1,
            "tool_cost": tool.cost_per_call,
            "trace": [
                TraceStep(
                    node="retrieve", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                    results=len(items), counted=True, latency_s=time.perf_counter() - started,
                    summary=error or f"{len(items)} result(s) from {call.tool}",
                )
            ],
        }

    def grade_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        limits = runtime.context.limits
        sub = current(state)
        history = state["attempts"][sub.id]
        attempt = history[-1]
        items = [state["evidence"][i] for i in attempt.evidence_ids]
        update: dict[str, Any] = {}
        started = time.perf_counter()
        if not items:
            # Nothing to judge, so no model call is spent on it.
            grade = Grade(verdict="weak", reason=attempt.error or "Nothing was retrieved.", missing=[], finding="", evidence_ids=[])
            usage, counted = Usage(), False
        else:
            if reason := limit_reached(state, limits):
                return stop(state, reason)
            try:
                grade, usage = model.grade(sub, attempt.call, items)
            except AgentModelError as exc:
                return failed(state, exc)
            counted = True
            update.update(usage=usage, steps=1, model_calls=1)
            supporting = [i for i in grade.evidence_ids if i in attempt.evidence_ids]
            if grade.verdict == "sufficient" and not supporting:
                supporting = attempt.evidence_ids[:3]
            grade = grade.model_copy(update={"evidence_ids": supporting})

        attempts = dict(state["attempts"])
        attempts[sub.id] = history[:-1] + [attempt.model_copy(update={"grade": grade})]
        update["attempts"] = attempts
        step = TraceStep(
            node="grade", sub_question=sub.id, tool=attempt.call.tool, verdict=grade.verdict,
            summary=grade.reason, counted=counted, usage=usage, latency_s=time.perf_counter() - started,
        )

        if grade.verdict == "sufficient":
            position = state["position"] + 1
            findings = dict(state["findings"])
            findings[sub.id] = grade.finding
            update.update(
                findings=findings,
                position=position,
                next=after(state, position),
                results=list(state["results"]) + [
                    SubQuestionResult(
                        id=sub.id, text=sub.text, tool=attempt.call.tool, status="answered",
                        attempts=len(history), finding=grade.finding, evidence_ids=grade.evidence_ids,
                    )
                ],
                trace=[step],
            )
        elif len(history) <= limits.max_retries:
            update.update(next="rewrite", trace=[step])
        else:
            position = state["position"] + 1
            update.update(
                position=position,
                next=after(state, position),
                results=list(state["results"]) + [
                    SubQuestionResult(
                        id=sub.id, text=sub.text, tool=attempt.call.tool, status="unresolved",
                        attempts=len(history),
                        reason=f"Evidence stayed weak after {len(history)} attempt(s): {grade.reason}",
                    )
                ],
                trace=[step],
            )
        return update

    def rewrite_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        if reason := limit_reached(state, runtime.context.limits):
            return stop(state, reason)
        sub = current(state)
        history = state["attempts"][sub.id]
        available = specs()
        started = time.perf_counter()
        last_tool = history[-1].call.tool
        # A retry may move to another source, so the model is shown the others it could use.
        others = [spec for name, spec in available.items() if name != last_tool and spec.available]
        try:
            call, usage = model.formulate(
                state["question"], sub, available[last_tool], state["findings"], history, others
            )
        except AgentModelError as exc:
            return failed(state, exc)
        if call.tool not in available or not available[call.tool].available:
            call = call.model_copy(update={"tool": history[-1].call.tool})
        update: dict[str, Any] = {"usage": usage, "steps": 1, "model_calls": 1}
        latency = time.perf_counter() - started

        if any(_same_call(call, earlier.call) for earlier in history):
            # The rewrite found nothing new to try: stop retrying rather than loop.
            position = state["position"] + 1
            reason = "The rewrite produced no new query to try."
            update.update(
                position=position,
                next=after(state, position),
                results=list(state["results"]) + [
                    SubQuestionResult(
                        id=sub.id, text=sub.text, tool=call.tool, status="unresolved",
                        attempts=len(history), reason=f"{history[-1].grade.reason} {reason}",
                    )
                ],
                trace=[
                    TraceStep(node="rewrite", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                              summary=reason, counted=True, usage=usage, latency_s=latency)
                ],
            )
            return update

        update.update(
            call=call,
            next="retrieve",
            retries=1,
            trace=[
                TraceStep(
                    node="rewrite", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                    summary=f"Retry {len(history)} of {runtime.context.limits.max_retries}: new query for {call.tool}",
                    counted=True, usage=usage, latency_s=latency,
                )
            ],
        )
        return update

    def synthesize_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        results = state["results"]
        if not any(result.status == "answered" for result in results):
            return {
                "synthesis": Synthesis(abstained=True),
                "next": "end",
                "trace": [TraceStep(node="synthesize", summary="No sub-question found sufficient evidence: abstaining.")],
            }

        started = time.perf_counter()
        reason = "model_error" if state["stopped_by"] == "model_error" else limit_reached(
            state, runtime.context.limits, reserve_step=False
        )
        error: str | None = None
        if reason is None:
            try:
                synthesis, usage = model.synthesize(state["question"], results, state["evidence"])
            except AgentModelError as exc:
                error, usage = str(exc), exc.usage
            else:
                return {
                    "synthesis": synthesis,
                    "next": "end",
                    "usage": usage,
                    "steps": 1,
                    "model_calls": 1,
                    "warnings": synthesis.warnings,
                    "trace": [
                        TraceStep(
                            node="synthesize", counted=True, usage=usage,
                            latency_s=time.perf_counter() - started,
                            summary=f"Wrote the answer from {sum(r.status == 'answered' for r in results)} answered sub-question(s)",
                        )
                    ],
                }
        else:
            usage = Usage()

        # No budget (or no working model) for a written answer: quote the evidence instead.
        why = error or f"the {LIMIT_NAMES[reason]} left no room for a written answer"
        update: dict[str, Any] = {
            "synthesis": extractive_synthesis(results, state["evidence"]),
            "next": "end",
            "usage": usage,
            "warnings": [f"The answer quotes the evidence verbatim instead of summarizing it, because {why}."],
            "trace": [TraceStep(node="synthesize", summary=f"Quoted the evidence verbatim: {why}.", usage=usage)],
        }
        if error and usage.calls:
            update.update(steps=1, model_calls=1)
        return update

    # --- wiring -------------------------------------------------------------------------

    def choose(state: AgentState) -> str:
        return state["next"]

    builder = StateGraph(AgentState, context_schema=RunContext)
    builder.add_node("plan", plan_node)
    builder.add_node("route", route_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("rewrite", rewrite_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", choose, {"route": "route", "synthesize": "synthesize"})
    builder.add_conditional_edges(
        "route", choose, {"route": "route", "retrieve": "retrieve", "synthesize": "synthesize"}
    )
    builder.add_conditional_edges("retrieve", choose, {"grade": "grade", "synthesize": "synthesize"})
    builder.add_conditional_edges(
        "grade", choose, {"route": "route", "rewrite": "rewrite", "synthesize": "synthesize"}
    )
    builder.add_conditional_edges(
        "rewrite", choose, {"route": "route", "retrieve": "retrieve", "synthesize": "synthesize"}
    )
    builder.add_edge("synthesize", END)
    return builder.compile()

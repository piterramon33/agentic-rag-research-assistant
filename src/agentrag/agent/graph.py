"""The agent loop as a LangGraph state machine.

Outer graph, one pass per question:

    plan -> schedule -+-> solve (q1) -+-> schedule -> ... -> synthesize -> END
                      +-> solve (q2) -+
                      +-> synthesize       (nothing left to run, or a limit was reached)

``schedule`` sends every sub-question whose dependencies are answered to ``solve`` at the
same time, one branch each (a "wave"), and skips any whose dependency found nothing. A
sub-question that needs an earlier answer waits for the next wave.

``solve`` is itself a graph, run once per sub-question:

    route -> retrieve -> grade -+-> END                 (sufficient, or out of retries)
                ^               +-> rewrite -> retrieve (evidence was weak)

Each node does one thing and appends one entry to the trace. Before every model call and
every tool call the node claims a step from a budget that all branches share, and checks the
token and cost limits; when one is reached the branch stops and the graph goes straight to
``synthesize``, which answers from whatever evidence was already graded sufficient. A limit
never raises: the caller always gets an answer, a partial answer, or an abstention, with the
reason recorded.
"""

from __future__ import annotations

import operator
import threading
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send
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


class Budget:
    """Steps, tokens and dollars spent on one question, shared by every branch.

    Branches run in parallel threads, so a step is claimed and counted in one locked
    operation: two branches can never both take the last step. Tokens and dollars are only
    known once a call returns, so they are checked before each call and added after it. A
    run can therefore overshoot the token or cost limit by at most one call per branch in
    flight.
    """

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self._lock = threading.Lock()
        self.steps = 0
        self.tokens = 0
        self.cost_usd = 0.0

    def _blocked(self, reserve_step: bool) -> str | None:
        # While gathering evidence one step is held back, so there is always room for the
        # call that writes the answer.
        if self.steps >= self.limits.max_steps - (1 if reserve_step else 0):
            return "max_steps"
        if self.tokens >= self.limits.max_tokens:
            return "max_tokens"
        if self.cost_usd >= self.limits.max_cost_usd:
            return "max_cost_usd"
        return None

    def claim(self, *, reserve_step: bool = True) -> str | None:
        """Take one step if no limit forbids it; otherwise name the limit."""
        with self._lock:
            reason = self._blocked(reserve_step)
            if reason is None:
                self.steps += 1
            return reason

    def charge(self, usage: Usage, tool_cost: float = 0.0) -> None:
        with self._lock:
            self.tokens += usage.total_tokens
            self.cost_usd += usage.cost_usd + tool_cost


@dataclass
class RunContext:
    """Per-question settings, passed to the graph at invoke time."""

    limits: Limits
    budget: Budget = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.budget is None:
            self.budget = Budget(self.limits)


def _merge(left: dict | None, right: dict | None) -> dict:
    return {**(left or {}), **(right or {})}


def _first(left: str | None, right: str | None) -> str | None:
    """Keep the first limit that stopped a branch; later branches cannot overwrite it."""
    return left or right


class AgentState(TypedDict, total=False):
    question: str
    plan: Plan | None
    # Sub-questions to send to ``solve`` in the next wave, and how many waves have run.
    ready: list[str]
    wave: int
    synthesis: Synthesis | None
    # Written by parallel branches, so every key below has a reducer.
    results: Annotated[list[SubQuestionResult], operator.add]
    evidence: Annotated[dict[str, Evidence], _merge]
    findings: Annotated[dict[str, str], _merge]
    stopped_by: Annotated[str | None, _first]
    trace: Annotated[list[TraceStep], operator.add]
    warnings: Annotated[list[str], operator.add]
    usage: Annotated[Usage, operator.add]
    steps: Annotated[int, operator.add]
    model_calls: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    retries: Annotated[int, operator.add]
    tool_cost: Annotated[float, operator.add]


class SolveOutput(TypedDict, total=False):
    """What one ``solve`` branch hands back to the outer graph."""

    results: Annotated[list[SubQuestionResult], operator.add]
    evidence: Annotated[dict[str, Evidence], _merge]
    findings: Annotated[dict[str, str], _merge]
    stopped_by: Annotated[str | None, _first]
    trace: Annotated[list[TraceStep], operator.add]
    warnings: Annotated[list[str], operator.add]
    usage: Annotated[Usage, operator.add]
    steps: Annotated[int, operator.add]
    model_calls: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    retries: Annotated[int, operator.add]
    tool_cost: Annotated[float, operator.add]


class SolveState(SolveOutput, total=False):
    question: str
    sub: SubQuestion
    wave: int
    call: ToolCall | None
    attempts: list[Attempt]
    next: str


def initial_state(question: str) -> AgentState:
    return AgentState(
        question=question, plan=None, ready=[], wave=0, synthesis=None, results=[], evidence={},
        findings={}, stopped_by=None, trace=[], warnings=[], usage=Usage(), steps=0,
        model_calls=0, tool_calls=0, retries=0, tool_cost=0.0,
    )


def _same_call(a: ToolCall, b: ToolCall) -> bool:
    def norm(text: str | None) -> str:
        return " ".join((text or "").lower().split())

    if a.tool != b.tool:
        return False
    return norm(a.sql) == norm(b.sql) if a.tool == "database" else norm(a.query) == norm(b.query)


def _stopped(label: str) -> str:
    return f"Stopped by the {label} before this was answered."


def build_graph(model: AgentModel, tools: dict[str, Tool]) -> Any:
    """Compile the agent graph for a model and a set of tools."""

    def specs() -> dict[str, ToolSpec]:
        return {name: tool.spec() for name, tool in tools.items()}

    def fallback_tool(available: dict[str, ToolSpec]) -> str:
        usable = [name for name, spec in available.items() if spec.available]
        return "documents" if "documents" in usable else (usable[0] if usable else "documents")

    # --- one sub-question: the solve graph ----------------------------------------------

    def halt(state: SolveState, reason: str, detail: str = "", usage: Usage | None = None) -> dict[str, Any]:
        """Stop this branch: record why, and leave the sub-question unresolved or skipped."""
        sub = state["sub"]
        attempts = state.get("attempts") or []
        label = LIMIT_NAMES[reason]
        summary = f"Stopped by the {label}" + (f": {detail}" if detail else "")
        update: dict[str, Any] = {
            "results": [
                SubQuestionResult(
                    id=sub.id, text=sub.text, tool=sub.tool,
                    status="unresolved" if attempts else "skipped", attempts=len(attempts),
                    reason=_stopped(label),
                )
            ],
            "stopped_by": reason,
            "next": "done",
            "trace": [
                TraceStep(
                    node="limit", sub_question=sub.id, wave=state.get("wave"),
                    summary=f"{summary}. Answering from the evidence gathered so far.",
                    # A failed model call was still a call: it counts, with what it billed.
                    counted=usage is not None, usage=usage or Usage(),
                )
            ],
        }
        if usage is not None:
            update.update(usage=usage, steps=1, model_calls=1, warnings=[f"A model call failed: {detail}"])
        return update

    def failed(state: SolveState, budget: Budget, exc: AgentModelError) -> dict[str, Any]:
        budget.charge(exc.usage)
        return halt(state, "model_error", str(exc), exc.usage)

    def finish(state: SolveState, result: SubQuestionResult, step: TraceStep, **extra: Any) -> dict[str, Any]:
        return {"results": [result], "next": "done", "trace": [step], **extra}

    def route_node(state: SolveState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        sub, budget = state["sub"], runtime.context.budget
        # A stand-alone search needs no model call: the sub-question is the query.
        if sub.tool != "database" and not sub.depends_on:
            call = ToolCall(tool=sub.tool, query=sub.text, sql=None)
            return {
                "call": call,
                "attempts": [],
                "next": "retrieve",
                "trace": [
                    TraceStep(node="route", sub_question=sub.id, tool=sub.tool, query=call.query,
                              wave=state.get("wave"), summary=f"{sub.id} -> {sub.tool}: {sub.rationale}".strip())
                ],
            }

        if reason := budget.claim():
            return halt(state, reason)
        started = time.perf_counter()
        try:
            call, usage = model.formulate(
                state["question"], sub, specs()[sub.tool], state.get("findings") or {}, []
            )
        except AgentModelError as exc:
            return failed(state, budget, exc)
        budget.charge(usage)
        call = call.model_copy(update={"tool": sub.tool})
        return {
            "call": call,
            "attempts": [],
            "next": "retrieve",
            "usage": usage,
            "steps": 1,
            "model_calls": 1,
            "trace": [
                TraceStep(
                    node="route", sub_question=sub.id, tool=sub.tool, query=call.query, sql=call.sql,
                    wave=state.get("wave"), summary=f"{sub.id} -> {sub.tool}: {sub.rationale}".strip(),
                    counted=True, usage=usage, latency_s=time.perf_counter() - started,
                )
            ],
        }

    def retrieve_node(state: SolveState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        budget = runtime.context.budget
        if reason := budget.claim():
            return halt(state, reason)
        sub, call = state["sub"], state["call"]
        tool = tools[call.tool]
        started = time.perf_counter()
        error: str | None = None
        try:
            items = tool.run(call)
        except ToolError as exc:
            items, error = [], str(exc)
        budget.charge(Usage(), tool.cost_per_call)
        attempts = list(state.get("attempts") or []) + [
            Attempt(call=call, evidence_ids=[item.id for item in items], error=error)
        ]
        return {
            "evidence": {item.id: item for item in items},
            "attempts": attempts,
            "next": "grade",
            "steps": 1,
            "tool_calls": 1,
            "tool_cost": tool.cost_per_call,
            "trace": [
                TraceStep(
                    node="retrieve", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                    results=len(items), counted=True, latency_s=time.perf_counter() - started,
                    wave=state.get("wave"), summary=error or f"{len(items)} result(s) from {call.tool}",
                )
            ],
        }

    def grade_node(state: SolveState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        limits, budget = runtime.context.limits, runtime.context.budget
        sub = state["sub"]
        history = state["attempts"]
        attempt = history[-1]
        items = [state["evidence"][i] for i in attempt.evidence_ids]
        update: dict[str, Any] = {}
        started = time.perf_counter()
        if not items:
            # Nothing to judge, so no model call is spent on it.
            grade = Grade(verdict="weak", reason=attempt.error or "Nothing was retrieved.", missing=[], finding="", evidence_ids=[])
            usage, counted = Usage(), False
        else:
            if reason := budget.claim():
                return halt(state, reason)
            try:
                grade, usage = model.grade(sub, attempt.call, items)
            except AgentModelError as exc:
                return failed(state, budget, exc)
            budget.charge(usage)
            counted = True
            update.update(usage=usage, steps=1, model_calls=1)
            supporting = [i for i in grade.evidence_ids if i in attempt.evidence_ids]
            if grade.verdict == "sufficient" and not supporting:
                supporting = attempt.evidence_ids[:3]
            grade = grade.model_copy(update={"evidence_ids": supporting})

        history = history[:-1] + [attempt.model_copy(update={"grade": grade})]
        update["attempts"] = history
        step = TraceStep(
            node="grade", sub_question=sub.id, tool=attempt.call.tool, verdict=grade.verdict,
            summary=grade.reason, counted=counted, usage=usage, wave=state.get("wave"),
            latency_s=time.perf_counter() - started,
        )

        if grade.verdict == "sufficient":
            result = SubQuestionResult(
                id=sub.id, text=sub.text, tool=attempt.call.tool, status="answered",
                attempts=len(history), finding=grade.finding, evidence_ids=grade.evidence_ids,
            )
            return {**update, **finish(state, result, step, findings={sub.id: grade.finding})}
        if len(history) <= limits.max_retries:
            return {**update, "next": "rewrite", "trace": [step]}
        result = SubQuestionResult(
            id=sub.id, text=sub.text, tool=attempt.call.tool, status="unresolved",
            attempts=len(history),
            reason=f"Evidence stayed weak after {len(history)} attempt(s): {grade.reason}",
        )
        return {**update, **finish(state, result, step)}

    def rewrite_node(state: SolveState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        budget = runtime.context.budget
        if reason := budget.claim():
            return halt(state, reason)
        sub = state["sub"]
        history = state["attempts"]
        available = specs()
        started = time.perf_counter()
        last_tool = history[-1].call.tool
        # A retry may move to another source, so the model is shown the others it could use.
        others = [spec for name, spec in available.items() if name != last_tool and spec.available]
        try:
            call, usage = model.formulate(
                state["question"], sub, available[last_tool], state.get("findings") or {}, history, others
            )
        except AgentModelError as exc:
            return failed(state, budget, exc)
        budget.charge(usage)
        if call.tool not in available or not available[call.tool].available:
            call = call.model_copy(update={"tool": last_tool})
        update: dict[str, Any] = {"usage": usage, "steps": 1, "model_calls": 1}
        latency = time.perf_counter() - started

        if any(_same_call(call, earlier.call) for earlier in history):
            # The rewrite found nothing new to try: stop retrying rather than loop.
            reason_text = "The rewrite produced no new query to try."
            result = SubQuestionResult(
                id=sub.id, text=sub.text, tool=call.tool, status="unresolved",
                attempts=len(history), reason=f"{history[-1].grade.reason} {reason_text}",
            )
            step = TraceStep(
                node="rewrite", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                summary=reason_text, counted=True, usage=usage, latency_s=latency, wave=state.get("wave"),
            )
            return {**update, **finish(state, result, step)}

        return {
            **update,
            "call": call,
            "next": "retrieve",
            "retries": 1,
            "trace": [
                TraceStep(
                    node="rewrite", sub_question=sub.id, tool=call.tool, query=call.query, sql=call.sql,
                    summary=f"Retry {len(history)} of {runtime.context.limits.max_retries}: new query for {call.tool}",
                    counted=True, usage=usage, latency_s=latency, wave=state.get("wave"),
                )
            ],
        }

    def choose(state: SolveState) -> str:
        return END if state["next"] == "done" else state["next"]

    solve = StateGraph(SolveState, context_schema=RunContext, output_schema=SolveOutput)
    solve.add_node("route", route_node)
    solve.add_node("retrieve", retrieve_node)
    solve.add_node("grade", grade_node)
    solve.add_node("rewrite", rewrite_node)
    solve.add_edge(START, "route")
    solve.add_conditional_edges("route", choose, {"retrieve": "retrieve", END: END})
    solve.add_conditional_edges("retrieve", choose, {"grade": "grade", END: END})
    solve.add_conditional_edges("grade", choose, {"rewrite": "rewrite", END: END})
    solve.add_conditional_edges("rewrite", choose, {"retrieve": "retrieve", END: END})
    solve_graph = solve.compile()

    # --- the question: plan, schedule waves, synthesize ---------------------------------

    def plan_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        limits, budget = runtime.context.limits, runtime.context.budget
        if reason := budget.claim():
            return {
                "stopped_by": reason,
                "trace": [TraceStep(node="limit", summary=f"Stopped by the {LIMIT_NAMES[reason]} before planning.")],
            }
        available = specs()
        started = time.perf_counter()
        try:
            plan, usage = model.plan(state["question"], list(available.values()), limits.max_sub_questions)
        except AgentModelError as exc:
            budget.charge(exc.usage)
            return {
                "stopped_by": "model_error",
                "usage": exc.usage,
                "steps": 1,
                "model_calls": 1,
                "warnings": [f"A model call failed: {exc}"],
                "trace": [TraceStep(node="limit", summary=f"Stopped by the model failure: {exc}.",
                                    counted=True, usage=exc.usage)],
            }
        budget.charge(usage)

        notes: list[str] = []
        subs: list[SubQuestion] = []
        for sub in plan.sub_questions[: limits.max_sub_questions]:
            tool = sub.tool
            if tool not in available or not available[tool].available:
                reason = available[tool].unavailable_reason if tool in available else "not configured"
                tool = fallback_tool(available)
                notes.append(f"{sub.id} was planned for {sub.tool}, which is unavailable ({reason}); using {tool}.")
            # Only earlier sub-questions can be depended on, so the plan has no cycles.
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

    def schedule_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        """Pick the next wave: every sub-question whose dependencies are answered."""
        plan = state.get("plan")
        if plan is None:
            return {"ready": []}
        status = {result.id: result.status for result in state["results"]}
        pending = [sub for sub in plan.sub_questions if sub.id not in status]
        new_results: list[SubQuestionResult] = []
        trace: list[TraceStep] = []

        if state.get("stopped_by"):
            label = LIMIT_NAMES[state["stopped_by"]]
            for sub in pending:
                new_results.append(
                    SubQuestionResult(id=sub.id, text=sub.text, tool=sub.tool, status="skipped", reason=_stopped(label))
                )
            return {"ready": [], "results": new_results}

        # Skip whatever depends on a sub-question that found nothing, until nothing changes:
        # skipping one can block another further down the plan.
        changed = True
        while changed:
            changed = False
            for sub in list(pending):
                failed_deps = [d for d in sub.depends_on if status.get(d) in ("unresolved", "skipped")]
                if failed_deps:
                    reason = f"It depends on {', '.join(failed_deps)}, which found nothing."
                    new_results.append(
                        SubQuestionResult(id=sub.id, text=sub.text, tool=sub.tool, status="skipped", reason=reason)
                    )
                    trace.append(
                        TraceStep(node="route", sub_question=sub.id, tool=sub.tool, summary=f"Skipped {sub.id}: {reason}")
                    )
                    status[sub.id] = "skipped"
                    pending.remove(sub)
                    changed = True

        ready = [sub.id for sub in pending if all(status.get(d) == "answered" for d in sub.depends_on)]
        ready = ready[: runtime.context.limits.max_parallel]
        update: dict[str, Any] = {"ready": ready, "results": new_results, "trace": trace}
        if ready:
            update["wave"] = state.get("wave", 0) + 1
        return update

    def dispatch(state: AgentState) -> list[Send] | str:
        if not state.get("ready"):
            return "synthesize"
        by_id = {sub.id: sub for sub in state["plan"].sub_questions}
        return [
            Send("solve", {
                "question": state["question"], "sub": by_id[sub_id],
                "findings": state.get("findings") or {}, "wave": state["wave"],
            })
            for sub_id in state["ready"]
        ]

    def synthesize_node(state: AgentState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        order = {sub.id: n for n, sub in enumerate(state["plan"].sub_questions)} if state.get("plan") else {}
        results = sorted(state["results"], key=lambda r: order.get(r.id, len(order)))
        if not any(result.status == "answered" for result in results):
            return {
                "synthesis": Synthesis(abstained=True),
                "trace": [TraceStep(node="synthesize", summary="No sub-question found sufficient evidence: abstaining.")],
            }

        budget = runtime.context.budget
        started = time.perf_counter()
        reason = "model_error" if state.get("stopped_by") == "model_error" else budget.claim(reserve_step=False)
        error: str | None = None
        if reason is None:
            try:
                synthesis, usage = model.synthesize(state["question"], results, state["evidence"])
            except AgentModelError as exc:
                error, usage = str(exc), exc.usage
                budget.charge(usage)
            else:
                budget.charge(usage)
                return {
                    "synthesis": synthesis,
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
            "usage": usage,
            "warnings": [f"The answer quotes the evidence verbatim instead of summarizing it, because {why}."],
            "trace": [
                TraceStep(node="synthesize", summary=f"Quoted the evidence verbatim: {why}.", usage=usage,
                          counted=error is not None)
            ],
        }
        if error is not None:
            update.update(steps=1, model_calls=1)
        return update

    builder = StateGraph(AgentState, context_schema=RunContext)
    builder.add_node("plan", plan_node)
    builder.add_node("schedule", schedule_node)
    builder.add_node("solve", solve_graph)
    builder.add_node("synthesize", synthesize_node)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "schedule")
    builder.add_conditional_edges("schedule", dispatch, ["solve", "synthesize"])
    builder.add_edge("solve", "schedule")
    builder.add_edge("synthesize", END)
    return builder.compile()

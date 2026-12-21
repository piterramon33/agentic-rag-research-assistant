"""Compare the agent with the single-pass baseline on a set of questions with known answers.

Three systems answer every question:

* ``single_pass``: retrieve once, generate once (the baseline);
* ``agent``: the agent loop on every question;
* ``gated``: the complexity gate decides per question, which is how the assistant runs.

Grading is by string match, which is cheap, repeatable and strict in one direction only:
an answer is correct when it is not an abstention, contains every expected fact, contains
no forbidden one and cites every required kind of source. For a question the sources cannot
answer, the only correct response is to abstain. String matching cannot tell a well-reasoned
answer from one that merely contains the right words, so read the per-question rows, not
just the totals.
"""

from __future__ import annotations

import json
import re
import statistics
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .agent.models import Limits, Mode, ResearchAnswer, ToolName
from .agent.runner import ResearchAgent

DEFAULT_QUESTIONS = Path("data") / "eval" / "questions.json"
SYSTEMS: dict[str, Mode] = {"single_pass": "baseline", "agent": "agent", "gated": "auto"}
MULTI_HOP_PREFIX = "multi_hop"


class EvalQuestion(BaseModel):
    id: str
    category: str
    # "dev": written alongside the offline rules. "held_out": written afterwards and never
    # used to change them, so only these say how the rules generalize.
    split: Literal["dev", "held_out"] = "dev"
    question: str
    # Every group must be satisfied; a group is satisfied by any one of its alternatives.
    expect: list[list[str]] = Field(default_factory=list)
    # Strings a correct answer must not contain.
    forbid: list[str] = Field(default_factory=list)
    # Kinds of source the answer must cite.
    sources: list[ToolName] = Field(default_factory=list)
    # True when the sources cannot answer the question: the correct response is to abstain.
    abstain: bool = False
    note: str = ""


class Row(BaseModel):
    question_id: str
    category: str
    split: str = "dev"
    system: str
    correct: bool
    reason: str
    path: str
    abstained: bool
    steps: int
    retries: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    stopped_by: str | None = None
    # A model call failed (quota, rate limit, outage) and the answer was degraded by it.
    model_error: bool = False
    # The answer as given and the kinds of source it cited, so it can be graded again
    # without asking again.
    answer: str = ""
    cited_kinds: list[str] = Field(default_factory=list)


class Summary(BaseModel):
    system: str
    questions: int
    accuracy: float
    multi_hop_accuracy: float | None
    by_category: dict[str, str]
    by_split: dict[str, str]
    steps_per_question: float
    retries: int
    agent_share: float
    tokens_per_question: float
    cost_per_question: float
    latency_mean_ms: float
    latency_max_ms: float


class Comparison(BaseModel):
    agent_model: str
    generator: str
    # "lexical" (BM25 only) or "hybrid" with the embedding model's name.
    retrieval: str = "lexical"
    questions: int
    summaries: list[Summary]
    rows: list[Row]
    notes: list[str] = Field(default_factory=list)


def load_questions(path: Path = DEFAULT_QUESTIONS) -> list[EvalQuestion]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalQuestion.model_validate(item) for item in raw["questions"]]


def _contains(text: str, fact: str) -> bool:
    """Case-insensitive match that does not fire inside a longer word or number."""
    pattern = r"(?<![A-Za-z0-9])" + re.escape(fact.lower()) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text) is not None


def grade(question: EvalQuestion, answer: ResearchAnswer) -> tuple[bool, str]:
    """Whether the answer is correct, and why not when it is not."""
    if question.abstain:
        if answer.abstained:
            return True, "abstained, as it should"
        return False, "answered a question the sources cannot answer"
    if answer.abstained:
        return False, "abstained"
    text = " ".join(answer.text().lower().split())
    for group in question.expect:
        if not any(_contains(text, fact) for fact in group):
            return False, f"missing: {group[0]}"
    for fact in question.forbid:
        if _contains(text, fact):
            return False, f"should not mention: {fact}"
    cited = {citation.kind for citation in answer.citations}
    for kind in question.sources:
        if kind not in cited:
            return False, f"no citation from: {kind}"
    return True, "all expected facts present"


def _share(rows: list[Row]) -> str:
    return f"{sum(r.correct for r in rows)}/{len(rows)}"


def _summarize(system: str, rows: list[Row]) -> Summary:
    categories: dict[str, list[Row]] = {}
    splits: dict[str, list[Row]] = {}
    for row in rows:
        categories.setdefault(row.category, []).append(row)
        splits.setdefault(row.split, []).append(row)
    multi_hop = [r for r in rows if r.category.startswith(MULTI_HOP_PREFIX)]
    latencies = [r.latency_s * 1000 for r in rows]
    return Summary(
        system=system,
        questions=len(rows),
        accuracy=sum(r.correct for r in rows) / len(rows),
        multi_hop_accuracy=sum(r.correct for r in multi_hop) / len(multi_hop) if multi_hop else None,
        by_category={name: _share(items) for name, items in categories.items()},
        by_split={name: _share(items) for name, items in splits.items()},
        steps_per_question=statistics.fmean(r.steps for r in rows),
        retries=sum(r.retries for r in rows),
        agent_share=sum(r.path == "agent" for r in rows) / len(rows),
        tokens_per_question=statistics.fmean(r.input_tokens + r.output_tokens for r in rows),
        cost_per_question=statistics.fmean(r.cost_usd for r in rows),
        latency_mean_ms=statistics.fmean(latencies),
        latency_max_ms=max(latencies),
    )


def run_comparison(
    agent: ResearchAgent,
    questions: list[EvalQuestion],
    *,
    limits: Limits | None = None,
    systems: dict[str, Mode] | None = None,
) -> Comparison:
    systems = systems or SYSTEMS
    # One throwaway question first, so one-time start-up cost is not charged to a system.
    # It is skipped when a model is billed per call.
    if questions and agent.model.name == "heuristic":
        agent.ask(questions[0].question, mode="agent", limits=limits)

    rows: list[Row] = []
    by_mode = {mode: system for system, mode in systems.items()}
    for system, mode in systems.items():
        for question in questions:
            if mode == "auto" and {"baseline", "agent"} <= by_mode.keys():
                # The gated system answers exactly as the path the gate picks would, so reuse
                # that answer instead of paying for it twice. The gate itself is free.
                chosen = by_mode["agent" if agent.gate(question.question).use_agent else "baseline"]
                source = next(r for r in rows if r.system == chosen and r.question_id == question.id)
                rows.append(source.model_copy(update={"system": system}))
                continue
            answer = agent.ask(question.question, mode=mode, limits=limits)
            correct, reason = grade(question, answer)
            m = answer.metrics
            rows.append(
                Row(
                    question_id=question.id, category=question.category, split=question.split,
                    system=system,
                    correct=correct, reason=reason, path=answer.path, abstained=answer.abstained,
                    steps=m.steps, retries=m.retries, input_tokens=m.input_tokens,
                    output_tokens=m.output_tokens, cost_usd=m.cost_usd, latency_s=m.latency_s,
                    stopped_by=m.stopped_by,
                    model_error=m.stopped_by == "model_error" or any(
                        "model call failed" in w or "verbatim excerpts instead" in w for w in answer.warnings
                    ),
                    answer=answer.text(),
                    cited_kinds=sorted({c.kind for c in answer.citations}),
                )
            )

    notes: list[str] = []
    # Gated rows are copies, so count each failed call once.
    failed = [r for r in rows if r.model_error and systems[r.system] != "auto"]
    if failed:
        notes.append(
            f"{len(failed)} answer(s) were degraded by a failed model call (quota, rate limit or "
            f"outage): {', '.join(f'{r.question_id} ({r.system})' for r in failed)}. They are graded "
            "as given, so they count against the system that made them."
        )
    if "auto" in systems.values() and {"baseline", "agent"} <= by_mode.keys():
        notes.append(
            "The gated rows reuse the single-pass or agent answer the gate chose for each question; "
            "they were not asked a second time."
        )
    if agent.model.name == "heuristic":
        notes.append(
            "The agent ran on the offline heuristic model, not a language model. These numbers "
            "show that the loop works and what it adds structurally; they do not predict what "
            "Claude would score. Tokens and cost are zero because no model was called."
        )
    if agent.rag.generator.name == "extractive":
        notes.append(
            "The single-pass baseline used the extractive generator (verbatim sentences), not a "
            "language model."
        )
    for spec in agent.specs():
        if not spec.available:
            notes.append(f"The {spec.name} source was unavailable for this run: {spec.unavailable_reason}")
    if "web" not in agent.tools:
        notes.append("Web search was not part of this run.")
    notes.append(
        f"{len(questions)} questions over a small synthetic corpus: treat the percentages as a "
        "smoke test, not a benchmark."
    )
    dense = agent.rag.retriever.dense
    return Comparison(
        agent_model=agent.model.name,
        generator=agent.rag.generator.name,
        retrieval=f"hybrid ({dense.embedder.name})" if dense is not None else "lexical",
        questions=len(questions),
        summaries=[_summarize(s, [r for r in rows if r.system == s]) for s in systems],
        rows=rows,
        notes=notes,
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def to_markdown(report: Comparison) -> str:
    """The comparison as Markdown tables: totals, per category, then every question."""
    lines = [
        f"Agent model: **{report.agent_model}**. Baseline generator: **{report.generator}**. "
        f"Document retrieval: **{report.retrieval}**. "
        f"Questions: **{report.questions}**.",
        "",
        "| System | Accuracy | Multi-hop accuracy | Steps / question | Retrieval retries | "
        "Sent to agent | Tokens / question | Cost / question | Latency mean (max) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in report.summaries:
        lines.append(
            f"| {s.system} | {_percent(s.accuracy)} | {_percent(s.multi_hop_accuracy)} | "
            f"{s.steps_per_question:.1f} | {s.retries} | {_percent(s.agent_share)} | "
            f"{s.tokens_per_question:.0f} | ${s.cost_per_question:.4f} | "
            f"{s.latency_mean_ms:.0f} ms ({s.latency_max_ms:.0f} ms) |"
        )

    baseline = next((s for s in report.summaries if s.system == "single_pass"), None)
    if baseline:
        lines += ["", "Extra cost of each system over the single-pass baseline:", ""]
        for s in report.summaries:
            if s.system == "single_pass":
                continue
            cost = (
                f"{s.cost_per_question / baseline.cost_per_question:.1f}x the cost"
                if baseline.cost_per_question > 0
                else f"${s.cost_per_question - baseline.cost_per_question:.4f} more per question"
            )
            if s.tokens_per_question == 0 and baseline.tokens_per_question == 0:
                # No model ran, so latency is local compute in the low milliseconds. A ratio
                # over a baseline that small swings from run to run and would mean nothing.
                latency = (
                    f"{s.latency_mean_ms:.0f} ms against {baseline.latency_mean_ms:.0f} ms per "
                    "question (local compute only: no model was called)"
                )
            else:
                latency = f"{s.latency_mean_ms / baseline.latency_mean_ms:.1f}x the latency"
            lines.append(
                f"- **{s.system}**: {s.steps_per_question / baseline.steps_per_question:.1f}x the steps, "
                f"{latency}, {cost}."
            )

    splits = list(dict.fromkeys(row.split for row in report.rows))
    if len(splits) > 1:
        lines += ["", "Correct answers by split (held_out questions were never used to tune "
                  "the offline rules):", ""]
        lines.append("| Split | " + " | ".join(s.system for s in report.summaries) + " |")
        lines.append("|---|" + "---|" * len(report.summaries))
        for split in splits:
            cells = " | ".join(s.by_split.get(split, "-") for s in report.summaries)
            lines.append(f"| {split} | {cells} |")

    categories = list(dict.fromkeys(row.category for row in report.rows))
    lines += ["", "Correct answers by category:", ""]
    lines.append("| Category | " + " | ".join(s.system for s in report.summaries) + " |")
    lines.append("|---|" + "---|" * len(report.summaries))
    for category in categories:
        cells = " | ".join(s.by_category.get(category, "-") for s in report.summaries)
        lines.append(f"| {category} | {cells} |")

    lines += [
        "", "Every question:", "",
        "| Question | Split | System | Result | Path | Steps | Retries | Why |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report.rows:
        mark = "correct" if row.correct else "WRONG"
        lines.append(
            f"| {row.question_id} | {row.split} | {row.system} | {mark} | {row.path} | {row.steps} | "
            f"{row.retries} | {row.reason} |"
        )
    if report.notes:
        lines += ["", "Read these before quoting any number:", ""] + [f"- {note}" for note in report.notes]
    return "\n".join(lines)

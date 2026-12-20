"""Data models for the agent: its plan, tool calls, evidence, grades, trace and answer.

``Plan``, ``ToolCall`` and ``Grade`` double as the structured-output schemas the language
model must fill, so every field on them is required and none has a default.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from ..models import DISCLAIMER, Statement
from ..usage import Usage

ToolName = Literal["documents", "web", "database"]
Mode = Literal["auto", "agent", "baseline"]


# --- What the model produces -------------------------------------------------------------


class SubQuestion(BaseModel):
    """One thing to look up, in one source."""

    id: str
    text: str
    tool: ToolName
    # Ids of earlier sub-questions whose answers this one needs before it can be asked.
    depends_on: list[str]
    rationale: str


class Plan(BaseModel):
    reasoning: str
    sub_questions: list[SubQuestion]


class ToolCall(BaseModel):
    """A concrete call to one source."""

    tool: ToolName
    # Search string for documents and web; a plain-language description for the database.
    query: str
    # The SELECT statement to run. Only used, and required, when the tool is the database.
    sql: str | None


class Grade(BaseModel):
    """The grader's verdict on whether retrieved evidence answers a sub-question."""

    verdict: Literal["sufficient", "weak"]
    reason: str
    # What a better search would need to find. Empty when the evidence is sufficient.
    missing: list[str]
    # The answer to the sub-question, stated only from the evidence. Empty when weak.
    finding: str
    # Ids of the evidence items that support the finding.
    evidence_ids: list[str]


# --- What the tools return ---------------------------------------------------------------


class Evidence(BaseModel):
    """One retrieved item: a document passage, a web result or a database row."""

    id: str
    kind: ToolName
    title: str
    text: str
    # Section heading, URL or SQL statement: where a reader can check the item.
    locator: str | None = None
    url: str | None = None
    # Retrieval score in [0, 1]: question coverage for documents, the search engine's
    # relevance for web results, 1.0 for database rows.
    score: float = 0.0
    synthetic: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolSpec(BaseModel):
    """What the planner is told about a source."""

    name: ToolName
    description: str
    available: bool = True
    unavailable_reason: str | None = None
    # Database only: the tables and columns a query may use.
    db_schema: str | None = None
    # Vocabulary that signals a question belongs to this source (used by the offline planner
    # and the complexity gate).
    keywords: list[str] = Field(default_factory=list)
    # Known values per "table.column", e.g. the drug names the database holds.
    entities: dict[str, list[str]] = Field(default_factory=dict)


class Attempt(BaseModel):
    """One retrieval attempt for a sub-question."""

    call: ToolCall
    evidence_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    grade: Grade | None = None


class DraftStatement(BaseModel):
    """A piece of answer text and the evidence items that support it."""

    text: str
    evidence_ids: list[str] = Field(default_factory=list)
    quotes: dict[str, list[str]] = Field(default_factory=dict)


class Synthesis(BaseModel):
    statements: list[DraftStatement] = Field(default_factory=list)
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)


# --- Limits ------------------------------------------------------------------------------


class Limits(BaseModel):
    """Hard ceilings for one question.

    A step is one model call or one tool call. Limits are checked before every call, so a
    run can overshoot the token or cost ceiling by at most one call per sub-question being
    worked on at the time (one call, when they run one at a time).
    """

    max_steps: int = Field(default=20, ge=1)
    max_tokens: int = Field(default=80_000, ge=1)
    max_cost_usd: float = Field(default=0.50, gt=0)
    # Extra retrieval attempts allowed per sub-question after the first.
    max_retries: int = Field(default=2, ge=0)
    max_sub_questions: int = Field(default=4, ge=1)
    # Independent sub-questions worked on at the same time. 1 runs them one after another.
    max_parallel: int = Field(default=4, ge=1)


# --- What the caller gets back -----------------------------------------------------------


class TraceStep(BaseModel):
    """One entry in the agent's trace."""

    node: Literal["gate", "plan", "route", "retrieve", "grade", "rewrite", "synthesize", "limit"]
    summary: str
    sub_question: str | None = None
    tool: str | None = None
    query: str | None = None
    sql: str | None = None
    results: int | None = None
    verdict: str | None = None
    # Whether this entry counted against the step limit (model and tool calls do).
    counted: bool = False
    usage: Usage = Field(default_factory=Usage)
    latency_s: float = 0.0
    # Which wave of sub-questions this step belongs to. Steps of one wave ran in parallel.
    wave: int | None = None


class SubQuestionResult(BaseModel):
    id: str
    text: str
    tool: str
    status: Literal["answered", "unresolved", "skipped"]
    attempts: int = 0
    finding: str = ""
    reason: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class GateDecision(BaseModel):
    """Why a question was sent to the agent or answered in a single pass."""

    use_agent: bool
    reasons: list[str] = Field(default_factory=list)


class EvidenceCitation(BaseModel):
    number: int
    evidence_id: str
    kind: ToolName
    title: str
    locator: str | None = None
    url: str | None = None
    synthetic: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    quotes: list[str] = Field(default_factory=list)


class Metrics(BaseModel):
    # Model calls plus tool calls: the number the step limit counts.
    steps: int = 0
    model_calls: int = 0
    tool_calls: int = 0
    # Retrieval attempts beyond the first, summed over sub-questions.
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    # "max_steps", "max_tokens", "max_cost_usd" or "model_error" when the run was cut short.
    stopped_by: str | None = None
    price_assumed: bool = False


class ResearchAnswer(BaseModel):
    question: str
    disclaimer: str = DISCLAIMER
    # Which path produced the answer: the agent loop or one retrieve-then-generate pass.
    path: Literal["agent", "single_pass"]
    # "claude" or "heuristic" for the agent; the generator name for a single pass.
    model: str
    statements: list[Statement] = Field(default_factory=list)
    citations: list[EvidenceCitation] = Field(default_factory=list)
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)
    gate: GateDecision | None = None
    plan: Plan | None = None
    sub_questions: list[SubQuestionResult] = Field(default_factory=list)
    trace: list[TraceStep] = Field(default_factory=list)
    metrics: Metrics = Field(default_factory=Metrics)

    def text(self) -> str:
        """The answer as prose with [n] citation markers."""
        parts: list[str] = []
        for statement in self.statements:
            body = statement.text.rstrip()
            trailing = statement.text[len(body):]
            markers = "".join(f"[{n}]" for n in statement.citations)
            parts.append(f"{body} {markers}{trailing}" if markers else statement.text)
        return "".join(parts).strip()

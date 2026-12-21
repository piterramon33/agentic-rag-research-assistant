"""Gemini as the agent's planner, query writer, grader and writer.

The prompts for planning, query writing and grading are the ones Claude gets
(``PromptedAgentModel``). Only the transport and the way citations come back differ: see
``agentrag.gemini``.
"""

from __future__ import annotations

import os

from ..gemini import CITATION_RULES, ChatError, GeminiChat, Output, WrittenAnswer, check_citations
from ..usage import Usage
from .claude import (
    SYNTHESIS_SYSTEM, AgentModelError, PromptedAgentModel, _evidence_context, cited_evidence,
    describe_results,
)
from .models import DraftStatement, Evidence, Grade, SubQuestion, SubQuestionResult, Synthesis, ToolCall


class GeminiAgentModel(PromptedAgentModel):
    name = "gemini"

    def __init__(
        self,
        chat: GeminiChat | None = None,
        *,
        plan_effort: str | None = None,
        step_effort: str | None = None,
        answer_effort: str | None = None,
        max_evidence: int = 12,
    ) -> None:
        try:
            self.chat = chat or GeminiChat()
        except ChatError as exc:
            raise AgentModelError(str(exc)) from exc
        self.plan_effort = plan_effort or os.environ.get("AGENTRAG_PLAN_EFFORT", "medium")
        self.step_effort = step_effort or os.environ.get("AGENTRAG_STEP_EFFORT", "low")
        self.answer_effort = answer_effort or os.environ.get("AGENTRAG_GEMINI_EFFORT", "medium")
        self.max_evidence = max_evidence

    def _structured(self, system: str, user: str, output: type[Output], effort: str) -> tuple[Output, Usage]:
        try:
            parsed, counts = self.chat.structured(system, user, output, effort)
        except ChatError as exc:
            # A call that never reached the model still counts as one attempted call.
            raise AgentModelError(str(exc), Usage.from_counts(self.chat.model, exc.counts)) from exc
        return parsed, Usage.from_counts(self.chat.model, counts)

    def grade(
        self, sub_question: SubQuestion, call: ToolCall, evidence: list[Evidence]
    ) -> tuple[Grade, Usage]:
        # Short ids: a model copies "e2" more reliably than a file name or a query hash.
        real = {f"e{n}": item.id for n, item in enumerate(evidence, start=1)}
        renamed = [item.model_copy(update={"id": key}) for key, item in zip(real, evidence)]
        verdict, usage = super().grade(sub_question, call, renamed)
        ids = [real[i] for i in verdict.evidence_ids if i in real]
        return verdict.model_copy(update={"evidence_ids": ids}), usage

    def synthesize(
        self, question: str, results: list[SubQuestionResult], evidence: dict[str, Evidence]
    ) -> tuple[Synthesis, Usage]:
        items = {
            f"e{n}": item
            for n, item in enumerate(cited_evidence(results, evidence, self.max_evidence), start=1)
        }
        blocks = "\n\n".join(
            f'<evidence id="{key}" title="{item.title}" context="{_evidence_context(item)}">\n{item.text}\n</evidence>'
            for key, item in items.items()
        )
        answer, usage = self._structured(
            SYNTHESIS_SYSTEM + CITATION_RULES,
            f"{blocks}\n\nQuestion: {question}\n\nSub-questions and what each found:\n{describe_results(results)}",
            WrittenAnswer,
            self.answer_effort,
        )
        warnings: list[str] = []
        sources = {key: item.text for key, item in items.items()}
        statements = []
        for written in answer.statements:
            ids, quotes = check_citations(written, sources, warnings)
            statements.append(
                DraftStatement(
                    text=written.text.strip() + "\n",
                    evidence_ids=[items[i].id for i in ids],
                    quotes={items[i].id: q for i, q in quotes.items()},
                )
            )
        return Synthesis(statements=statements, abstained=answer.insufficient, warnings=warnings), usage

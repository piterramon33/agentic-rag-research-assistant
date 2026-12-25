"""The model-based grader, against a fake OpenAI-style client."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from agentrag.compare import EvalQuestion, Row  # noqa: E402
from agentrag.gemini import GeminiChat  # noqa: E402
from agentrag.judge import agreement, judge_rows, reference  # noqa: E402


class FakeJudge:
    def __init__(self, verdicts):
        self.verdicts, self.calls = verdicts, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        user = kwargs["messages"][1]["content"]
        correct = next(v for marker, v in self.verdicts.items() if marker in user)
        message = SimpleNamespace(content=json.dumps({"correct": correct, "reason": "checked"}))
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15, prompt_tokens_details=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)


def row(qid, system, correct, answer, kinds=("documents",)):
    return Row(question_id=qid, category="c", system=system, correct=correct, reason="r", path="agent",
               abstained=False, steps=1, retries=0, input_tokens=0, output_tokens=0, cost_usd=0.0,
               latency_s=0.0, answer=answer, cited_kinds=list(kinds))


QUESTIONS = [
    EvalQuestion(id="v", category="c", question="BP goal over 80?", expect=[["individualize"]], sources=["documents"]),
    EvalQuestion(id="d", category="c", question="Cost of the drug?", expect=[["0.03"]], sources=["documents", "database"]),
    EvalQuestion(id="o", category="c", question="Malaria?", abstain=True),
]


def test_reference_lists_facts_alternatives_and_abstention():
    assert "individualize" in reference(QUESTIONS[0])
    assert "cannot answer" in reference(QUESTIONS[2])
    assert "OR" in reference(EvalQuestion(id="x", category="c", question="q", expect=[["a", "b"]]))


def test_judge_reads_meaning_but_still_checks_cited_sources():
    client = FakeJudge({"individualized": True, "0.03": True, "do not cover": True})
    rows = [
        row("v", "agent", False, "The target should be individualized."),
        row("v", "gated", False, "The target should be individualized."),  # same answer: no second call
        row("d", "agent", True, "Metformin costs $0.03.", kinds=("documents",)),  # no database citation
        row("o", "agent", True, "The sources do not cover malaria.", kinds=()),
        row("d", "single_pass", False, ""),  # no answer text saved: skipped
    ]
    results = judge_rows(rows, QUESTIONS, GeminiChat(client, model="gemini-3.5-flash-lite"))

    assert len(client.calls) == 3 and len(results) == 4
    by = {(r["question_id"], r["system"]): r for r in results}
    assert by[("v", "agent")]["judge_correct"] and not by[("v", "agent")]["string_correct"]
    assert by[("v", "gated")]["judge_correct"]
    assert not by[("d", "agent")]["judge_correct"]  # meaning right, but the database was not cited
    assert by[("o", "agent")]["judge_correct"]

    summary = agreement(results)
    assert summary["graded"] == 4 and summary["agree"] == 1
    assert [r["question_id"] for r in summary["judge_only_correct"]] == ["v", "v"]
    assert [r["question_id"] for r in summary["string_only_correct"]] == ["d"]

"""Gemini as the agent's model and the baseline's writer, against a fake OpenAI-style client."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("openai")

from agentrag import SinglePassRAG  # noqa: E402
from agentrag.agent import AgentModelError, DatabaseTool, ResearchAgent, create_sample_database  # noqa: E402
from agentrag.agent.gemini import GeminiAgentModel  # noqa: E402
from agentrag.gemini import ChatError, GeminiChat, GeminiGenerator, token_counts  # noqa: E402
from agentrag.retrieval import HybridRetriever  # noqa: E402

BRIDGE = "Is the first-line vasopressor for septic shock on the hospital formulary, and what does a vial cost?"


def usage(prompt=1000, completion=100, total=None, cached=0):
    return SimpleNamespace(
        prompt_tokens=prompt, completion_tokens=completion,
        total_tokens=total if total is not None else prompt + completion,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
    )


class FakeOpenAI:
    """Mimics ``client.chat.completions.create``; replies by the schema that was asked for."""

    def __init__(self, replies, finish_reason="stop"):
        self.replies, self.finish_reason, self.calls = replies, finish_reason, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        name = kwargs["response_format"]["json_schema"]["name"]
        reply = self.replies[name]
        content = reply(kwargs) if callable(reply) else reply
        message = SimpleNamespace(content=json.dumps(content))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
            usage=usage(total=1300),  # 200 thinking tokens left out of completion_tokens
            model="gemini-3.5-flash-lite",
        )


def evidence_ids(kwargs):
    return [line.split('"')[1] for line in kwargs["messages"][1]["content"].splitlines() if line.startswith("<evidence id=")]


def test_thinking_tokens_count_as_output_and_cache_reads_are_split_out():
    counts = token_counts(usage(prompt=1000, completion=100, total=1300, cached=400))
    assert counts == {"input_tokens": 600, "cache_read_input_tokens": 400, "output_tokens": 300}


def test_gemini_needs_its_own_key_and_never_falls_back_to_openai(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-placeholder")
    with pytest.raises(ChatError, match="GEMINI_API_KEY"):
        GeminiChat()


def test_gemini_agent_runs_the_loop_with_checked_citations(rag, tmp_path):
    database = DatabaseTool(create_sample_database(tmp_path / "formulary.sqlite"))
    plan = {"reasoning": "Name the drug, then look it up.", "sub_questions": [
        {"id": "q1", "text": "Which vasopressor is first-line in septic shock?", "tool": "documents",
         "depends_on": [], "rationale": "protocol"},
        {"id": "q2", "text": "Formulary status and unit cost of the drug found in q1", "tool": "database",
         "depends_on": ["q1"], "rationale": "formulary"},
    ]}
    sql = "SELECT generic_name, formulary_status, unit_cost_usd FROM formulary WHERE generic_name = 'norepinephrine'"

    def grade(kwargs):
        ids = evidence_ids(kwargs)
        return {"verdict": "sufficient", "reason": "States it.", "missing": [],
                "finding": "Norepinephrine; formulary; 6.40.", "evidence_ids": ids[:1]}

    def answer(kwargs):
        first, second = evidence_ids(kwargs)[:2]
        return {"insufficient": False, "statements": [
            {"text": "Norepinephrine is the first-line vasopressor.", "evidence_ids": [first],
             "quotes": ["Norepinephrine is the first-line vasopressor."]},
            {"text": "It is on the formulary at $6.40 a vial.", "evidence_ids": [second, "e99"],
             "quotes": ["unit cost usd: 6.40", "a quote that is not in the source"]},
        ]}

    client = FakeOpenAI({"Plan": plan, "ToolCall": {"tool": "database", "query": "cost", "sql": sql},
                         "Grade": grade, "WrittenAnswer": answer})
    model = GeminiAgentModel(GeminiChat(client))
    result = ResearchAgent(rag, model, database=database).research(BRIDGE)

    assert result.model == "gemini" and not result.abstained
    assert result.text() == ("Norepinephrine is the first-line vasopressor. [1]\n"
                             "It is on the formulary at $6.40 a vial. [2]")
    assert [c.kind for c in result.citations] == ["documents", "database"]
    assert result.citations[0].quotes == ["Norepinephrine is the first-line vasopressor."]
    assert result.citations[1].quotes == ["unit cost usd: 6.40"]
    assert any("not supplied" in w for w in result.warnings)
    assert any("does not appear word for word" in w for w in result.warnings)
    # plan, grade, write SQL, grade, write: five calls, each 1000 in / 300 out (thinking included).
    m = result.metrics
    assert (m.model_calls, m.input_tokens, m.output_tokens) == (5, 5000, 1500)
    assert m.cost_usd == pytest.approx(5 * (1000 * 0.30 + 300 * 2.50) / 1_000_000)
    assert not m.price_assumed
    assert all(call["model"] == "gemini-3.5-flash-lite" for call in client.calls)
    assert [call["reasoning_effort"] for call in client.calls] == ["medium", "low", "low", "low", "medium"]


def test_cut_off_or_blocked_replies_are_model_errors_that_still_count_tokens():
    model = GeminiAgentModel(GeminiChat(FakeOpenAI({"Plan": {}}, finish_reason="length")))
    with pytest.raises(AgentModelError, match="cut off") as caught:
        model.plan("question", [], 3)
    assert caught.value.usage.output_tokens == 300

    blocked = GeminiAgentModel(GeminiChat(FakeOpenAI({"Plan": {}}, finish_reason="content_filter")))
    with pytest.raises(AgentModelError, match="declined"):
        blocked.plan("question", [], 3)

    malformed = GeminiAgentModel(GeminiChat(FakeOpenAI({"Plan": {"wrong": True}})))
    with pytest.raises(AgentModelError, match="expected format"):
        malformed.plan("question", [], 3)


def test_gemini_baseline_writes_cited_answers(index):
    question = "Which vasopressor is first-line in septic shock?"
    retrieved = HybridRetriever(index).retrieve(question)

    def answer(kwargs):
        ids = evidence_ids(kwargs)
        text = next(i for i in ids if "Norepinephrine" in kwargs["messages"][1]["content"].split(f'id="{i}"')[1].split("</evidence>")[0])
        return {"insufficient": False, "statements": [
            {"text": "Norepinephrine is first-line.", "evidence_ids": [text],
             "quotes": ["Norepinephrine is the first-line vasopressor."]}]}

    result = GeminiGenerator(GeminiChat(FakeOpenAI({"WrittenAnswer": answer}))).generate(question, retrieved)
    assert result.generator == "gemini" and not result.abstained
    (statement,) = result.statements
    assert statement.chunk_ids[0].startswith("sepsis-initial-management-protocol")
    assert result.usage["output_tokens"] == 300 and result.model == "gemini-3.5-flash-lite"

    rag = SinglePassRAG(index, GeminiGenerator(GeminiChat(FakeOpenAI({"WrittenAnswer": answer}))), current_year=2026)
    full = rag.ask(question)
    assert full.text() == "Norepinephrine is first-line. [1]"
    assert full.citations[0].quotes == ["Norepinephrine is the first-line vasopressor."]


def test_gemini_baseline_can_abstain(index):
    retrieved = HybridRetriever(index).retrieve("Which vasopressor is first-line in septic shock?")
    reply = {"insufficient": True, "statements": [{"text": "The passages do not say.", "evidence_ids": [], "quotes": []}]}
    result = GeminiGenerator(GeminiChat(FakeOpenAI({"WrittenAnswer": reply}))).generate("q", retrieved)
    assert result.abstained

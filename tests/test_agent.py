"""The agent loop: planning, routing, grading, retries, limits and citation rules.

Everything here runs offline. The heuristic model drives the loop; ``Metered`` adds fake
token usage to it so the token and cost limits have something to count; the Claude model
runs against a fake client.
"""

from types import SimpleNamespace

import pytest

from agentrag import SinglePassRAG
from agentrag.agent import (
    AgentModelError, ClaudeAgentModel, DatabaseTool, HeuristicAgentModel, Limits, ResearchAgent,
    create_sample_database,
)
from agentrag.agent.models import DraftStatement, Grade, Plan, SubQuestion, Synthesis, ToolCall
from agentrag.usage import Usage

BRIDGE = "Is the first-line vasopressor for septic shock on the hospital formulary, and what does a vial cost?"
CALL_USAGE = Usage(calls=1, input_tokens=900, output_tokens=100, cost_usd=0.02)


@pytest.fixture()
def database(tmp_path) -> DatabaseTool:
    return DatabaseTool(create_sample_database(tmp_path / "formulary.sqlite"))


@pytest.fixture()
def agent(rag: SinglePassRAG, database: DatabaseTool) -> ResearchAgent:
    return ResearchAgent(rag, database=database)


class Metered(HeuristicAgentModel):
    """The heuristic model, reporting usage for every call as a billed model would."""

    name = "metered"

    def plan(self, *args):
        return super().plan(*args)[0], CALL_USAGE

    def formulate(self, *args):
        return super().formulate(*args)[0], CALL_USAGE

    def grade(self, *args):
        return super().grade(*args)[0], CALL_USAGE

    def synthesize(self, *args):
        return super().synthesize(*args)[0], CALL_USAGE


def metered_agent(rag, database, **overrides) -> ResearchAgent:
    model = type("Model", (Metered,), overrides)(rag.retriever.term_weights)
    return ResearchAgent(rag, model, database=database)


def nodes(answer) -> list[str]:
    return [step.node for step in answer.trace]


# --- planning, routing and multi-hop -----------------------------------------------------


def test_bridge_question_reads_the_documents_then_queries_the_database(agent: ResearchAgent):
    answer = agent.ask(BRIDGE, mode="agent")

    first, second = answer.plan.sub_questions
    assert (first.tool, second.tool, second.depends_on) == ("documents", "database", [first.id])
    # The drug name came from the protocol, not from the question.
    assert "norepinephrine" not in BRIDGE.lower()
    retrievals = [step for step in answer.trace if step.node == "retrieve"]
    assert "'norepinephrine'" in retrievals[1].sql

    assert not answer.abstained
    assert "Norepinephrine is the first-line vasopressor." in answer.text()
    assert "unit cost usd: 6.40" in answer.text()
    assert {c.kind for c in answer.citations} == {"documents", "database"}
    assert [c.number for c in answer.citations] == [1, 2]
    assert all(r.status == "answered" for r in answer.sub_questions)
    assert nodes(answer) == ["plan", "route", "retrieve", "grade", "route", "retrieve", "grade", "synthesize"]
    assert any("synthetic demo content" in w for w in answer.warnings)


def test_steps_count_model_and_tool_calls(agent: ResearchAgent):
    answer = agent.ask(BRIDGE, mode="agent")
    m = answer.metrics
    assert m.steps == m.model_calls + m.tool_calls == sum(step.counted for step in answer.trace)
    assert (m.tool_calls, m.retries, m.cost_usd, m.stopped_by) == (2, 0, 0.0, None)


def test_weak_evidence_is_rewritten_and_retrieved_again(agent: ResearchAgent):
    answer = agent.ask("What is the glycaemic goal for diabetic adults?", mode="agent")

    grades = [step.verdict for step in answer.trace if step.node == "grade"]
    assert grades == ["weak", "sufficient"]
    rewrite = next(step for step in answer.trace if step.node == "rewrite")
    assert "target" in rewrite.query and "goal" not in rewrite.query
    assert answer.metrics.retries == 1 and answer.sub_questions[0].attempts == 2
    assert "HbA1c below 7%" in answer.text()


def test_rewrite_with_nothing_new_stops_instead_of_looping(agent: ResearchAgent):
    answer = agent.ask("How should malaria in pregnancy be treated?", mode="agent")

    assert answer.abstained and not answer.citations
    assert answer.metrics.retries == 0
    assert answer.sub_questions[0].status == "unresolved"
    assert any("No answer was found for" in w for w in answer.warnings)


def test_dependent_step_is_skipped_when_its_lookup_fails(agent: ResearchAgent):
    answer = agent.ask(
        "What does the first-line anticoagulant for atrial fibrillation cost on the formulary?",
        mode="agent",
    )
    assert answer.abstained
    assert [r.status for r in answer.sub_questions] == ["unresolved", "skipped"]
    # The database was never queried on a guess.
    assert not any(step.tool == "database" and step.node == "retrieve" for step in answer.trace)


def test_plan_routed_to_an_unavailable_source_falls_back_to_documents(rag, database):
    def plan(self, question, tools, max_sub_questions):
        sub = SubQuestion(id="q1", text=question, tool="web", depends_on=[], rationale="")
        return Plan(reasoning="", sub_questions=[sub]), CALL_USAGE

    answer = metered_agent(rag, database, plan=plan).research("Which vasopressor is first-line in septic shock?")
    assert answer.plan.sub_questions[0].tool == "documents"
    assert any("planned for web, which is unavailable" in w for w in answer.warnings)
    assert "Norepinephrine" in answer.text()


# --- the gate ----------------------------------------------------------------------------


def test_gate_sends_simple_questions_down_the_single_pass(agent: ResearchAgent):
    simple = agent.ask("Which vasopressor is first-line in septic shock?")
    assert simple.path == "single_pass" and not simple.gate.use_agent
    assert simple.metrics.steps == 2 and nodes(simple)[0] == "gate"
    assert "Norepinephrine" in simple.text()

    hard = agent.ask(BRIDGE)
    assert hard.path == "agent" and hard.gate.use_agent
    assert any("2 parts" in r for r in hard.gate.reasons)
    assert any("database" in r for r in hard.gate.reasons)


def test_mode_overrides_the_gate(agent: ResearchAgent):
    assert agent.ask(BRIDGE, mode="baseline").path == "single_pass"
    forced = agent.ask("Which vasopressor is first-line in septic shock?", mode="agent")
    assert forced.path == "agent" and forced.gate is None
    with pytest.raises(ValueError):
        agent.ask("   ")


# --- limits ------------------------------------------------------------------------------


def test_step_limit_stops_the_search_and_answers_from_what_it_has(agent: ResearchAgent):
    answer = agent.ask(BRIDGE, mode="agent", limits=Limits(max_steps=4))

    assert answer.metrics.stopped_by == "max_steps"
    assert answer.metrics.steps == 4
    assert "limit" in nodes(answer)
    # The first sub-question was answered before the limit; the second never ran.
    assert not answer.abstained and "Norepinephrine" in answer.text()
    assert [r.status for r in answer.sub_questions] == ["answered", "skipped"]
    assert any("step limit was reached" in w for w in answer.warnings)


def test_token_limit_stops_within_one_call_and_spends_nothing_more(rag, database):
    answer = metered_agent(rag, database).research(BRIDGE, Limits(max_tokens=2500))

    assert answer.metrics.stopped_by == "max_tokens"
    tokens = answer.metrics.input_tokens + answer.metrics.output_tokens
    # Checked before every call, so the overshoot is at most the one call in flight.
    assert 2500 <= tokens <= 2500 + CALL_USAGE.total_tokens
    # No budget left for a written answer: the evidence is quoted instead, at no cost.
    assert nodes(answer)[-1] == "synthesize" and not answer.trace[-1].counted
    assert any("quotes the evidence verbatim" in w for w in answer.warnings)
    assert "Norepinephrine" in answer.text()


def test_cost_limit_stops_the_search(rag, database):
    answer = metered_agent(rag, database).research(BRIDGE, Limits(max_cost_usd=0.05))

    assert answer.metrics.stopped_by == "max_cost_usd"
    assert 0.05 <= answer.metrics.cost_usd <= 0.05 + CALL_USAGE.cost_usd
    assert any("cost limit was reached" in w for w in answer.warnings)


def test_a_generous_budget_is_not_a_limit(rag, database):
    answer = metered_agent(rag, database).research(BRIDGE)
    assert answer.metrics.stopped_by is None
    assert answer.metrics.model_calls == 5
    assert answer.metrics.cost_usd == pytest.approx(5 * CALL_USAGE.cost_usd)


def test_retries_are_capped_per_sub_question(agent: ResearchAgent):
    answer = agent.ask("What is the glycaemic goal for diabetic adults?", mode="agent",
                       limits=Limits(max_retries=0))
    assert answer.abstained and answer.metrics.retries == 0
    assert "rewrite" not in nodes(answer)


# --- failures and citation rules ---------------------------------------------------------


def test_model_failure_degrades_to_quoted_evidence(rag, database):
    calls = {"n": 0}

    def grade(self, sub_question, call, evidence):
        calls["n"] += 1
        if calls["n"] == 2:
            raise AgentModelError("Claude API rate limit reached. Retry shortly.")
        return HeuristicAgentModel.grade(self, sub_question, call, evidence)[0], CALL_USAGE

    answer = metered_agent(rag, database, grade=grade).research(BRIDGE)
    assert answer.metrics.stopped_by == "model_error"
    assert any("rate limit" in w for w in answer.warnings)
    assert not answer.abstained and "Norepinephrine" in answer.text()


def test_citations_must_point_at_evidence_retrieved_in_this_run(rag, database):
    def synthesize(self, question, results, evidence):
        real = results[0].evidence_ids[0]
        return Synthesis(statements=[
            DraftStatement(text="Norepinephrine is first-line.", evidence_ids=[real, "made-up-id"]),
        ]), CALL_USAGE

    answer = metered_agent(rag, database, synthesize=synthesize).research(BRIDGE)
    assert [c.number for c in answer.citations] == [1]
    assert any("never retrieved (made-up-id)" in w for w in answer.warnings)


def test_answer_without_a_valid_citation_is_withheld(rag, database):
    def synthesize(self, question, results, evidence):
        return Synthesis(statements=[DraftStatement(text="Trust me.", evidence_ids=["ghost"])]), CALL_USAGE

    answer = metered_agent(rag, database, synthesize=synthesize).research(BRIDGE)
    assert answer.abstained and not answer.citations
    assert "Trust me" not in answer.text()
    assert any("no valid citations and was withheld" in w for w in answer.warnings)


# --- Claude as the agent's model ---------------------------------------------------------


class FakeClient:
    """Mimics ``messages.parse`` and ``messages.stream`` on the stable and beta clients."""

    def __init__(self, outputs=None, content=None, stop_reason="end_turn"):
        self.calls: list[dict] = []
        self.outputs = outputs or {}
        self.content = content or []
        self.stop_reason = stop_reason
        api = SimpleNamespace(parse=self._parse, stream=self._stream)
        self.messages = api
        self.beta = SimpleNamespace(messages=api)

    def _message(self, **extra):
        usage = SimpleNamespace(input_tokens=1000, output_tokens=200,
                                cache_creation_input_tokens=0, cache_read_input_tokens=0)
        return SimpleNamespace(stop_reason=self.stop_reason, usage=usage, model="claude-opus-5-5", **extra)

    def _parse(self, **kwargs):
        self.calls.append(kwargs)
        return self._message(parsed_output=self.outputs.get(kwargs["output_format"]))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        message = self._message(content=self.content)

        class Stream:
            def __enter__(self):
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *exc):
                return False

        return Stream()


def cited(text, *document_indexes):
    citations = [SimpleNamespace(document_index=i, cited_text="quoted") for i in document_indexes]
    return SimpleNamespace(type="text", text=text, citations=citations or None)


def test_claude_model_drives_the_loop_and_every_call_is_priced(rag, database):
    plan = Plan(reasoning="Name the drug, then look it up.", sub_questions=[
        SubQuestion(id="q1", text="Which vasopressor is first-line in septic shock?",
                    tool="documents", depends_on=[], rationale="protocol"),
        SubQuestion(id="q2", text="Formulary status and unit cost of the vasopressor found in q1",
                    tool="database", depends_on=["q1"], rationale="formulary"),
    ])
    sql = "SELECT generic_name, formulary_status, unit_cost_usd FROM formulary WHERE generic_name = 'norepinephrine'"
    client = FakeClient(
        outputs={
            Plan: plan,
            ToolCall: ToolCall(tool="database", query="norepinephrine status and cost", sql=sql),
            Grade: Grade(verdict="sufficient", reason="States the answer.", missing=[],
                         finding="Norepinephrine; on formulary; USD 6.40 per vial.", evidence_ids=[]),
        },
        content=[cited("Norepinephrine is first-line", 0), cited(" and costs $6.40 a vial.", 3)],
    )
    answer = ResearchAgent(rag, ClaudeAgentModel(client), database=database).research(BRIDGE)

    assert answer.model == "claude" and not answer.abstained
    assert answer.text() == "Norepinephrine is first-line [1] and costs $6.40 a vial. [2]"
    assert [c.kind for c in answer.citations] == ["documents", "database"]
    # plan, grade, write SQL, grade, write the answer: five billed calls at 1000 in / 200 out.
    assert answer.metrics.model_calls == 5
    assert answer.metrics.input_tokens == 5000 and answer.metrics.output_tokens == 1000
    assert answer.metrics.cost_usd == pytest.approx(5 * (1000 * 4 + 200 * 20) / 1_000_000)

    structured = [call for call in client.calls if "output_format" in call]
    assert [call["output_format"] for call in structured] == [Plan, Grade, ToolCall, Grade]
    assert all(call["fallbacks"] == "default" and call["model"] == "claude-opus-5-5" for call in client.calls)
    assert "norepinephrine" in structured[2]["messages"][0]["content"].lower()  # q1's finding reaches q2
    documents = [b for b in client.calls[-1]["messages"][0]["content"] if b["type"] == "document"]
    assert documents and all(b["citations"] == {"enabled": True} for b in documents)
    assert "database row" in documents[-1]["context"]


TWO_PART = (
    "What blood pressure target does the hypertension guideline set for most adults, and what "
    "percentage of the combination group achieved blood pressure control in the DEMO-COMBINE trial?"
)


def slow_grader(spans):
    """A grade that takes a while and records when it ran, to see whether branches overlap."""
    import threading
    import time

    def grade(self, sub_question, call, evidence):
        start = time.perf_counter()
        time.sleep(0.3)
        spans.append((sub_question.id, start, time.perf_counter(), threading.get_ident()))
        return HeuristicAgentModel.grade(self, sub_question, call, evidence)[0], CALL_USAGE

    return grade


def test_independent_sub_questions_run_in_parallel(rag, database):
    import threading

    # Each grade waits at a barrier for the other. That only works if both branches are
    # running at the same time: run one after the other, the first would wait alone and the
    # barrier would time out. Unlike comparing timestamps, this does not depend on how
    # fast or loaded the machine is.
    barrier = threading.Barrier(2, timeout=60)
    threads = set()

    def grade(self, sub_question, call, evidence):
        threads.add(threading.get_ident())
        barrier.wait()
        return HeuristicAgentModel.grade(self, sub_question, call, evidence)[0], CALL_USAGE

    answer = metered_agent(rag, database, grade=grade).research(TWO_PART)

    first, second = answer.plan.sub_questions
    assert not first.depends_on and not second.depends_on
    assert len(threads) == 2 and not barrier.broken
    # Both ran in the first wave, and results come back in plan order whatever finished first.
    assert {step.wave for step in answer.trace if step.sub_question} == {1}
    assert [r.id for r in answer.sub_questions] == ["q1", "q2"]
    assert all(r.status == "answered" for r in answer.sub_questions)
    assert "130/80" in answer.text() and "68%" in answer.text()
    # Parallel branches share one budget, so the counts are the same as one at a time.
    assert answer.metrics.steps == answer.metrics.model_calls + answer.metrics.tool_calls
    assert answer.metrics.model_calls == 4 and answer.metrics.cost_usd == pytest.approx(4 * CALL_USAGE.cost_usd)

    from agentrag.agent.report import format_trace
    assert "-- wave 1: q1, q2 in parallel" in format_trace(answer.trace)


def test_max_parallel_one_runs_sub_questions_one_after_another(rag, database):
    spans = []
    answer = metered_agent(rag, database, grade=slow_grader(spans)).research(
        TWO_PART, Limits(max_parallel=1)
    )
    (_, _, a_end, _), (_, b_start, _, _) = sorted(spans, key=lambda s: s[1])
    assert b_start >= a_end
    assert [step.wave for step in answer.trace if step.node == "retrieve"] == [1, 2]
    assert all(r.status == "answered" for r in answer.sub_questions)


def test_dependent_sub_question_waits_for_the_one_it_needs(agent: ResearchAgent):
    answer = agent.ask(BRIDGE, mode="agent")
    waves = {step.sub_question: step.wave for step in answer.trace if step.node == "retrieve"}
    assert waves == {"q1": 1, "q2": 2}


def test_parallel_branches_cannot_both_take_the_last_step(rag, database):
    spans = []
    # plan (1) + two retrievals (2, 3) leaves one step before the one held for the answer:
    # only one of the two parallel grades may take it.
    answer = metered_agent(rag, database, grade=slow_grader(spans)).research(
        TWO_PART, Limits(max_steps=5)
    )
    assert answer.metrics.stopped_by == "max_steps"
    assert len(spans) == 1
    assert answer.metrics.steps == 5  # plan, 2 retrievals, 1 grade, the answer
    assert sorted(r.status for r in answer.sub_questions) == ["answered", "unresolved"]


def test_a_retry_may_switch_to_another_source(rag, database):
    seen = {}

    def formulate(self, question, sub_question, tool, findings, attempts, alternatives=None):
        if not attempts:
            return HeuristicAgentModel.formulate(self, question, sub_question, tool, findings, attempts)[0], CALL_USAGE
        seen["alternatives"] = [spec.name for spec in alternatives]
        sql = "SELECT generic_name, formulary_status FROM formulary WHERE generic_name = 'metformin'"
        return ToolCall(tool="database", query="metformin status", sql=sql), CALL_USAGE

    answer = metered_agent(rag, database, formulate=formulate).research(
        "What is the glycaemic goal for diabetic adults?"
    )
    # The first search was weak; the rewrite was offered the database and moved to it.
    assert seen["alternatives"] == ["database"]
    retrievals = [step.tool for step in answer.trace if step.node == "retrieve"]
    assert retrievals == ["documents", "database"]
    assert answer.sub_questions[0].tool == "database" and answer.metrics.retries == 1


def test_claude_is_shown_the_other_sources_only_on_a_retry(rag, database):
    client = FakeClient(outputs={ToolCall: ToolCall(tool="database", query="x", sql="SELECT 1")})
    model = ClaudeAgentModel(client)
    specs = {spec.name: spec for spec in ResearchAgent(rag, model, database=database).specs()}
    sub = SubQuestion(id="q1", text="Is metformin on the formulary?", tool="documents",
                      depends_on=[], rationale="")
    weak = Grade(verdict="weak", reason="Nothing about the formulary.", missing=["formulary status"],
                 finding="", evidence_ids=[])
    from agentrag.agent.models import Attempt

    first_try = [Attempt(call=ToolCall(tool="documents", query="metformin formulary", sql=None), grade=weak)]
    model.formulate("q", sub, specs["documents"], {}, first_try, [specs["database"]])
    prompt = client.calls[-1]["messages"][0]["content"]
    # To switch to the database the model needs its schema, not just permission.
    assert "Other available sources you may switch to" in prompt
    assert "CREATE TABLE formulary" in prompt and "Still needed: formulary status" in prompt

    model.formulate("q", sub, specs["documents"], {}, [], [specs["database"]])
    assert "Other available sources" not in client.calls[-1]["messages"][0]["content"]


def test_claude_refusal_and_truncation_become_model_errors():
    refused = ClaudeAgentModel(FakeClient(stop_reason="refusal"))
    with pytest.raises(AgentModelError, match="declined") as caught:
        refused.plan("question", [], 3)
    assert caught.value.usage.input_tokens == 1000  # still counted against the limits

    with pytest.raises(AgentModelError, match="cut off"):
        ClaudeAgentModel(FakeClient(stop_reason="max_tokens")).plan("question", [], 3)

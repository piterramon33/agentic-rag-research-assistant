"""The baseline comparison: grading rules, aggregation, usage pricing, and the API and CLI."""

import json

import pytest
from fastapi.testclient import TestClient

from agentrag.agent import DatabaseTool, ResearchAgent, create_sample_database
from agentrag.agent.models import EvidenceCitation, ResearchAnswer
from agentrag.api import create_app
from agentrag.cli import main
from agentrag.compare import EvalQuestion, grade, load_questions, run_comparison, to_markdown
from agentrag.models import Statement
from agentrag.usage import Usage

BRIDGE = "What is the unit cost of the first-line drug for type 2 diabetes?"


@pytest.fixture()
def agent(rag, tmp_path) -> ResearchAgent:
    return ResearchAgent(rag, database=DatabaseTool(create_sample_database(tmp_path / "f.sqlite")))


def answer(text: str, kinds=("documents",), abstained=False) -> ResearchAnswer:
    citations = [
        EvidenceCitation(number=n, evidence_id=str(n), kind=kind, title="t")
        for n, kind in enumerate(kinds, start=1)
    ]
    return ResearchAnswer(question="q", path="agent", model="heuristic",
                          statements=[Statement(text=text)], citations=citations, abstained=abstained)


def test_grading_needs_every_fact_no_forbidden_one_and_the_right_sources():
    question = EvalQuestion(id="x", category="multi_hop", question="q",
                            expect=[["within 1 hour", "within one hour"], ["40"]],
                            forbid=["semaglutide"], sources=["documents", "database"])
    good = answer("Give antibiotics Within One Hour. Stock: 40 vials.", ("documents", "database"))
    assert grade(question, good) == (True, "all expected facts present")

    # "40" must not match inside "2,400" or "400".
    assert grade(question, answer("within 1 hour; 2,400 or 400 units", ("documents", "database")))[1] == "missing: 40"
    assert grade(question, answer("within 1 hour, 40, semaglutide", ("documents", "database")))[1] == "should not mention: semaglutide"
    assert grade(question, good.model_copy(update={"citations": good.citations[:1]}))[1] == "no citation from: database"
    assert grade(question, answer("", abstained=True)) == (False, "abstained")


def test_out_of_scope_question_is_only_correct_when_abstained():
    question = EvalQuestion(id="x", category="out_of_scope", question="q", abstain=True)
    assert grade(question, answer("", abstained=True))[0]
    assert not grade(question, answer("A confident guess."))[0]


def test_comparison_measures_all_three_systems(agent: ResearchAgent):
    wanted = {"single-1", "db-2", "vocab-1", "out-1"}
    questions = [q for q in load_questions() if q.id in wanted]
    report = run_comparison(agent, questions)

    by_system = {s.system: s for s in report.summaries}
    assert list(by_system) == ["single_pass", "agent", "gated"]
    assert len(report.rows) == 12
    # The single pass cannot reach the database or rewrite a weak query; the agent can.
    assert by_system["single_pass"].accuracy == 0.5 and by_system["agent"].accuracy == 1.0
    assert by_system["single_pass"].multi_hop_accuracy == 0.0 and by_system["agent"].multi_hop_accuracy == 1.0
    assert by_system["agent"].steps_per_question > by_system["single_pass"].steps_per_question
    assert by_system["agent"].retries == 1 and by_system["single_pass"].retries == 0
    # The gate keeps the simple question on the cheap path and matches the agent's accuracy.
    assert by_system["gated"].agent_share == 0.75 and by_system["gated"].accuracy == 1.0
    assert by_system["gated"].steps_per_question < by_system["agent"].steps_per_question

    text = to_markdown(report)
    assert "| db-2 | dev | single_pass | WRONG |" in text and "| db-2 | dev | agent | correct |" in text
    # Offline numbers must never be mistaken for a language model's.
    assert "offline heuristic model, not a language model" in text
    assert "smoke test, not a benchmark" in text
    assert "Document retrieval: **lexical**" in text


def test_every_shipped_question_is_well_formed():
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions) >= 15
    assert all(q.abstain or q.expect for q in questions)
    assert sum(q.category.startswith("multi_hop") for q in questions) >= 6
    assert any(set(q.sources) == {"documents", "database"} for q in questions)
    # The held-out split covers every category, so it can be read on its own.
    held_out = [q for q in questions if q.split == "held_out"]
    assert len(held_out) >= 15
    assert {q.category for q in held_out} == {q.category for q in questions if q.split == "dev"}


def test_usage_is_priced_from_reported_tokens():
    opus = Usage.from_counts("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert (opus.cost_usd, opus.calls, opus.price_assumed) == (24.0, 1, False)

    cached = Usage.from_counts("claude-opus-5-5", {"input_tokens": 0, "output_tokens": 0,
                                                   "cache_read_input_tokens": 1_000_000,
                                                   "cache_creation_input_tokens": 1_000_000})
    assert cached.cost_usd == pytest.approx(0.20 + 4.00 * 1.25) and cached.input_tokens == 2_000_000

    # An unlisted model is billed at the highest listed rate and flagged, never treated as free.
    unknown = Usage.from_counts("some-future-model", {"input_tokens": 1_000_000, "output_tokens": 0})
    assert unknown.cost_usd == 8.0 and unknown.price_assumed
    assert Usage.from_counts(None, {}) == Usage()
    assert (opus + unknown).cost_usd == 32.0 and (opus + unknown).price_assumed


def test_price_override(monkeypatch):
    monkeypatch.setenv("AGENTRAG_PRICE_INPUT", "1")
    monkeypatch.setenv("AGENTRAG_PRICE_OUTPUT", "2")
    usage = Usage.from_counts("some-future-model", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert usage.cost_usd == 3.0 and not usage.price_assumed


def test_research_endpoint_returns_plan_trace_and_spend(agent: ResearchAgent):
    client = TestClient(create_app(agent=agent))
    body = client.post("/research", json={"question": BRIDGE}).json()

    assert body["path"] == "agent" and not body["abstained"]
    assert [s["tool"] for s in body["plan"]["sub_questions"]] == ["documents", "database"]
    assert body["trace"][0]["node"] == "gate" and body["trace"][-1]["node"] == "synthesize"
    assert {c["kind"] for c in body["citations"]} == {"documents", "database"}
    assert body["metrics"]["steps"] == 7 and body["metrics"]["cost_usd"] == 0

    # A caller can tighten the limits for one question.
    limited = client.post("/research", json={"question": BRIDGE, "max_steps": 4}).json()
    assert limited["metrics"]["stopped_by"] == "max_steps" and limited["metrics"]["steps"] == 4
    # ...but cannot raise them past the server's cap.
    assert client.post("/research", json={"question": BRIDGE, "max_steps": 500}).status_code == 422
    assert client.post("/research", json={"question": BRIDGE, "mode": "baseline"}).json()["path"] == "single_pass"
    assert client.get("/health").json()["documents"] == 5


def test_cli_research_compare_and_graph(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    index, db = str(tmp_path / "index.json"), str(tmp_path / "formulary.sqlite")
    main(["--index", index, "ingest", "data/sample_corpus"])
    main(["seed-db", "--db", db])
    capsys.readouterr()

    main(["--index", index, "research", BRIDGE, "--db", db, "--trace"])
    out = capsys.readouterr().out
    assert "Metformin is the first-line drug treatment" in out and "unit cost usd: 0.03" in out
    assert "Trace (numbered lines count against the step limit)" in out
    assert "sql: SELECT * FROM formulary WHERE lower(generic_name) IN ('metformin')" in out
    assert "Path: agent (heuristic) | steps 7 (5 model, 2 tool)" in out

    main(["--index", index, "research", BRIDGE, "--db", db, "--json", "--max-steps", "4"])
    assert json.loads(capsys.readouterr().out)["metrics"]["stopped_by"] == "max_steps"

    report = tmp_path / "report.md"
    main(["--index", index, "compare", "--db", db, "--out", str(report)])
    assert "| single_pass |" in report.read_text(encoding="utf-8")

    main(["--index", index, "graph", "--db", db])
    assert "rewrite" in capsys.readouterr().out

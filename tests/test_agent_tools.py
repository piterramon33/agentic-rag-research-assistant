"""The agent's sources: the read-only database guard, web search and document search."""

import sqlite3

import pytest

from agentrag.agent import DatabaseTool, ToolError, WebSearchTool, create_sample_database, run_select
from agentrag.agent.models import ToolCall
from agentrag.agent.tools import DocumentSearchTool
from agentrag.retrieval import HybridRetriever


@pytest.fixture()
def db_path(tmp_path):
    return create_sample_database(tmp_path / "formulary.sqlite")


def sql_call(sql: str) -> ToolCall:
    return ToolCall(tool="database", query="test", sql=sql)


def test_select_returns_rows_as_evidence(db_path):
    tool = DatabaseTool(db_path)
    (row,) = tool.run(sql_call("SELECT generic_name, unit_cost_usd, restriction FROM formulary WHERE generic_name = 'norepinephrine'"))

    assert row.kind == "database" and row.synthetic and row.id.startswith("db:")
    # Floats print as money and empty columns are left out.
    assert row.text == "generic name: norepinephrine; unit cost usd: 6.40"
    assert "SELECT generic_name" in row.locator
    assert row.metadata["row"]["restriction"] is None


def test_joins_aggregates_and_ctes_are_allowed(db_path):
    columns, rows = run_select(
        db_path,
        "WITH icu AS (SELECT generic_name, units FROM stock WHERE location = 'intensive care unit') "
        "SELECT f.drug_class, sum(icu.units) AS units FROM formulary f JOIN icu USING (generic_name) "
        "WHERE f.drug_class = 'vasopressor' GROUP BY f.drug_class;",
    )
    assert columns == ["drug_class", "units"] and rows == [("vasopressor", 102)]


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM formulary",
        "UPDATE formulary SET unit_cost_usd = 0",
        "DROP TABLE stock",
        "INSERT INTO stock VALUES ('x', 'y', 1)",
        "SELECT 1; DROP TABLE stock",
        "WITH gone AS (SELECT 1) DELETE FROM formulary",
        "PRAGMA writable_schema = 1",
        "ATTACH DATABASE 'other.sqlite' AS other",
        "SELECT load_extension('evil')",
        "SELECT writefile('x', 'y')",
        "",
    ],
)
def test_anything_but_a_plain_select_is_refused(db_path, sql):
    before = db_path.read_bytes()
    with pytest.raises(ToolError):
        run_select(db_path, sql)
    assert db_path.read_bytes() == before


def test_database_is_opened_read_only(db_path):
    # Even without the statement check and the authorizer, SQLite itself refuses the write.
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    with pytest.raises(sqlite3.OperationalError):
        connection.execute("DELETE FROM formulary")
    connection.close()


def test_row_cap_bounds_what_one_query_returns(db_path):
    assert len(DatabaseTool(db_path, max_rows=3).run(sql_call("SELECT * FROM formulary"))) == 3


def test_spec_describes_schema_and_known_values(db_path, tmp_path):
    spec = DatabaseTool(db_path).spec()
    assert spec.available and "SYNTHETIC DEMO DATA" in spec.description
    assert "CREATE TABLE formulary" in spec.db_schema and "agentrag_meta" not in spec.db_schema
    assert "norepinephrine" in spec.entities["formulary.generic_name"]
    assert "formulary" in spec.keywords

    missing = DatabaseTool(tmp_path / "nope.sqlite")
    assert not missing.spec().available and "seed-db" in missing.spec().unavailable_reason
    with pytest.raises(ToolError):
        missing.run(sql_call("SELECT 1"))


class FakeTavily:
    def __init__(self, results=None, error=None):
        self.calls, self._results, self._error = [], results or [], error

    def search(self, query, **options):
        self.calls.append((query, options))
        if self._error:
            raise self._error
        return {"results": self._results}


def test_web_search_is_off_unless_enabled(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-placeholder")
    tool = WebSearchTool()  # a key alone is not consent to send queries off the machine
    assert not tool.spec().available and "switched off" in tool.spec().unavailable_reason
    with pytest.raises(ToolError):
        tool.run(ToolCall(tool="web", query="anything", sql=None))

    monkeypatch.delenv("TAVILY_API_KEY")
    assert "TAVILY_API_KEY" in WebSearchTool(enabled=True).spec().unavailable_reason


def test_web_results_become_unvetted_evidence():
    client = FakeTavily([
        {"title": "Sepsis update", "url": "https://example.org/sepsis", "content": "New guidance.", "score": 0.91},
        {"title": "No content", "url": "https://example.org/empty", "content": ""},
    ])
    tool = WebSearchTool(client, enabled=True, include_domains=["example.org"], cost_per_call=0.01)
    (item,) = tool.run(ToolCall(tool="web", query="latest sepsis guidance", sql=None))

    assert (item.kind, item.url, item.score, item.synthetic) == ("web", "https://example.org/sepsis", 0.91, False)
    assert client.calls == [("latest sepsis guidance", {"max_results": 4, "search_depth": "basic", "include_domains": ["example.org"]})]
    assert tool.cost_per_call == 0.01 and "unvetted" in tool.spec().description


def test_web_failure_is_reported_without_echoing_the_query():
    tool = WebSearchTool(FakeTavily(error=RuntimeError("boom for query: secret question")), enabled=True)
    with pytest.raises(ToolError) as caught:
        tool.run(ToolCall(tool="web", query="secret question", sql=None))
    assert "secret question" not in str(caught.value)


def test_document_search_returns_passages_with_their_source(index):
    tool = DocumentSearchTool(HybridRetriever(index), top_k=2)
    items = tool.run(ToolCall(tool="documents", query="first-line vasopressor septic shock", sql=None))

    assert len(items) == 2 and items[0].kind == "documents"
    assert items[0].locator == "Vasopressors" and items[0].metadata["doc_type"] == "protocol"
    assert 0 < items[0].score <= 1 and items[0].synthetic
    assert "5 document(s)" in tool.spec().description

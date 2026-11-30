"""The database source: a SQLite file the agent may read but never change.

Three independent guards keep a model-written query harmless:

1. the statement must be a single ``SELECT`` (or ``WITH ... SELECT``);
2. the file is opened read-only (``mode=ro``), so SQLite itself refuses writes;
3. an authorizer denies every operation except reading columns and calling a short list
   of pure functions, which also blocks ``ATTACH``, ``PRAGMA`` and extension loading.

A row cap and a time limit bound how much a single query can return or cost.

The module also builds the synthetic sample database used by the demo and the tests.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from pathlib import Path

from .models import Evidence, ToolCall, ToolSpec

DEFAULT_DB_PATH = Path(".agentrag") / "formulary.sqlite"
META_TABLE = "agentrag_meta"

_SELECT_RE = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
_ALLOWED_FUNCTIONS = frozenset(
    """
    abs avg coalesce count date datetime format group_concat ifnull instr length like lower
    ltrim max min nullif printf replace round rtrim strftime substr substring sum total trim
    upper
    """.split()
)


class ToolError(RuntimeError):
    """A source could not run a call (bad query, network failure, source unavailable)."""


def _authorizer(action: int, arg1: str | None, arg2: str | None, *_: object) -> int:
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and (arg2 or "").lower() in _ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def run_select(
    path: Path, sql: str, *, max_rows: int = 20, timeout_s: float = 2.0
) -> tuple[list[str], list[tuple]]:
    """Run one read-only SELECT and return (column names, rows)."""
    statement = (sql or "").strip().rstrip(";").strip()
    if not statement:
        raise ToolError("The database call had no SQL statement.")
    if ";" in statement:
        raise ToolError("Only a single SQL statement is allowed.")
    if not _SELECT_RE.match(statement):
        raise ToolError("Only SELECT statements are allowed.")
    if not Path(path).exists():
        raise ToolError(f"No database at {path}.")

    connection = _connect(path)
    deadline = time.monotonic() + timeout_s
    try:
        connection.set_authorizer(_authorizer)
        # Returning non-zero from the progress handler aborts a query that runs too long.
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        cursor = connection.execute(statement)
        columns = [column[0] for column in cursor.description or []]
        return columns, cursor.fetchmany(max_rows)
    except sqlite3.Error as exc:
        raise ToolError(f"The database rejected the query: {exc}") from exc
    finally:
        connection.close()


class DatabaseTool:
    """Answer sub-questions from a SQLite database with a model-written SELECT."""

    name = "database"
    cost_per_call = 0.0

    def __init__(self, path: Path = DEFAULT_DB_PATH, *, max_rows: int = 20) -> None:
        self.path = Path(path)
        self.max_rows = max_rows
        self._spec: ToolSpec | None = None

    def _meta(self, connection: sqlite3.Connection) -> dict[str, str]:
        try:
            return dict(connection.execute(f"SELECT key, value FROM {META_TABLE}").fetchall())
        except sqlite3.Error:
            return {}

    def spec(self) -> ToolSpec:
        """Describe the database: its tables, and the values it holds in key columns."""
        if self._spec is not None:
            return self._spec
        if not self.path.exists():
            return ToolSpec(
                name="database",
                description="A structured database.",
                available=False,
                unavailable_reason=f"No database at {self.path}. Create the sample with "
                "`agentrag seed-db`.",
            )
        connection = _connect(self.path)
        try:
            meta = self._meta(connection)
            tables = connection.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name != ? "
                "AND name NOT LIKE 'sqlite_%' ORDER BY rowid",
                (META_TABLE,),
            ).fetchall()
            entities: dict[str, list[str]] = {}
            for reference in filter(None, meta.get("entity_columns", "").split(",")):
                table, _, column = reference.strip().partition(".")
                if not re.fullmatch(r"\w+", table) or not re.fullmatch(r"\w+", column):
                    continue
                rows = connection.execute(
                    f"SELECT DISTINCT {column} FROM {table} WHERE {column} IS NOT NULL LIMIT 200"
                ).fetchall()
                entities[f"{table}.{column}"] = [str(row[0]) for row in rows]
        finally:
            connection.close()

        schema = "\n\n".join(sql for _, sql in tables if sql)
        if entities:
            listed = "\n".join(
                f"- {reference}: {', '.join(values[:40])}" for reference, values in entities.items()
            )
            schema += f"\n\nValues held in key columns (text is stored in lower case):\n{listed}"
        self._spec = ToolSpec(
            name="database",
            description=meta.get("description")
            or f"SQLite database {self.path.name} with tables: {', '.join(n for n, _ in tables)}.",
            db_schema=schema,
            keywords=[k.strip() for k in meta.get("keywords", "").split(",") if k.strip()],
            entities=entities,
        )
        self._title = meta.get("title") or self.path.name
        self._synthetic = meta.get("synthetic") == "1"
        return self._spec

    def run(self, call: ToolCall) -> list[Evidence]:
        self.spec()
        columns, rows = run_select(self.path, call.sql or "", max_rows=self.max_rows)
        digest = hashlib.sha256((call.sql or "").encode()).hexdigest()[:8]
        evidence: list[Evidence] = []
        for position, row in enumerate(rows):
            fields = {column: value for column, value in zip(columns, row)}
            # One readable line per row; empty columns are left out.
            text = "; ".join(
                f"{column.replace('_', ' ')}: {value:.2f}"
                if isinstance(value, float)
                else f"{column.replace('_', ' ')}: {value}"
                for column, value in fields.items()
                if value is not None
            )
            evidence.append(
                Evidence(
                    id=f"db:{digest}:{position}",
                    kind="database",
                    title=self._title,
                    text=text,
                    locator=(call.sql or "").strip(),
                    score=1.0,
                    synthetic=self._synthetic,
                    metadata={"row": fields},
                )
            )
        return evidence


# --- Synthetic sample database -----------------------------------------------------------

_SAMPLE_SCHEMA = f"""
CREATE TABLE formulary (
    generic_name     TEXT PRIMARY KEY,   -- lower case
    drug_class       TEXT NOT NULL,      -- lower case
    formulary_status TEXT NOT NULL CHECK (formulary_status IN ('formulary', 'restricted', 'non-formulary')),
    restriction      TEXT,               -- who must approve the drug when it is restricted
    route            TEXT NOT NULL,
    pack             TEXT NOT NULL,      -- strength and form of one unit
    unit_cost_usd    REAL NOT NULL,      -- cost of one unit (one vial, tablet, pen or bag)
    updated          TEXT NOT NULL       -- ISO date the row was last reviewed
);
CREATE TABLE stock (
    generic_name TEXT NOT NULL REFERENCES formulary (generic_name),
    location     TEXT NOT NULL,          -- lower case
    units        INTEGER NOT NULL,       -- units on hand at that location
    PRIMARY KEY (generic_name, location)
);
CREATE TABLE {META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

# (generic_name, drug_class, status, restriction, route, pack, unit_cost_usd)
_FORMULARY = [
    ("norepinephrine", "vasopressor", "formulary", None, "intravenous", "4 mg/4 mL vial", 6.40),
    ("vasopressin", "vasopressor", "restricted", "critical care approval", "intravenous", "20 units/1 mL vial", 48.00),
    ("epinephrine", "vasopressor", "formulary", None, "intravenous", "1 mg/1 mL ampoule", 3.10),
    ("metformin", "biguanide", "formulary", None, "oral", "500 mg tablet", 0.03),
    ("empagliflozin", "sglt2 inhibitor", "formulary", None, "oral", "10 mg tablet", 1.85),
    ("dapagliflozin", "sglt2 inhibitor", "non-formulary", None, "oral", "10 mg tablet", 1.95),
    ("semaglutide", "glp-1 receptor agonist", "restricted", "endocrinology approval", "subcutaneous", "1 mg pen", 212.00),
    ("gliclazide", "sulfonylurea", "formulary", None, "oral", "80 mg tablet", 0.05),
    ("insulin glargine", "insulin", "formulary", None, "subcutaneous", "300 units/3 mL pen", 14.20),
    ("lisinopril", "ace inhibitor", "formulary", None, "oral", "10 mg tablet", 0.04),
    ("losartan", "angiotensin receptor blocker", "formulary", None, "oral", "50 mg tablet", 0.06),
    ("amlodipine", "calcium channel blocker", "formulary", None, "oral", "5 mg tablet", 0.03),
    ("indapamide", "thiazide-like diuretic", "formulary", None, "oral", "2.5 mg tablet", 0.05),
    ("piperacillin-tazobactam", "broad-spectrum antibiotic", "formulary", None, "intravenous", "4.5 g vial", 9.80),
    ("meropenem", "broad-spectrum antibiotic", "restricted", "infectious diseases approval", "intravenous", "1 g vial", 11.50),
    ("sodium chloride 0.9%", "crystalloid fluid", "formulary", None, "intravenous", "1000 mL bag", 1.20),
]
_STOCK = {
    "norepinephrine": {"emergency department": 40, "intensive care unit": 60, "central pharmacy": 120},
    "vasopressin": {"intensive care unit": 12, "central pharmacy": 18},
    "epinephrine": {"emergency department": 50, "intensive care unit": 30, "central pharmacy": 80},
    "metformin": {"central pharmacy": 2400},
    "empagliflozin": {"central pharmacy": 360},
    "semaglutide": {"central pharmacy": 14},
    "gliclazide": {"central pharmacy": 900},
    "insulin glargine": {"central pharmacy": 75},
    "lisinopril": {"central pharmacy": 1800},
    "losartan": {"central pharmacy": 1500},
    "amlodipine": {"central pharmacy": 2000},
    "indapamide": {"central pharmacy": 600},
    "piperacillin-tazobactam": {"emergency department": 24, "intensive care unit": 36, "central pharmacy": 150},
    "meropenem": {"intensive care unit": 20, "central pharmacy": 60},
    "sodium chloride 0.9%": {"emergency department": 200, "intensive care unit": 150, "central pharmacy": 900},
}
_SAMPLE_META = {
    "title": "Hospital formulary database (Synthetic Demo Data)",
    "description": "The hospital formulary of Example General Hospital (fictional): for each "
    "drug its class, formulary status (formulary, restricted or non-formulary), who must "
    "approve a restricted drug, route, pack size, cost per unit in USD, and units in stock at "
    "each location. Use it for anything about availability, restrictions, cost or stock. It "
    "holds no clinical guidance. SYNTHETIC DEMO DATA, not a real formulary.",
    "keywords": "formulary,non-formulary,restricted,restriction,cost,price,stock,stocked,vial,"
    "pharmacy,supply,approval",
    # The first column names the items the database is about.
    "entity_columns": "formulary.generic_name,formulary.drug_class,stock.generic_name,stock.location",
    "synthetic": "1",
}


def create_sample_database(path: Path = DEFAULT_DB_PATH, *, overwrite: bool = False) -> Path:
    """Write the synthetic formulary database used by the demo, the tests and the comparison."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            return path
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript(_SAMPLE_SCHEMA)
        connection.executemany(
            "INSERT INTO formulary VALUES (?, ?, ?, ?, ?, ?, ?, '2026-10-01')", _FORMULARY
        )
        connection.executemany(
            "INSERT INTO stock VALUES (?, ?, ?)",
            [(name, place, units) for name, places in _STOCK.items() for place, units in places.items()],
        )
        connection.executemany(f"INSERT INTO {META_TABLE} VALUES (?, ?)", _SAMPLE_META.items())
        connection.commit()
    finally:
        connection.close()
    return path

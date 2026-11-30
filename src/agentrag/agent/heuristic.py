"""An offline stand-in for the language model.

``HeuristicAgentModel`` plans, writes queries, grades evidence and assembles an answer
with rules instead of a model: clause splitting, keyword routing, term-coverage grading, a
short synonym table for rewrites and verbatim sentence extraction. It makes no network
calls and costs nothing, so the agent's control flow (planning, routing, retries, limits,
trace) can be run, tested and demonstrated without an API key.

It is not a substitute for a model. It only splits questions whose parts are joined by
"and" or a question mark, it can only rewrite a query with the synonyms listed below, and
its SQL is a ``WHERE`` filter on values it recognizes. Numbers measured with it describe
the loop, not what a language model would score.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from ..text import STOPWORDS, query_terms, split_sentences, tokenize
from ..usage import Usage
from .models import (
    Attempt, DraftStatement, Evidence, Grade, Plan, SubQuestion, SubQuestionResult, Synthesis,
    ToolCall, ToolSpec,
)

# Groups of words the rewriter treats as interchangeable. Deliberately short.
_SYNONYM_GROUPS = [
    ("septic", "sepsis"),
    ("antimicrobial", "antibiotic"),
    ("pressor", "vasopressor"),
    ("hypertensive", "hypertension"),
    ("diabetic", "diabetes"),
    ("renal", "kidney"),
    ("cardiac", "heart"),
    ("goal", "target"),
    ("medication", "medicine", "drug"),
    ("mortality", "death"),
    ("glucose", "glycaemic", "glycemic"),
    ("referred", "refer", "referral"),
]
SYNONYMS: dict[str, list[str]] = {}
for _group in _SYNONYM_GROUPS:
    _terms = [tokenize(word, keep_stopwords=True)[0] for word in _group]
    for _term in _terms:
        SYNONYMS[_term] = [other for other in _terms if other != _term]

_QUESTION_WORDS = "what|which|when|how|is|are|does|do|should|who|where|why|can|within"
_CLAUSE_SPLIT = re.compile(rf"\?|;|,?\s+and\s+(?=(?:{_QUESTION_WORDS})\b)", re.IGNORECASE)
_REFERS_BACK = re.compile(
    r"\b(it|its|them|they|those|(?:that|this|these) (?:drug|class|agent|medicine|treatment|one)s?)\b",
    re.IGNORECASE,
)
_LEAD_IN = frozenset(f"{_QUESTION_WORDS}|many|much|there|any".split("|"))
_PREPOSITIONS = frozenset("on in at from by within".split())
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.%/-]*")


def split_clauses(question: str) -> list[str]:
    """Split a question into the parts a planner would look up separately."""
    clauses: list[str] = []
    for part in _CLAUSE_SPLIT.split(question):
        part = part.strip(" ,.")
        if not part:
            continue
        # A fragment with almost no content ("and when?") belongs to the clause before it.
        if clauses and len(query_terms(part)) < 2:
            clauses[-1] = f"{clauses[-1]} and {part}"
        else:
            clauses.append(part)
    return clauses or [question.strip()]


def _phrase_in(tokens: list[str], phrase: list[str]) -> bool:
    size = len(phrase)
    return bool(size) and any(tokens[i:i + size] == phrase for i in range(len(tokens) - size + 1))


def mentions(text: str, keywords: list[str]) -> bool:
    """Whether the text uses any of a source's signal words."""
    tokens = tokenize(text, keep_stopwords=True)
    return any(_phrase_in(tokens, tokenize(keyword, keep_stopwords=True)) for keyword in keywords)


def entities_in(text: str, entities: dict[str, list[str]]) -> dict[str, list[str]]:
    """Known database values named in the text, per "table.column"."""
    tokens = tokenize(text, keep_stopwords=True)
    found: dict[str, list[str]] = {}
    for column, values in entities.items():
        hits = [v for v in values if _phrase_in(tokens, tokenize(v, keep_stopwords=True))]
        if hits:
            found[column] = hits
    return found


def _lookup_phrase(clause: str, spec: ToolSpec, named: dict[str, list[str]]) -> str:
    """The part of a database clause that says *which* item is meant.

    "How many vials of the first-line vasopressor are stocked in the emergency department"
    becomes "first-line vasopressor": the phrase the document library can resolve to a name.
    """
    keyword_tokens = {t for k in spec.keywords for t in tokenize(k, keep_stopwords=True)}
    item_table = next(iter(spec.entities), ".").split(".")[0]
    other_tokens = {
        token
        for column, values in named.items()
        if column.split(".")[0] != item_table
        for value in values
        for token in tokenize(value, keep_stopwords=True)
    }

    def norm(word: str) -> str:
        return (tokenize(word, keep_stopwords=True) or [""])[0]

    words = _WORD_RE.findall(clause)
    # "cost of X", "vials of X": the item is what follows the preposition.
    for position, word in enumerate(words[:-1]):
        if norm(word) in keyword_tokens and words[position + 1].lower() in {"of", "for"}:
            words = words[position + 2:]
            break
    kept: list[str] = []
    for word in words:
        if norm(word) in keyword_tokens:
            # "on the hospital formulary": drop the whole prepositional phrase.
            for back in range(len(kept) - 1, max(len(kept) - 4, -1), -1):
                if kept[back].lower() in _PREPOSITIONS:
                    del kept[back:]
                    break
            continue
        if norm(word) in other_tokens:
            continue
        kept.append(word)
    while kept and (kept[0].lower() in STOPWORDS or kept[0].lower() in _LEAD_IN):
        kept.pop(0)
    while kept and kept[-1].lower() in STOPWORDS:
        kept.pop()
    return " ".join(kept)


def _evidence_tokens(item: Evidence) -> set[str]:
    extra = f" {item.locator}" if item.kind == "documents" and item.locator else ""
    return set(tokenize(f"{item.text} {item.title}{extra}"))


def _covers(term: str, tokens: set[str], searched: set[str]) -> bool:
    """Whether text mentions a term, directly or through a synonym that was searched for.

    A synonym only counts once a query has actually used it. Otherwise evidence fetched by
    a poor query would be graded as if the right query had found it, and the retry that
    would fetch better evidence would never happen.
    """
    return term in tokens or any(
        other in tokens and other in searched for other in SYNONYMS.get(term, ())
    )


def best_sentences(
    evidence: list[Evidence],
    weights: dict[str, float],
    searched: set[str],
    *,
    limit: int = 2,
    floor: float = 0.75,
) -> list[tuple[str, str]]:
    """The sentences that best match the weighted terms, as (sentence, evidence id)."""
    total = sum(weights.values()) or 1.0
    candidates: list[tuple[float, int, int, str, str]] = []
    for rank, item in enumerate(evidence):
        for line in item.text.splitlines():
            for position, sentence in enumerate(split_sentences(line.removeprefix("- "))):
                tokens = set(tokenize(sentence))
                score = sum(w for term, w in weights.items() if _covers(term, tokens, searched)) / total
                if score > 0 and len(sentence.split()) >= 4:
                    candidates.append((score, rank, position, sentence, item.id))
    if not candidates:
        return []
    # A sentence must mention the question's most specific matched term, or it is a near miss.
    matched = {
        t for t in weights if any(_covers(t, set(tokenize(c[3])), searched) for c in candidates)
    }
    top = max(weights[t] for t in matched)
    subject = {t for t in matched if weights[t] >= 0.9 * top}
    candidates = [
        c for c in candidates if any(_covers(t, set(tokenize(c[3])), searched) for t in subject)
    ]
    best = max((c[0] for c in candidates), default=0.0)
    chosen: list[tuple[str, str]] = []
    for score, _, _, sentence, evidence_id in sorted(candidates, key=lambda c: (-c[0], c[1], c[2])):
        if score >= floor * best and sentence not in {s for s, _ in chosen}:
            chosen.append((sentence, evidence_id))
        if len(chosen) >= limit:
            break
    return chosen


def extractive_synthesis(results: list[SubQuestionResult], evidence: dict[str, Evidence]) -> Synthesis:
    """Assemble an answer from verbatim evidence: no model, nothing to pay for.

    Used by the heuristic model, and by the agent itself when the token or cost limit is
    reached before the final answer is written.
    """
    statements: list[DraftStatement] = []
    seen: set[str] = set()
    for result in results:
        if result.status != "answered":
            continue
        quoted = False
        for evidence_id in result.evidence_ids:
            item = evidence.get(evidence_id)
            if item is None:
                continue
            if item.kind == "database":
                lines = [item.text]
            else:
                lines = [
                    sentence
                    for line in item.text.splitlines()
                    for sentence in split_sentences(line.removeprefix("- "))
                    if sentence in result.finding
                ]
            for line in lines:
                quoted = True
                if (line, evidence_id) not in seen:
                    seen.add((line, evidence_id))
                    statements.append(
                        DraftStatement(
                            text=f"- {line}\n", evidence_ids=[evidence_id], quotes={evidence_id: [line]}
                        )
                    )
        if not quoted and result.finding and result.evidence_ids:
            statements.append(
                DraftStatement(text=f"- {result.finding}\n", evidence_ids=result.evidence_ids)
            )
    return Synthesis(statements=statements, abstained=not statements)


class HeuristicAgentModel:
    """Rule-based planner, query writer, grader and writer. See the module docstring."""

    name = "heuristic"

    def __init__(
        self,
        term_weights: Callable[[str], dict[str, float]] | None = None,
        *,
        sufficient_coverage: float = 0.5,
        sufficient_web_score: float = 0.5,
    ) -> None:
        # Inverse-document-frequency weights from the library, so the term naming the
        # condition outweighs words like "treatment". Uniform weights without a library.
        self._weights = term_weights or (lambda text: {term: 1.0 for term in query_terms(text)})
        self.sufficient_coverage = sufficient_coverage
        self.sufficient_web_score = sufficient_web_score

    # --- plan ---------------------------------------------------------------------------

    def plan(self, question: str, tools: list[ToolSpec], max_sub_questions: int) -> tuple[Plan, Usage]:
        specs = {tool.name: tool for tool in tools if tool.available}
        database, web = specs.get("database"), specs.get("web")
        default = "documents" if "documents" in specs else next(iter(specs), "documents")
        subs: list[SubQuestion] = []
        last_lookup: str | None = None

        def add(text: str, tool: str, depends_on: list[str], rationale: str) -> str:
            subs.append(
                SubQuestion(
                    id=f"q{len(subs) + 1}", text=text, tool=tool, depends_on=depends_on,
                    rationale=rationale,
                )
            )
            return subs[-1].id

        for clause in split_clauses(question):
            refers_back = bool(_REFERS_BACK.search(clause))
            if database and mentions(clause, database.keywords):
                named = entities_in(clause, database.entities)
                item_column = next(iter(database.entities), None)
                if item_column and named.get(item_column):
                    add(clause, "database", [], "Names an item the database holds.")
                    continue
                lookup = _lookup_phrase(clause, database, named)
                if len(query_terms(lookup)) >= 2 and not refers_back and "documents" in specs:
                    last_lookup = add(
                        f"What is the {lookup}?", "documents", [],
                        "The database is keyed by name, so the library must first say which "
                        "item is meant.",
                    )
                    add(clause, "database", [last_lookup], "Look up the item the previous step identified.")
                elif last_lookup:
                    previous = subs[-1]
                    if previous.tool == "database" and previous.depends_on == [last_lookup]:
                        subs[-1] = previous.model_copy(update={"text": f"{previous.text}; {clause}"})
                    else:
                        add(clause, "database", [last_lookup], "Look up the item an earlier step identified.")
                else:
                    add(clause, "database", [], "Asks for data only the database holds.")
            elif web and mentions(clause, web.keywords):
                depends = [last_lookup] if refers_back and last_lookup else []
                last_lookup = add(clause, "web", depends, "Asks for recent or outside information.")
            else:
                depends = [last_lookup] if refers_back and last_lookup else []
                last_lookup = add(clause, default, depends, "Clinical content the library should cover.")

        reasoning = (
            "Answered in one lookup."
            if len(subs) == 1
            else f"Split into {len(subs)} lookups, one per part of the question."
        )
        return Plan(reasoning=reasoning, sub_questions=subs[:max_sub_questions]), Usage()

    # --- formulate ----------------------------------------------------------------------

    def formulate(
        self,
        question: str,
        sub_question: SubQuestion,
        tool: ToolSpec,
        findings: dict[str, str],
        attempts: list[Attempt],
        alternatives: list[ToolSpec] | None = None,
    ) -> tuple[ToolCall, Usage]:
        # The rules never switch source on a retry, so ``alternatives`` is unused here.
        context = " ".join(findings[d] for d in sub_question.depends_on if d in findings)
        if tool.name == "database":
            return self._database_call(sub_question, tool, context, attempts), Usage()

        if not attempts:
            # Carry the concrete terms an earlier step found into a dependent search.
            known = set(query_terms(sub_question.text))
            carried = [t for t in query_terms(context) if t not in known][:6]
            return ToolCall(tool=tool.name, query=" ".join([sub_question.text, *carried]), sql=None), Usage()

        # Retry: swap the terms the evidence missed for their synonyms.
        last = attempts[-1]
        missing = set(last.grade.missing) if last.grade else set()
        terms: list[str] = []
        swapped = False
        for term in query_terms(last.call.query):
            replacements = SYNONYMS.get(term, []) if term in missing else []
            swapped = swapped or bool(replacements)
            for replacement in replacements or [term]:
                if replacement not in terms:
                    terms.append(replacement)
        if not swapped:
            # Nothing new to try. Returning the same call tells the agent to stop retrying.
            return last.call, Usage()
        return ToolCall(tool=tool.name, query=" ".join(terms), sql=None), Usage()

    def _database_call(
        self, sub_question: SubQuestion, tool: ToolSpec, context: str, attempts: list[Attempt]
    ) -> ToolCall:
        named = entities_in(sub_question.text, tool.entities)
        item_column = next(iter(tool.entities), None)
        item_table = (item_column or ".").split(".")[0]
        if item_column and not named.get(item_column):
            # The item is not named in the sub-question: take it from what earlier steps found.
            from_context = entities_in(context, tool.entities)
            for column, values in from_context.items():
                if column.split(".")[0] == item_table or column.split(".")[1] == item_column.split(".")[1]:
                    named.setdefault(column, values)
            if from_context.get(item_column):
                # A name is more specific than a class: don't let a class filter contradict it.
                named = {
                    column: values
                    for column, values in named.items()
                    if column.split(".")[1] == item_column.split(".")[1]
                    or column.split(".")[0] != item_table
                }
        if not named:
            return ToolCall(tool="database", query=sub_question.text, sql=None)

        question_tokens = set(tokenize(sub_question.text))
        tables: dict[str, dict[str, list[str]]] = {}
        for column, values in named.items():
            table, _, name = column.partition(".")
            tables.setdefault(table, {})[name] = values

        def affinity(table: str) -> int:
            words = set(tokenize(table.replace("_", " "))) | {
                token
                for line in (tool.db_schema or "").split(f"CREATE TABLE {table}")[1:2]
                for token in tokenize(line.split(");")[0].replace("_", " "))
            }
            return sum(
                1 for q in question_tokens for w in words
                if len(q) >= 4 and len(w) >= 4 and (q.startswith(w) or w.startswith(q))
            )

        table = max(tables, key=lambda t: (len(tables[t]), affinity(t)))
        conditions = tables[table]
        if attempts and len(conditions) > 1:
            # Retry after an empty result: keep only the most specific filter.
            first = next(iter(conditions))
            conditions = {first: conditions[first]}
        where = " AND ".join(
            f"lower({column}) IN ("
            + ", ".join("'" + value.lower().replace("'", "''") + "'" for value in values)
            + ")"
            for column, values in conditions.items()
        )
        return ToolCall(
            tool="database", query=sub_question.text, sql=f"SELECT * FROM {table} WHERE {where}"
        )

    # --- grade --------------------------------------------------------------------------

    def grade(
        self, sub_question: SubQuestion, call: ToolCall, evidence: list[Evidence]
    ) -> tuple[Grade, Usage]:
        if not evidence:
            return Grade(verdict="weak", reason="Nothing was retrieved.", missing=[], finding="", evidence_ids=[]), Usage()

        if call.tool == "database":
            rows = evidence[:5]
            return Grade(
                verdict="sufficient",
                reason=f"The query returned {len(evidence)} row(s).",
                missing=[],
                finding=" | ".join(item.text for item in rows),
                evidence_ids=[item.id for item in rows],
            ), Usage()

        # Grade against the sub-question, not the rewritten query: a rewrite that drops the
        # hard part of the question must not make weak evidence look sufficient.
        weights = self._weights(sub_question.text)
        total = sum(weights.values()) or 1.0
        searched = set(query_terms(call.query))
        scored = []
        for item in evidence:
            tokens = _evidence_tokens(item)
            matched = [term for term in weights if _covers(term, tokens, searched)]
            scored.append((sum(weights[t] for t in matched) / total, matched, item))
        best, _, _ = max(scored, key=lambda s: s[0])
        covered = {term for _, matched, _ in scored for term in matched}
        missing = [term for term in weights if term not in covered]

        relevant = best >= self.sufficient_coverage
        if call.tool == "web":
            relevant = relevant and max(item.score for item in evidence) >= self.sufficient_web_score
        if not relevant:
            return Grade(
                verdict="weak",
                reason=f"The best result covers {best:.0%} of the sub-question's key terms.",
                missing=missing or [t for t in weights if t not in scored[0][1]],
                finding="",
                evidence_ids=[],
            ), Usage()

        eligible = [item for share, _, item in scored if share >= 0.8 * best]
        sentences = best_sentences(eligible, weights, searched)
        if not sentences:
            return Grade(
                verdict="weak", reason="No sentence in the results addresses the sub-question.",
                missing=missing, finding="", evidence_ids=[],
            ), Usage()
        return Grade(
            verdict="sufficient",
            reason=f"The best result covers {best:.0%} of the sub-question's key terms.",
            missing=[],
            finding=" ".join(sentence for sentence, _ in sentences),
            evidence_ids=list(dict.fromkeys(evidence_id for _, evidence_id in sentences)),
        ), Usage()

    # --- synthesize ---------------------------------------------------------------------

    def synthesize(
        self, question: str, results: list[SubQuestionResult], evidence: dict[str, Evidence]
    ) -> tuple[Synthesis, Usage]:
        return extractive_synthesis(results, evidence), Usage()

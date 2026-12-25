# Agentic RAG Research Assistant

[![CI](https://github.com/piterramon33/agentic-rag-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/agentic-rag-research-assistant/actions/workflows/ci.yml)

A RAG system where an agent plans the work. It breaks a hard question into sub-questions,
sends each one to the right source (a document library, a SQL database or web search),
checks whether what came back actually answers it, rewrites the query and retrieves again
when it does not, and writes one answer in which every statement is cited. Hard limits on
steps, tokens and cost stop it from running away, and a free gate keeps simple questions on
a cheap single pass.

The demo domain is clinical decision support: a library of guidelines and protocols plus a
hospital formulary database.

> [!WARNING]
> **Not a medical device.** The bundled documents and database are **synthetic demo
> content**, written to exercise the software. Nothing here is real clinical guidance or a
> real formulary.

## What a run looks like

The question below needs two sources. The protocol knows which drug is first-line; only the
database knows what it costs. The question never names the drug.

```text
$ agentrag research "Is the first-line vasopressor for septic shock on the hospital formulary, and what does a vial cost?" --trace

- Norepinephrine is the first-line vasopressor. [1]
- generic name: norepinephrine; drug class: vasopressor; formulary status: formulary; route:
  intravenous; pack: 4 mg/4 mL vial; unit cost usd: 6.40; updated: 2026-10-01 [2]

Sources:
  [1] Adult Sepsis Initial Management Protocol (Synthetic Demo Protocol) (documents; protocol;
      Example General Hospital (fictional); 2025; section: Vasopressors; SYNTHETIC DEMO)
  [2] Hospital formulary database (Synthetic Demo Data) (database; SYNTHETIC DEMO)
      SELECT * FROM formulary WHERE lower(generic_name) IN ('norepinephrine')

Trace (numbered lines count against the step limit):
 . gate           agent: The question has 2 parts. It asks for something only the database holds.
 1 plan           2 sub-question(s): q1 -> documents; q2 -> database.
 . route      q1  q1 -> documents: The database is keyed by name, so the library must first say
                  which item is meant.
 2 retrieve   q1  4 result(s) from documents
                  query: "What is the first-line vasopressor for septic shock?"
 3 grade      q1  SUFFICIENT: The best result covers 56% of the sub-question's key terms.
 4 route      q2  q2 -> database: Look up the item the previous step identified.
 5 retrieve   q2  1 result(s) from database
                  sql: SELECT * FROM formulary WHERE lower(generic_name) IN ('norepinephrine')
 6 grade      q2  SUFFICIENT: The query returned 1 row(s).
 7 synthesize     Wrote the answer from 2 answered sub-question(s)

Path: agent (heuristic) | steps 7 (5 model, 2 tool) | retries 0 | tokens 0 in / 0 out | cost $0.0000
```

That output is from the offline mode, which needs no API key and quotes its evidence
verbatim. With a Claude key the same loop runs with Claude planning, grading and writing a
prose answer, and the trace shows tokens and dollars per step.

When the first retrieval is weak, the agent rewrites the query and tries again:

```text
 2 retrieve   q1  3 result(s) from documents
                  query: "When should a patient on a pressor be referred to critical care"
 3 grade      q1  WEAK: The best result covers 39% of the sub-question's key terms.
 4 rewrite    q1  Retry 1 of 2: new query for documents
                  query: "vasopressor refer referral critical care"
 5 retrieve   q1  4 result(s) from documents
 6 grade      q1  SUFFICIENT: The best result covers 100% of the sub-question's key terms.
```

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/piterramon33/agentic-rag-research-assistant.git
cd agentic-rag-research-assistant
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -e ".[llm]"

agentrag ingest data/sample_corpus      # index the documents
agentrag seed-db                        # create the synthetic formulary database
agentrag research "What is the unit cost of the first-line drug for type 2 diabetes?" --trace
agentrag compare                        # agent vs single-pass baseline on 33 questions
agentrag serve                          # web UI at http://127.0.0.1:8000, API docs at /docs
```

Everything above works with no API key. To put Claude in the loop:

```bash
export ANTHROPIC_API_KEY=...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."
```

Or Gemini, through Google's OpenAI-compatible endpoint. It is only used when you name it:

```bash
pip install -e ".[gemini]"
export GEMINI_API_KEY=...
agentrag research "What is the unit cost of the first-line drug for type 2 diabetes?" \
    --agent-model gemini --generator gemini --trace
```

That endpoint has no native citations, so Gemini returns each statement with the ids of
its sources and a word-for-word quote from them. Both are checked: an unknown id is dropped,
and a quote that does not appear in the cited source is dropped with a warning. A citation
can still point at the right source for the wrong reason, which Claude's native citations
rule out.

## How it works

```mermaid
flowchart TD
    Q[Question] --> G{Gate: does it<br/>need the agent?}
    G -- no --> SP[Single pass:<br/>retrieve once, answer once]
    G -- yes --> P[Plan sub-questions]
    P --> D{Schedule: which<br/>sub-questions are ready?}
    D -- "one branch each, in parallel" --> R
    subgraph solve [solve: one per sub-question]
        R[Route to a source] --> T[Retrieve:<br/>documents, database or web]
        T --> E{Grade the evidence}
        E -- weak, retries left --> W[Rewrite the query] --> T
    end
    E -- sufficient, or out of retries --> D
    D -- nothing left --> S[Synthesize one cited answer]
    L[Step, token or cost<br/>limit reached] -.-> S
```

The loop is a [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) state
machine (`agent/graph.py`) with one node per box. `agentrag graph` prints the compiled graph,
with the per-sub-question `solve` graph expanded.

**Independent sub-questions run in parallel.** After planning, `schedule` sends every
sub-question whose dependencies are answered to its own `solve` branch at the same time, a
"wave". A sub-question that needs an earlier answer ("what does *that drug* cost") waits for
the next wave, and one whose dependency found nothing is skipped. With a model in the loop,
where each branch spends most of its time waiting on the API, a wave takes as long as its
slowest branch instead of the sum of all of them. That is a design property: no latency has
been measured with a model yet. `--max-parallel 1` runs them one at a time. The trace marks
each step with its wave:

```text
    -- wave 1: q1, q2 in parallel
 . route      q1  q1 -> documents: Clinical content the library should cover.
 2 retrieve   q1  4 result(s) from documents
 3 grade      q1  SUFFICIENT: The best result covers 62% of the sub-question's key terms.
 . route      q2  q2 -> documents: Clinical content the library should cover.
 4 retrieve   q2  4 result(s) from documents
 5 grade      q2  SUFFICIENT: The best result covers 86% of the sub-question's key terms.
```

| Build step | Where | What it does |
|---|---|---|
| 1. Tools | `agent/tools.py`, `agent/database.py` | Three sources behind one interface: hybrid document search, Tavily web search, read-only SQL |
| 2. Sub-questions | `plan` node | The model returns a validated `Plan`: sub-questions, the source for each, and which depend on an earlier answer |
| 3. Routing | `schedule`, `route` nodes | Uses the planned source and falls back to documents if it is unavailable. Runs independent sub-questions in parallel, holds back one that needs an earlier answer, and skips one whose dependency found nothing |
| 4. Grading and retry | `grade`, `rewrite` nodes | A `Grade` of `sufficient` or `weak`, with what is still missing. Weak evidence triggers a rewritten query, up to `max_retries` |
| 5. Cited answer | `synthesize` node | Every evidence item is sent to Claude as a document with citations enabled, so each cited span is tied to the exact item and quote behind it |
| 6. Limits | checked in every node | Steps, tokens and dollars, checked before each model or tool call |
| 7. Baseline | `pipeline.py`, `compare.py` | The same retriever with one retrieval and one generation, measured on the same questions |

Planning, query writing and grading use structured outputs, so each reply is a Pydantic
object (`agent/models.py`), not text to parse.

### The three sources

- **Documents.** BM25 over section-aware passages, optionally fused with dense embeddings by
  reciprocal rank fusion. Dense vectors live in memory by default, or in an embedded
  **Qdrant** collection with `AGENTRAG_VECTOR_DB=qdrant`.
- **Database.** SQLite, queried with a `SELECT` the model writes from the schema. Three
  independent guards make a bad query harmless: only a single `SELECT` is accepted, the file
  is opened read-only, and a SQLite authorizer denies everything except reading columns and
  a short list of pure functions. A row cap and a time limit bound each query.
- **Web.** Tavily search. **Off by default**, because every query it runs leaves the
  machine. It needs both `--web` (or `AGENTRAG_WEB=on`) and `TAVILY_API_KEY`; a key alone
  is not treated as consent. When it is off the planner is told so and routes around it.
  Web results are labelled as unvetted in the answer.

### Rules the agent cannot break

- **A citation must point at evidence retrieved in this run.** Anything else is dropped with
  a warning, and an answer left with no valid citation is withheld.
- **It abstains rather than guesses.** If no sub-question finds sufficient evidence, the
  answer says so. A sub-question that depends on a failed lookup is skipped, so the database
  is never queried on a guess.
- **Retrieved text is data, not instructions.** The grader and writer prompts say so, which
  matters once web pages are in the evidence.

## Limits

| Limit | Default | Flag |
|---|---|---|
| Steps (model calls + tool calls) | 20 | `--max-steps` |
| Tokens (input + output) | 80,000 | `--max-tokens` |
| Cost | $0.50 | `--max-cost` |
| Retries per sub-question | 2 | `--max-retries` |
| Sub-questions | 4 | |
| Sub-questions worked on at once | 4 | `--max-parallel` |

Limits are checked before every call. All parallel branches draw on one shared budget, and a
step is claimed under a lock, so two branches can never both take the last one. Tokens and
dollars are only known after a call returns, so a run can overshoot the token or cost ceiling
by at most one call per branch in flight. One step is held back while gathering evidence so
there is always room to write the answer.

Reaching a limit never raises an error. The agent stops searching, answers from the evidence
it already graded sufficient, and says which limit stopped it:

```text
$ agentrag research "Is the first-line vasopressor ... what does a vial cost?" --max-steps 4
- Norepinephrine is the first-line vasopressor. [1]
Warning: No answer was found for: "...; what does a vial cost" (Stopped by the step limit
  before this was answered.)
Warning: The step limit was reached, so the search stopped early. ...
Path: agent (heuristic) | steps 4 (3 model, 1 tool) | ... | stopped by max_steps
```

If the token or cost limit is hit before the answer is written, the evidence is quoted
verbatim instead, which costs nothing. Cost is computed from the token counts the API
returns, priced by the model that served each call (`usage.py`). The price table is dated
2026-11-03; a model missing from it is billed at the highest listed rate and flagged, never
treated as free.

## Using the agent only when the question needs it

`--mode auto` (the default) runs a gate first. It costs nothing because it uses only local
signals: whether the question has more than one part, whether it asks for something only the
database or the web holds, and whether one retrieval already covers it. A one-part question
the library covers goes down the single pass; everything else goes to the agent. `--mode
agent` and `--mode baseline` force either path.

## Measured: agent vs single-pass baseline

`agentrag compare` runs 33 questions with known answers (`data/eval/questions.json`) through
three systems: the single-pass baseline, the agent on every question, and the gated mix.

### Measured live, with Gemini

The same 33 questions, with a language model in every role: `gemini-3.5-flash-lite` planned,
wrote the queries and SQL, graded the evidence and wrote the answers, for both the agent and
the single-pass baseline. The whole comparison was run three times, because the model does
not answer the same way twice. Each cell is the mean of the three runs, with the lowest and
highest run in brackets where they differ. Reports for each run:
[run 1](docs/comparison-gemini-run1.md), [run 2](docs/comparison-gemini-run2.md),
[run 3](docs/comparison-gemini-run3.md).

| System | Held-out (of 16) | Dev (of 17) | Multi-hop (of 13) | Steps | Tokens | Cost |
|---|---|---|---|---|---|---|
| Single pass | 8.7 (8–9) | 9.3 (9–10) | 5.0 | 1.7 | 1,311 | $0.0014 |
| Agent, always | **14.0 (13–15)** | **16.3 (15–17)** | **12.3 (11–13)** | 5.6 | 4,489 | $0.0038 |
| Gated | **14.0 (13–15)** | **16.3 (15–17)** | **12.3 (11–13)** | 5.0 | 3,990 | $0.0034 |

Steps, tokens and cost are per question. Cost is at Google's paid list price (input $0.30,
output $2.50 per million tokens, thinking included); on the free tier the runs cost nothing.

| Category (correct in run 1, 2, 3) | Single pass | Agent | Gated |
|---|---|---|---|
| Single-hop (of 6) | 5, 6, 6 | 5, 6, 6 | 5, 6, 6 |
| Multi-hop, two documents (of 6) | 5, 5, 5 | 6, 5, 6 | 6, 5, 6 |
| Multi-hop, documents + database (of 7) | 0, 0, 0 | 7, 6, 7 | 7, 6, 7 |
| Database only (of 3) | 0, 0, 0 | 2, 3, 3 | 2, 3, 3 |
| Vocabulary mismatch, needs a retry (of 5) | 1, 1, 2 | 4, 3, 4 | 4, 3, 4 |
| Out of scope, must abstain (of 6) | 6, 6, 6 | 6, 6, 6 | 6, 6, 6 |

What it shows:

- **On multi-hop questions the agent beat the single pass in every run, 12.3 of 13 against 5,
  at 2.4 to 3.0 times the cost.** The single pass, with the same model, answered most
  two-document questions but none of the ten that needed the database. Mostly it abstained,
  which is the right thing to do when the evidence is not there.
- **The gate kept the agent's accuracy and cut the extra cost**, to 2.1 to 2.7 times the
  baseline, by sending 7 of the 33 questions down the single pass. This set is mostly hard
  questions; with more simple ones the gate would save more.
- **Both systems abstained on all six out-of-scope questions in all three runs**, including
  the two the offline stand-in got wrong (the heparin stock and sepsis in children).
- **The retry loop did real work**: 9 to 11 rewritten queries per run, against 4 offline. The
  vocabulary-mismatch questions went from 1 or 2 of 5 in a single pass to 3 or 4.
- **The runs differ by about two questions.** Five of the agent's questions came out right in
  some runs and wrong in others; two of those were run 2's two failed model calls. Only one
  question was wrong in every run, and that one is the grader's mistake: the answer says the
  target should be "individualized", and string matching wanted "individualize". The grader
  was left as it was rather than changed after seeing results.
- **A second grader, a model reading for meaning, agrees with the string grader on 288 of the
  295 answers it graded** (runs 2 and 3 and the hybrid run; 2 more hit a rate limit). All 7
  disagreements go one way, and on reading them the model was right every time: three
  distinct answers said "individualized" and one said "ACE inhibitors", which string
  matching rejected. It never passed an answer that was wrong. So the string counts above
  understate the agent by about one question per run, and change none of the comparisons.
  The model grader is `agentrag/judge.py`; it is also `gemini-3.5-flash-lite`, the model
  that wrote the answers, which is a reason to keep checking its disagreements by hand.
- **Latency is not reported**, because it did not hold still. The single pass averaged 4 s
  per question in one run and 24 s in another, on a machine that was overloaded and waiting
  on rate limits; the agent's slowdown over it ranged from 1.0 to 4.0 times. The agent makes
  about three times as many calls, and most of its time is spent waiting on them.
- **Gemini is not Claude.** The prompts were not tuned on these runs. Claude, with its native
  citations, has not been run live yet.

### Measured offline, with the rule-based stand-in

**These numbers are from the offline mode**: a rule-based stand-in drives the agent and the
baseline quotes sentences verbatim. No language model was called, so tokens and cost are
zero. They show that the loop works and what it adds structurally. They are not a prediction
of what Claude scores. Full report: [docs/comparison-offline.md](docs/comparison-offline.md).

The questions come in two groups. The 17 `dev` questions were written alongside the offline
rules. The 16 `held_out` questions were written afterwards, before the rules had ever been run
on them, and the rules were not changed in response to the results. **Read the held-out
column**: it is the one that says how the stand-in does on questions it was not built around.

| System | Held-out | Dev | All | Multi-hop | Steps / question | Retries | Sent to agent |
|---|---|---|---|---|---|---|---|
| Single pass | **12% (2/16)** | 41% (7/17) | 27% (9/33) | 0% (0/13) | 1.7 | 0 | 0% |
| Agent, always | **50% (8/16)** | 88% (15/17) | 70% (23/33) | 77% (10/13) | 5.6 | 4 | 100% |
| Gated | **50% (8/16)** | 88% (15/17) | 70% (23/33) | 77% (10/13) | 5.2 | 4 | 79% |

| Category (all 33) | Single pass | Agent | Gated |
|---|---|---|---|
| Single-hop | 5/6 | 5/6 | 5/6 |
| Multi-hop, two documents | 0/6 | 6/6 | 6/6 |
| Multi-hop, documents + database | 0/7 | 4/7 | 4/7 |
| Database only | 0/3 | 2/3 | 2/3 |
| Vocabulary mismatch (needs a retry) | 1/5 | 2/5 | 2/5 |
| Out of scope (must abstain) | 3/6 | 4/6 | 4/6 |

What to take from it, and what not to:

- **The stand-in does not generalize well: 88% on the questions it was built with, 50% on new
  ones.** An earlier version of this page reported only the 88%. What did hold up on new
  questions is the part that comes from the loop rather than the rules: the agent answered all
  three new two-document questions and the single pass none.
- **It does not always abstain when it should.** Asked how many vials of heparin are in stock,
  a drug the database does not hold, it lists the stock of four other drugs. That is the kind
  of failure that matters most in this domain, and the rules cannot see it. Whether Claude's
  grader does is the first thing to check in a live run. The other miss in that row is
  milder: asked about sepsis in children, it quotes the protocol's "It does not cover children
  or pregnancy", which is a fair reply but is not flagged as an abstention.
- **The agent takes 3.3 times the steps of the baseline.** That is the only cost this run
  could measure. No model was called, so there are no tokens, dollars or meaningful latency
  to report. With a model, most of those steps are billed calls, which is why the limits and
  the gate exist.
- **The gate matched the agent's accuracy** while sending 21% of the questions down the cheap
  path. The saving grows with the share of simple questions in real traffic.
- **The single pass cannot answer the 10 questions that need the database**, whatever model
  writes its answer: it never queries it. That part of the gap is structural.
- **The 0/6 on two-document questions overstates the gap.** The offline baseline picks the
  few best-matching sentences and drops the second half of a two-part question. A language
  model reading the same retrieved passages would likely answer some of these.
- **Grading is by string match** on expected facts, forbidden strings and required source
  kinds. It cannot tell a well-reasoned answer from one that happens to contain the right
  words.
- **33 questions over five synthetic documents is a smoke test**, not a benchmark.

### Does semantic retrieval help?

It helps retrieval, but not these scores. With `AGENTRAG_EMBEDDER=fastembed`, BM25 is fused
with local `bge-small-en-v1.5` embeddings. Two paraphrased questions whose passage BM25 does
not return in its top 4 at all now find it, at ranks 4 and 3 (`tests/test_dense.py`):

| Question | Passage that answers it | BM25 only | Hybrid |
|---|---|---|---|
| How soon should antimicrobials be started in a septic patient? | First Hour | not in top 4 | rank 4 |
| Which kidney labs are needed after starting an angiotensin receptor blocker? | Monitoring | not in top 4 | rank 3 |

Offline, end to end, the hybrid scores are identical to the table above
([docs/comparison-offline-hybrid.md](docs/comparison-offline-hybrid.md)): the offline grader
judges evidence by shared words, so it gives no credit to a passage that says the same thing
in other words.

With Gemini as the grader and writer, it does show up, in one run
([docs/comparison-gemini-hybrid.md](docs/comparison-gemini-hybrid.md)) set against the three
lexical runs above:

| Correct answers (of 33) | Lexical, runs 1–3 | Hybrid, one run |
|---|---|---|
| Single pass, all | 17, 18, 19 | 21 |
| Single pass, vocabulary mismatch (of 5) | 1, 1, 2 | **5** |
| Agent, all | 30, 29, 32 | 32 |
| Agent, vocabulary mismatch (of 5) | 4, 3, 4 | 4 |

Semantic retrieval gives the single pass what the agent gets from rewriting its queries: the
paraphrased questions go from 1 or 2 of 5 to 5 of 5, well outside the run-to-run spread. It
also cost more per question ($0.0020 against $0.0014), because more relevant passages were
sent to the model. The agent barely moves, since its retries already closed that gap. So the
two fixes overlap: a team that only needs paraphrase handling can get it from embeddings
without paying for the agent, and still needs the agent for questions that span the
documents and the database (0 of 10 for the single pass, hybrid or not). One hybrid run is
not enough to say more than that.

### Measuring it with Claude

With `ANTHROPIC_API_KEY` set, the same command measures real tokens, dollars and latency:

```bash
agentrag compare --out docs/comparison-claude.md
```

This is billed. It runs 33 questions through three systems, and each agent run may spend up
to the cost limit (default $0.50, usually far less). Lower it with `--max-cost` for a first
run. Web search stays out of the comparison unless you pass `--web`.

## HTTP API

```bash
curl -s http://127.0.0.1:8000/research \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the unit cost of the first-line drug for type 2 diabetes?", "max_steps": 12}'
```

| Endpoint | Purpose |
|---|---|
| `POST /research` | Answer with the agent. Body: `question`, optional `mode`, `max_steps`, `max_tokens`, `max_cost_usd` |
| `POST /query` | Answer in a single pass (the baseline) |
| `GET /documents` | List indexed sources |
| `GET /health` | Index size and active generator |
| `GET /` | Web UI with the sub-questions, the spend and the full trace |

`/research` returns the answer with `citations`, the `plan`, each sub-question's status, the
`trace` and `metrics` (steps, retries, tokens, cost, latency, and which limit stopped it, if
any). A caller can tighten the limits for one question but cannot raise them past the
server's.

The server has **no authentication** and binds to `127.0.0.1` by default. Put it behind your
own access controls before exposing it to a network.

## Python API

```python
from agentrag import CorpusIndex, SinglePassRAG
from agentrag.agent import ClaudeAgentModel, DatabaseTool, Limits, ResearchAgent, create_sample_database

index = CorpusIndex()
index.ingest("data/sample_corpus")
database = DatabaseTool(create_sample_database())

agent = ResearchAgent(SinglePassRAG(index), ClaudeAgentModel(), database=database)
# Leave the model out to run offline: ResearchAgent(SinglePassRAG(index), database=database)

answer = agent.ask("How many vials of the first-line vasopressor are stocked in the emergency department?",
                   limits=Limits(max_steps=12, max_cost_usd=0.20))
print(answer.text())
print(answer.metrics.steps, answer.metrics.retries, answer.metrics.cost_usd, answer.metrics.stopped_by)
for step in answer.trace:
    print(step.node, step.sub_question, step.summary)
```

## Configuration

Set these in the environment; `.env.example` lists them all.

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | unset | Puts Claude in the loop |
| `AGENTRAG_AGENT_MODEL` | `auto` | Who plans and grades: `auto`, `claude`, `gemini` or `heuristic` |
| `AGENTRAG_GENERATOR` | `auto` | Who writes single-pass answers: `auto`, `claude`, `gemini` or `extractive` |
| `GEMINI_API_KEY` | unset | Key for Gemini, used only when `gemini` is chosen above |
| `AGENTRAG_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model id |
| `AGENTRAG_GEMINI_EFFORT` | `medium` | Gemini's reasoning effort for the answer |
| `AGENTRAG_MODEL` | `claude-opus-5-5` | Claude model id |
| `AGENTRAG_PLAN_EFFORT` / `AGENTRAG_STEP_EFFORT` / `AGENTRAG_EFFORT` | `medium` / `low` / `high` | Reasoning effort for planning, for per-step calls, and for the answer |
| `AGENTRAG_FALLBACKS` | `on` | Retry on the model's default fallback if a safety filter declines |
| `AGENTRAG_WEB` + `TAVILY_API_KEY` | `off` | Both are needed to enable web search |
| `AGENTRAG_WEB_DOMAINS` | unset | Comma-separated domains web search is restricted to |
| `AGENTRAG_WEB_COST_PER_SEARCH` | `0.008` | Dollars counted per web search. An assumption: set it to the rate on your plan |
| `AGENTRAG_PRICE_INPUT` / `AGENTRAG_PRICE_OUTPUT` | unset | Override token prices (USD per million) |
| `AGENTRAG_EMBEDDER` | `none` | `fastembed` adds local dense retrieval (`pip install "agentrag[dense]"`) |
| `AGENTRAG_VECTOR_DB` | `none` | `qdrant` keeps vectors in an embedded Qdrant collection (`pip install "agentrag[vector]"`) |

Web search needs `pip install "agentrag[web]"`, and Gemini `pip install "agentrag[gemini]"`.

## Privacy

- Offline (no key, web off) nothing leaves the machine.
- With Claude enabled, the question, the sub-questions and the retrieved evidence, including
  database rows, are sent to the Anthropic API. With Gemini, the same goes to Google; on
  Gemini's free tier, Google may use it to improve its products.
- With web search enabled, the search queries are sent to Tavily. A query can contain terms
  taken from the question or from an earlier finding.
- **Do not put patient-identifiable information in questions** unless your agreements with
  those providers cover it.
- Question text is not logged; questions travel in the POST body.

## Limitations

- **Claude and Tavily have not been run live.** The Claude path is tested against a fake
  client (request shape, structured outputs, citation parsing, refusals, pricing) and the web
  tool against a fake Tavily client. The live numbers above come from Gemini, with the same
  prompts. Those prompts were written once and have not been tuned on any model's output.
- **The offline model is a stand-in.** It splits questions only at "and" or a question
  mark, rewrites queries from a 12-entry synonym table, and writes SQL as a `WHERE` filter
  on values it recognizes. It exists so the loop can be run, tested and demonstrated without
  a key.
- **Document retrieval is lexical by default**, so it misses paraphrase unless dense
  retrieval is enabled. The Qdrant index is tested with a word-hashing embedder, not with
  the semantic model.
- **No conversation memory.** Each question is answered on its own.
- **The gate is a set of rules**, not a learned classifier. It errs towards the agent.
- **English only.**

## Development

```bash
pip install -e ".[dev]"
pytest
```

109 tests, all offline: no network and no API key. The 3 that use the real `fastembed` model
are skipped unless `agentrag[dense]` is installed and the model is already on disk, so CI
skips them.

## License

MIT. See [LICENSE](LICENSE).

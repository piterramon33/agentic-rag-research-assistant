"""Command line.

``agentrag ingest``    index documents
``agentrag seed-db``   create the synthetic sample database
``agentrag research``  answer with the agent (or a single pass when that is enough)
``agentrag compare``   measure the agent against the single-pass baseline
``agentrag ask``       answer in a single pass (the baseline on its own)
``agentrag graph``     print the agent's graph as a Mermaid diagram
``agentrag docs``      list indexed documents
``agentrag serve``     run the HTTP API and web UI
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from .agent.claude import AgentModelError
from .agent.database import DEFAULT_DB_PATH, create_sample_database
from .agent.models import Limits
from .agent.report import format_answer
from .agent.runner import open_agent
from .compare import DEFAULT_QUESTIONS, load_questions, run_comparison, to_markdown
from .generation import GenerationError
from .index import DEFAULT_INDEX_PATH, CorpusIndex
from .models import Answer, DocType
from .pipeline import open_rag


def _load_index(path: Path) -> CorpusIndex:
    if not path.exists():
        sys.exit(f"No index at {path}. Build one first: agentrag ingest <folder-of-documents>")
    return CorpusIndex.load(path)


def _cmd_ingest(args: argparse.Namespace) -> None:
    source = Path(args.path)
    if not source.exists():
        sys.exit(f"Not found: {source}")
    index = CorpusIndex.load(args.index) if args.index.exists() and not args.rebuild else CorpusIndex()
    added = index.ingest(source, max_words=args.chunk_words)
    if not added:
        sys.exit(f"No supported documents (.md, .txt, .pdf) found under {source}")
    index.save(args.index)
    for document in added:
        print(f"  + [{document.doc_type.value}] {document.title}")
    print(
        f"Indexed {len(added)} document(s). Index now holds {len(index.documents)} document(s), "
        f"{len(index.chunks)} passages -> {args.index}"
    )


def _print_answer(answer: Answer) -> None:
    width = 96
    print()
    for line in answer.text().splitlines():
        print(textwrap.fill(line, width, subsequent_indent="  ") if line.strip() else "")
    confidence = answer.confidence
    print(f"\nConfidence: {confidence.label.replace('_', ' ').upper()} ({confidence.score:.2f})")
    for name, value in confidence.components.items():
        print(f"  {name:<18} {value:.2f}  (weight {confidence.weights.get(name, 0):.2f})")
    for reason in confidence.rationale:
        print(textwrap.fill(reason, width, initial_indent="  - ", subsequent_indent="    "))
    if answer.citations:
        print("\nSources:")
        for citation in answer.citations:
            details = [citation.doc_type.value.replace("_", " ")]
            details += [str(v) for v in (citation.organization, citation.year) if v]
            if citation.section:
                details.append(f"section: {citation.section}")
            if citation.page:
                details.append(f"p. {citation.page}")
            if citation.synthetic:
                details.append("SYNTHETIC DEMO")
            print(f"  [{citation.number}] {citation.title} ({'; '.join(details)})")
            if citation.url:
                print(f"      {citation.url}")
    elif answer.retrieved:
        print("\nClosest passages (not used as evidence):")
        for item in answer.retrieved[:3]:
            print(f"  - {item.document.title} (question coverage {item.query_coverage:.0%})")
    for warning in answer.warnings:
        print(textwrap.fill(f"Warning: {warning}", width, subsequent_indent="  "))
    print(f"\nGenerator: {answer.generator}")
    print(textwrap.fill(answer.disclaimer, width))


def _cmd_ask(args: argparse.Namespace) -> None:
    if not args.index.exists():
        sys.exit(f"No index at {args.index}. Build one first: agentrag ingest <folder-of-documents>")
    try:
        rag = open_rag(args.index, args.generator, top_k=args.top_k)
        answer = rag.ask(
            args.question,
            doc_types=[DocType(t) for t in args.doc_type] if args.doc_type else None,
            min_year=args.min_year,
        )
    except (GenerationError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    if args.json:
        print(answer.model_dump_json(indent=2))
    else:
        _print_answer(answer)


def _cmd_docs(args: argparse.Namespace) -> None:
    index = _load_index(args.index)
    for document in sorted(index.documents.values(), key=lambda d: d.title.lower()):
        flag = " [synthetic demo]" if document.synthetic else ""
        print(f"{document.doc_type.value:<15} {document.year or '----'}  {document.title}{flag}")
    print(f"{len(index.documents)} document(s), {len(index.chunks)} passages")


def _limits(args: argparse.Namespace) -> Limits:
    defaults = Limits()
    return Limits(
        max_steps=args.max_steps or defaults.max_steps,
        max_tokens=args.max_tokens or defaults.max_tokens,
        max_cost_usd=args.max_cost or defaults.max_cost_usd,
        max_retries=defaults.max_retries if args.max_retries is None else args.max_retries,
        max_parallel=args.max_parallel or defaults.max_parallel,
    )


def _open_agent(args: argparse.Namespace):
    if not args.index.exists():
        sys.exit(f"No index at {args.index}. Build one first: agentrag ingest <folder-of-documents>")
    try:
        return open_agent(
            args.index,
            db_path=args.db,
            agent_model=args.agent_model,
            generator=args.generator,
            web=True if args.web else None,
            limits=_limits(args),
        )
    except (AgentModelError, GenerationError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))


def _cmd_seed_db(args: argparse.Namespace) -> None:
    existed = args.db.exists()
    path = create_sample_database(args.db, overwrite=args.overwrite)
    if existed and not args.overwrite:
        print(f"{path} already exists. Use --overwrite to rebuild it.")
    else:
        print(f"Wrote the synthetic sample formulary database to {path}")


def _cmd_research(args: argparse.Namespace) -> None:
    agent = _open_agent(args)
    try:
        answer = agent.ask(args.question, mode=args.mode)
    except (GenerationError, ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
    if args.json:
        print(answer.model_dump_json(indent=2))
    else:
        print(format_answer(answer, trace=args.trace))


def _cmd_compare(args: argparse.Namespace) -> None:
    if not args.questions.exists():
        sys.exit(f"No question file at {args.questions}.")
    agent = _open_agent(args)
    questions = load_questions(args.questions)
    if agent.model.name != "heuristic" or agent.rag.generator.name != "extractive":
        # Three systems answer every question, and each agent run makes several model calls.
        print(
            f"Running {len(questions)} questions through 3 systems with a billed model. "
            f"Each agent run may spend up to ${agent.limits.max_cost_usd:.2f}.",
            file=sys.stderr,
        )
    report = run_comparison(agent, questions)
    text = report.model_dump_json(indent=2) if args.json else to_markdown(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    else:
        print(text)


def _cmd_graph(args: argparse.Namespace) -> None:
    # xray expands the per-sub-question ``solve`` graph, so its retry loop is visible.
    print(_open_agent(args).graph.get_graph(xray=True).draw_mermaid())


def _cmd_serve(args: argparse.Namespace) -> None:
    import os

    import uvicorn

    os.environ["AGENTRAG_INDEX"] = str(args.index)
    # Access logs carry no question text (questions travel in the POST body).
    uvicorn.run("agentrag.api:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="agentrag",
        description="A research assistant whose agent plans sub-questions, routes each to "
        "documents, a database or the web, grades the evidence, retries weak retrievals and "
        "answers with citations, within step, token and cost limits.",
    )
    parser.add_argument(
        "--index", type=Path, default=DEFAULT_INDEX_PATH, help="index file (default: %(default)s)"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="index a file or folder of documents")
    ingest.add_argument("path")
    ingest.add_argument("--rebuild", action="store_true", help="discard the existing index first")
    ingest.add_argument("--chunk-words", type=int, default=160, help="target passage size in words")
    ingest.set_defaults(run=_cmd_ingest)

    ask = commands.add_parser("ask", help="ask a clinical question")
    ask.add_argument("question")
    ask.add_argument("--top-k", type=int, default=6, help="passages to retrieve")
    ask.add_argument("--doc-type", action="append", choices=[t.value for t in DocType])
    ask.add_argument("--min-year", type=int, help="ignore sources older than this year")
    ask.add_argument("--generator", choices=["auto", "claude", "gemini", "extractive"])
    ask.add_argument("--json", action="store_true", help="print the full response as JSON")
    ask.set_defaults(run=_cmd_ask)

    seed = commands.add_parser("seed-db", help="create the synthetic sample database")
    seed.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="database file (default: %(default)s)")
    seed.add_argument("--overwrite", action="store_true", help="rebuild the file if it exists")
    seed.set_defaults(run=_cmd_seed_db)

    def agent_options(command: argparse.ArgumentParser) -> None:
        defaults = Limits()
        command.add_argument("--db", type=Path, default=None, help=f"database file (default: {DEFAULT_DB_PATH})")
        command.add_argument("--agent-model", choices=["auto", "claude", "gemini", "heuristic"],
                             help="who plans and grades (default: claude when a key is set)")
        command.add_argument("--generator", choices=["auto", "claude", "gemini", "extractive"],
                             help="who writes single-pass answers")
        command.add_argument("--web", action="store_true",
                             help="allow web search (sends sub-queries to Tavily; needs TAVILY_API_KEY)")
        command.add_argument("--max-steps", type=int, help=f"model + tool calls per question (default: {defaults.max_steps})")
        command.add_argument("--max-tokens", type=int, help=f"tokens per question (default: {defaults.max_tokens})")
        command.add_argument("--max-cost", type=float, help=f"US dollars per question (default: {defaults.max_cost_usd})")
        command.add_argument("--max-retries", type=int, help=f"retrieval retries per sub-question (default: {defaults.max_retries})")
        command.add_argument("--max-parallel", type=int,
                             help=f"independent sub-questions run at once; 1 = one at a time (default: {defaults.max_parallel})")

    research = commands.add_parser("research", help="answer a question with the agent")
    research.add_argument("question")
    research.add_argument("--mode", choices=["auto", "agent", "baseline"], default="auto",
                          help="auto: use the agent only when the question needs it (default)")
    research.add_argument("--trace", action="store_true", help="show the agent's plan and every step")
    research.add_argument("--json", action="store_true", help="print the full response as JSON")
    agent_options(research)
    research.set_defaults(run=_cmd_research)

    compare = commands.add_parser("compare", help="measure the agent against the single-pass baseline")
    compare.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS, help="question file (default: %(default)s)")
    compare.add_argument("--out", type=Path, help="write the report to this file instead of printing it")
    compare.add_argument("--json", action="store_true", help="report as JSON instead of Markdown")
    agent_options(compare)
    compare.set_defaults(run=_cmd_compare)

    graph = commands.add_parser("graph", help="print the agent's graph as a Mermaid diagram")
    agent_options(graph)
    graph.set_defaults(run=_cmd_graph)

    docs = commands.add_parser("docs", help="list indexed documents")
    docs.set_defaults(run=_cmd_docs)

    serve = commands.add_parser("serve", help="run the HTTP API and web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(run=_cmd_serve)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()

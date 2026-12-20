"""Plain-text rendering of an answer and of the agent's trace, for the command line."""

from __future__ import annotations

import textwrap

from .models import ResearchAnswer, TraceStep

WIDTH = 100


def _wrap(text: str, indent: str, first: str | None = None) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=first if first is not None else indent, subsequent_indent=indent)


def format_trace(steps: list[TraceStep]) -> str:
    """One line per trace entry. Numbered entries are the ones that count against max_steps."""
    lines: list[str] = []
    number = 0
    # Sub-questions per wave, so a wave that ran several at once gets a header line.
    waves: dict[int, list[str]] = {}
    for step in steps:
        if step.wave is not None and step.sub_question and step.sub_question not in waves.setdefault(step.wave, []):
            waves[step.wave].append(step.sub_question)
    current_wave: int | None = None
    for step in steps:
        if step.wave is not None and step.wave != current_wave:
            current_wave = step.wave
            if len(waves[step.wave]) > 1:
                lines.append(f"    -- wave {step.wave}: {', '.join(waves[step.wave])} in parallel")
        if step.counted:
            number += 1
            marker = f"{number:>2}"
        else:
            marker = " ."
        head = f"{marker} {step.node:<10} {step.sub_question or '':<3}"
        body = step.summary
        if step.verdict:
            body = f"{step.verdict.upper()}: {body}"
        lines.append(_wrap(body, " " * (len(head) + 1), f"{head} "))
        detail_indent = " " * (len(head) + 1)
        if step.node in ("retrieve", "rewrite") and step.sql:
            lines.append(_wrap(f"sql: {step.sql}", detail_indent + "     ", detail_indent))
        elif step.node in ("retrieve", "rewrite") and step.query:
            lines.append(_wrap(f'query: "{step.query}"', detail_indent + "       ", detail_indent))
        if step.usage.calls and step.usage.total_tokens:
            lines.append(
                f"{detail_indent}{step.usage.input_tokens} in / {step.usage.output_tokens} out tokens, "
                f"${step.usage.cost_usd:.4f}, {step.latency_s:.1f} s"
            )
    return "\n".join(lines)


def format_metrics(answer: ResearchAnswer) -> str:
    m = answer.metrics
    parts = [
        f"steps {m.steps} ({m.model_calls} model, {m.tool_calls} tool)",
        f"retries {m.retries}",
        f"tokens {m.input_tokens} in / {m.output_tokens} out",
        f"cost ${m.cost_usd:.4f}",
        f"{m.latency_s * 1000:.0f} ms" if m.latency_s < 1 else f"{m.latency_s:.1f} s",
    ]
    if m.stopped_by:
        parts.append(f"stopped by {m.stopped_by}")
    return " | ".join(parts)


def format_answer(answer: ResearchAnswer, *, trace: bool = False) -> str:
    lines: list[str] = [""]
    for line in answer.text().splitlines():
        lines.append(_wrap(line, "  ", "") if line.strip() else "")

    if answer.sub_questions:
        lines.append("\nSub-questions:")
        for result in answer.sub_questions:
            note = result.finding if result.status == "answered" else result.reason
            head = f"  {result.id} [{result.tool}, {result.status}, {result.attempts} attempt(s)] "
            lines.append(_wrap(f"{result.text}", "     ", head))
            if note:
                lines.append(_wrap(f"-> {note}", "        ", "     "))

    if answer.citations:
        lines.append("\nSources:")
        for citation in answer.citations:
            details = [citation.kind]
            details += [str(citation.details[k]).replace("_", " ") for k in ("doc_type", "organization", "year") if k in citation.details]
            if citation.locator and citation.kind == "documents":
                details.append(f"section: {citation.locator}")
            if citation.synthetic:
                details.append("SYNTHETIC DEMO")
            lines.append(_wrap(f"{citation.title} ({'; '.join(details)})", "      ", f"  [{citation.number}] "))
            if citation.kind == "database" and citation.locator:
                lines.append(_wrap(citation.locator, "      ", "      "))
            elif citation.url:
                lines.append(f"      {citation.url}")

    for warning in answer.warnings:
        lines.append(_wrap(f"Warning: {warning}", "  ", ""))

    if trace and answer.trace:
        lines.append("\nTrace (numbered lines count against the step limit):")
        lines.append(format_trace(answer.trace))

    path = "agent" if answer.path == "agent" else "single pass"
    lines.append(f"\nPath: {path} ({answer.model}) | {format_metrics(answer)}")
    lines.append(_wrap(answer.disclaimer, "", ""))
    return "\n".join(lines)

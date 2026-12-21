"""Gemini through Google's OpenAI-compatible endpoint.

``GeminiChat`` is the transport shared by the single-pass generator below and the agent
model in ``agent/gemini.py``: one structured-output call in, one validated object and its
token counts out.

The endpoint has no native citations, so the model is asked to return each statement with
the ids of the passages behind it and a word-for-word quote from them. Both are checked
against what was sent: an unknown id is dropped, and a quote that is not in the passage is
dropped with a warning. That is weaker than Claude's citations, where the API itself ties a
span to its source, but a made-up quote cannot get through.

Gemini is used only when it is asked for by name (``--agent-model gemini``), never because a
key happens to be set: on the free tier Google may use what is sent to improve its products.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .generation import SYSTEM_PROMPT, GenerationError, _passage_context
from .models import DraftStatement, GenerationResult, RetrievedChunk

try:  # Optional dependency: only Gemini needs it.
    import openai
except ImportError:  # pragma: no cover - exercised only without the 'gemini' extra
    openai = None  # type: ignore[assignment]

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
Output = TypeVar("Output", bound=BaseModel)

CITATION_RULES = """

Return the answer as a list of statements, in reading order. For each statement give:
- text: one or two sentences of the answer, with no ids or bracketed markers in it;
- evidence_ids: the ids of the evidence items that support it, copied exactly;
- quotes: for each of those items, the shortest passage that supports the statement, copied \
word for word from the item.

Every factual statement needs at least one evidence id. A statement that only says what is \
missing has none. Where the instructions above ask for the line INSUFFICIENT EVIDENCE, set \
insufficient to true instead and say what is missing in one statement; otherwise set it to \
false."""


class WrittenStatement(BaseModel):
    text: str
    evidence_ids: list[str]
    quotes: list[str]


class WrittenAnswer(BaseModel):
    insufficient: bool
    statements: list[WrittenStatement]


class ChatError(RuntimeError):
    """A call failed. ``counts`` holds the tokens it still billed, if any."""

    def __init__(self, message: str, counts: dict[str, int] | None = None) -> None:
        super().__init__(message)
        self.counts = counts or {}


def token_counts(usage: Any) -> dict[str, int]:
    """Token counts under the names ``Usage.from_counts`` prices.

    Output is total minus prompt rather than ``completion_tokens``: thinking tokens are
    billed as output, and the endpoint can leave them out of the completion count.
    """
    if usage is None:
        return {}
    prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion = int(getattr(usage, "completion_tokens", 0) or 0)
    total = int(getattr(usage, "total_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = min(int(getattr(details, "cached_tokens", 0) or 0), prompt)
    return {
        "input_tokens": prompt - cached,
        "cache_read_input_tokens": cached,
        "output_tokens": max(completion, total - prompt),
    }


def _describe(exc: Exception) -> str:
    # Never the provider's own text: it can echo the request.
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "Gemini rejected the API key. Check GEMINI_API_KEY."
    if isinstance(exc, openai.NotFoundError):
        return "Gemini returned 404. Check AGENTRAG_GEMINI_MODEL."
    if isinstance(exc, openai.RateLimitError):
        return "Gemini rate limit or quota reached. Retry later."
    if isinstance(exc, openai.APIStatusError):
        return f"Gemini API error (HTTP {exc.status_code})."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach the Gemini API. Check the network connection."
    return f"Gemini API error: {type(exc).__name__}."


class GeminiChat:
    def __init__(self, client: Any | None = None, model: str | None = None, max_tokens: int = 8000) -> None:
        if client is None:
            if openai is None:
                raise ChatError("Gemini needs the 'gemini' extra: pip install 'agentrag[gemini]'")
            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise ChatError("Gemini needs GEMINI_API_KEY.")
            # The key and URL are explicit, so an OPENAI_API_KEY or OPENAI_BASE_URL in the
            # environment is never picked up. Extra retries ride out per-minute limits.
            client = openai.OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=6, timeout=120)
        self.client = client
        self.model = model or os.environ.get("AGENTRAG_GEMINI_MODEL") or DEFAULT_MODEL
        self.max_tokens = max_tokens

    def structured(self, system: str, user: str, output: type[Output], effort: str) -> tuple[Output, dict[str, int]]:
        """One call whose reply must match ``output``. Returns it with the tokens billed."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                max_tokens=self.max_tokens,
                reasoning_effort=effort,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": output.__name__, "strict": True, "schema": output.model_json_schema()},
                },
            )
        except Exception as exc:
            if openai is not None and isinstance(exc, openai.OpenAIError):
                raise ChatError(_describe(exc)) from exc
            raise
        counts = token_counts(getattr(response, "usage", None))
        choice = response.choices[0] if response.choices else None
        if choice is None or choice.finish_reason == "content_filter":
            raise ChatError("Gemini declined this request.", counts)
        if choice.finish_reason == "length":
            raise ChatError("Gemini's reply was cut off before it was complete.", counts)
        try:
            return output.model_validate_json(choice.message.content or ""), counts
        except ValidationError as exc:
            raise ChatError("Gemini's reply did not match the expected format.", counts) from exc


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def check_citations(
    written: WrittenStatement, sources: dict[str, str], warnings: list[str]
) -> tuple[list[str], dict[str, list[str]]]:
    """Keep only ids that were sent and quotes that really appear in a cited passage."""
    ids = list(dict.fromkeys(i for i in written.evidence_ids if i in sources))
    if len(ids) < len(set(written.evidence_ids)):
        warnings.append("Dropped a citation to evidence that was not supplied.")
    quotes: dict[str, list[str]] = {}
    for quote in written.quotes:
        needle = _squash(quote).strip("\"'“”. ")
        home = next((i for i in ids if needle and needle in _squash(sources[i])), None)
        if home is not None:
            quotes.setdefault(home, []).append(quote.strip())
        elif needle:
            warnings.append("Dropped a quote that does not appear word for word in the cited source.")
    return ids, quotes


class GeminiGenerator:
    """The single-pass baseline's writer, with Gemini."""

    name = "gemini"

    def __init__(self, chat: GeminiChat | None = None, effort: str | None = None) -> None:
        try:
            self.chat = chat or GeminiChat()
        except ChatError as exc:
            raise GenerationError(str(exc)) from exc
        self.effort = effort or os.environ.get("AGENTRAG_GEMINI_EFFORT", "medium")

    def generate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        term_weights: dict[str, float] | None = None,
    ) -> GenerationResult:
        # Short ids: a model copies "e2" more reliably than a file name with a suffix.
        by_id = {f"e{n}": item for n, item in enumerate(retrieved, start=1)}
        passages = "\n\n".join(
            f'<evidence id="{key}" title="{item.document.title}" context="{_passage_context(item)}">\n'
            f"{item.chunk.text}\n</evidence>"
            for key, item in by_id.items()
        )
        try:
            answer, counts = self.chat.structured(
                SYSTEM_PROMPT + CITATION_RULES, f"{passages}\n\nClinical question: {question}",
                WrittenAnswer, self.effort,
            )
        except ChatError as exc:
            raise GenerationError(str(exc)) from exc
        warnings: list[str] = []
        sources = {key: item.chunk.text for key, item in by_id.items()}
        chunk_id: Callable[[str], str] = lambda key: by_id[key].chunk.chunk_id  # noqa: E731
        statements = []
        for written in answer.statements:
            ids, quotes = check_citations(written, sources, warnings)
            statements.append(
                DraftStatement(
                    text=written.text.strip() + "\n",
                    chunk_ids=[chunk_id(i) for i in ids],
                    quotes={chunk_id(i): q for i, q in quotes.items()},
                )
            )
        return GenerationResult(
            statements=statements, generator=self.name, abstained=answer.insufficient,
            warnings=warnings, model=self.chat.model, usage=counts,
        )

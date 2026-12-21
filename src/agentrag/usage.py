"""Token and cost accounting, shared by the single-pass baseline and the agent.

Cost is computed from the token counts the API reports and the model that served the
request, never estimated from text length. With no model in the loop (extractive
generation, the heuristic agent model) usage is zero.
"""

from __future__ import annotations

import os
from typing import Any

from pydantic import BaseModel

# USD per million tokens: (input, output, cache read). Claude API list prices as recorded on
# 2026-11-03. Prices change: check https://platform.claude.com/docs/en/pricing before relying
# on a cost limit, and set AGENTRAG_PRICE_INPUT / AGENTRAG_PRICE_OUTPUT if they differ.
PRICES_AS_OF = "2026-11-03"
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    # Gemini paid-tier list prices from https://ai.google.dev/gemini-api/docs/pricing, read
    # 2026-12-20. Output includes thinking tokens. The free tier is not charged at all.
    "gemini-3.5-flash-lite": (0.30, 2.50, 0.03),
}
# Writing to the prompt cache costs more than a plain input token; reading costs less.
CACHE_WRITE_MULTIPLIER = 1.25
USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def price_for(model: str | None) -> tuple[float, float, float, bool]:
    """Per-million-token prices for a model: (input, output, cache read, known).

    A model missing from the table is priced like the most expensive listed one, so a cost
    limit stops early rather than overspends. ``known`` is False in that case and the run
    is flagged, so an unpriced model can never look cheap.
    """
    override_in = os.environ.get("AGENTRAG_PRICE_INPUT")
    override_out = os.environ.get("AGENTRAG_PRICE_OUTPUT")
    if override_in and override_out:
        price_in = float(override_in)
        return price_in, float(override_out), price_in * 0.1, True
    if model in PRICES:
        return (*PRICES[model], True)
    return (*max(PRICES.values()), False)


def usage_counts(message: Any) -> dict[str, int]:
    """Token counts from a Messages API response's ``usage`` block."""
    usage = getattr(message, "usage", None)
    if usage is None:
        return {}
    counts = {name: getattr(usage, name, None) for name in USAGE_FIELDS}
    return {name: int(value) for name, value in counts.items() if isinstance(value, int)}


class Usage(BaseModel):
    """Model calls, tokens and cost. Add two together with ``+``."""

    calls: int = 0
    # Every input token billed, cached or not.
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    # True when a model without a listed price was billed at the fallback rate.
    price_assumed: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            price_assumed=self.price_assumed or other.price_assumed,
        )

    @classmethod
    def from_counts(cls, model: str | None, counts: dict[str, int] | None) -> "Usage":
        """Price one model call from the token counts the API returned for it."""
        if not counts:
            return cls(calls=1 if model else 0)
        price_in, price_out, price_cache_read, known = price_for(model)
        uncached = counts.get("input_tokens", 0)
        cache_write = counts.get("cache_creation_input_tokens", 0)
        cache_read = counts.get("cache_read_input_tokens", 0)
        output = counts.get("output_tokens", 0)
        cost = (
            uncached * price_in
            + cache_write * price_in * CACHE_WRITE_MULTIPLIER
            + cache_read * price_cache_read
            + output * price_out
        ) / 1_000_000
        return cls(
            calls=1,
            input_tokens=uncached + cache_write + cache_read,
            output_tokens=output,
            cost_usd=cost,
            price_assumed=not known,
        )

    @classmethod
    def from_message(cls, message: Any, requested_model: str | None = None) -> "Usage":
        """Price a response by the model that served it.

        A refusal fallback can answer on a different model than the one requested, so the
        response's own ``model`` field wins when it is present.
        """
        served_by = getattr(message, "model", None)
        model = served_by if isinstance(served_by, str) and served_by else requested_model
        usage = cls.from_counts(model, usage_counts(message))
        return usage if usage.calls else usage.model_copy(update={"calls": 1})

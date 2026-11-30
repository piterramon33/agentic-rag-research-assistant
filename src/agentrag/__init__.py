"""Agentic RAG research assistant.

The top-level names are the single-pass pipeline (the baseline). The planning agent, its
tools and its limits live in ``agentrag.agent``.
"""

from .generation import ClaudeGenerator, ExtractiveGenerator, GenerationError
from .index import CorpusIndex
from .models import Answer, Citation, Confidence, DocType, SourceDocument
from .pipeline import SinglePassRAG, build_generator

__version__ = "0.1.0"

__all__ = [
    "Answer",
    "Citation",
    "ClaudeGenerator",
    "Confidence",
    "CorpusIndex",
    "DocType",
    "ExtractiveGenerator",
    "GenerationError",
    "SinglePassRAG",
    "SourceDocument",
    "build_generator",
]

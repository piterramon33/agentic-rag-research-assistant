"""Semantic retrieval with the real ``fastembed`` model.

Skipped when the ``dense`` extra is not installed or the model is not already on disk: the
test suite never downloads anything. To run it, install ``agentrag[dense]`` and use
``AGENTRAG_EMBEDDER=fastembed`` once, which caches the model.
"""

import os
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("fastembed")

from agentrag.embeddings import FastEmbedEmbedder  # noqa: E402
from agentrag.retrieval import HybridRetriever  # noqa: E402

CACHE = Path(os.environ.get("FASTEMBED_CACHE_PATH") or Path(tempfile.gettempdir()) / "fastembed_cache")
if not list(CACHE.glob("models--*bge-small-en-v1.5*")):
    pytest.skip("the bge-small-en-v1.5 model is not cached", allow_module_level=True)


@pytest.fixture(scope="module")
def retrievers(index):
    return HybridRetriever(index), HybridRetriever(index, FastEmbedEmbedder())


def sections(retriever: HybridRetriever, question: str) -> list[str]:
    return [item.chunk.section or "" for item in retriever.retrieve(question, 4)]


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        # The protocol says "antibiotics" and "sepsis"; the guideline says "creatinine".
        ("How soon should antimicrobials be started in a septic patient?", "First Hour"),
        ("Which kidney labs are needed after starting an angiotensin receptor blocker?", "Monitoring"),
    ],
)
def test_semantic_retrieval_finds_paraphrases_that_keywords_miss(retrievers, question, wanted):
    lexical, hybrid = retrievers
    assert not any(section.endswith(wanted) for section in sections(lexical, question))
    assert any(section.endswith(wanted) for section in sections(hybrid, question))


def test_semantic_retrieval_keeps_the_exact_matches_first(retrievers):
    _, hybrid = retrievers
    results = hybrid.retrieve("Which vasopressor is first-line in septic shock?", 4)
    assert results[0].chunk.section.endswith("Vasopressors")
    assert all(item.dense_similarity is not None for item in results)

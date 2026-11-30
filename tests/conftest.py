from pathlib import Path

import pytest

from agentrag import CorpusIndex, SinglePassRAG

SAMPLE_CORPUS = Path(__file__).parent.parent / "data" / "sample_corpus"


@pytest.fixture(scope="session")
def index() -> CorpusIndex:
    corpus = CorpusIndex()
    corpus.ingest(SAMPLE_CORPUS)
    return corpus


@pytest.fixture()
def rag(index: CorpusIndex) -> SinglePassRAG:
    # Pin the year so recency scoring does not drift as the calendar moves on.
    return SinglePassRAG(index, current_year=2026)

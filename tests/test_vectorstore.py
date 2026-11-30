"""The Qdrant-backed dense index, exercised against an in-memory Qdrant instance."""

import pytest

pytest.importorskip("qdrant_client")

from agentrag.pipeline import build_embedder, open_rag  # noqa: E402
from agentrag.retrieval import HybridRetriever  # noqa: E402
from agentrag.vectorstore import HashingEmbedder, QdrantDenseIndex, use_vector_store  # noqa: E402


def test_hashing_embedder_is_deterministic_and_word_based():
    embedder = HashingEmbedder(64)
    assert embedder.embed_query("septic shock") == embedder.embed_passages(["Septic shock."])[0]
    assert embedder.embed_query("septic shock") != embedder.embed_query("type 2 diabetes")
    assert len(embedder.embed_query("anything")) == 64


def test_nearest_passages_come_back_scored_by_position():
    texts = ["Norepinephrine is the first-line vasopressor.", "Metformin is first-line for diabetes.",
             "Reduce dietary sodium intake."]
    index = QdrantDenseIndex(HashingEmbedder(), texts)
    scores = index.similarities("first-line vasopressor")

    assert len(scores) == 3 and scores.index(max(scores)) == 0
    assert scores[0] > scores[1] > scores[2]
    index.close()


def test_candidate_cap_leaves_far_passages_unscored():
    index = QdrantDenseIndex(HashingEmbedder(), ["vasopressor", "metformin", "sodium"], candidates=1)
    assert sorted(index.similarities("vasopressor"))[:2] == [-1.0, -1.0]
    index.close()


def test_collection_on_disk_is_reused_until_the_library_changes(tmp_path):
    class Counting(HashingEmbedder):
        embedded = 0

        def embed_passages(self, texts):
            Counting.embedded += len(texts)
            return super().embed_passages(texts)

    first = QdrantDenseIndex(Counting(), ["a passage", "another passage"], tmp_path / "qdrant")
    first.close()
    again = QdrantDenseIndex(Counting(), ["a passage", "another passage"], tmp_path / "qdrant")
    assert Counting.embedded == 2 and again.collection == first.collection
    again.close()
    changed = QdrantDenseIndex(Counting(), ["a passage", "a new passage"], tmp_path / "qdrant")
    assert Counting.embedded == 4 and changed.collection != first.collection
    changed.close()


def test_retriever_fuses_the_vector_database_ranking_with_bm25(index):
    retriever = HybridRetriever(index)
    store = use_vector_store(retriever, HashingEmbedder())
    results = retriever.retrieve("Which vasopressor is first-line in septic shock?")

    assert retriever.dense is store
    assert results[0].chunk.section == "Vasopressors"
    assert results[0].dense_similarity is not None and results[0].dense_similarity > 0
    store.close()


def test_open_rag_wires_qdrant_from_the_environment(index, tmp_path, monkeypatch):
    path = tmp_path / "index.json"
    index.save(path)
    monkeypatch.setenv("AGENTRAG_GENERATOR", "extractive")
    monkeypatch.setenv("AGENTRAG_VECTOR_DB", "qdrant")
    with pytest.raises(ValueError, match="needs an embedder"):
        open_rag(path)

    monkeypatch.setenv("AGENTRAG_EMBEDDER", "hashing")
    rag = open_rag(path)
    assert isinstance(rag.retriever.dense, QdrantDenseIndex)
    assert (tmp_path / "qdrant").exists()
    assert "Norepinephrine" in rag.ask("Which vasopressor is first-line in septic shock?").text()
    rag.retriever.dense.close()
    assert isinstance(build_embedder("hashing"), HashingEmbedder)

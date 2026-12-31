from pathlib import Path

from src.db.chroma_client import ChromaClient, EmbeddingRecord


def test_vector_index_reopens_and_isolates_collections(tmp_path: Path) -> None:
    index = ChromaClient(tmp_path, "techniques")
    index.upsert_embeddings(
        [
            EmbeddingRecord("apple", [1.0, 0.0], {"category": "test"}, "Apple"),
            EmbeddingRecord("pear", [0.0, 1.0], {"category": "other"}, "Pear"),
        ]
    )
    other = ChromaClient(tmp_path, "elsewhere")
    other.upsert_embeddings([EmbeddingRecord("apple", [0.0, 1.0])])

    reopened = ChromaClient(tmp_path, "techniques")
    assert reopened.list_ids() == ["apple", "pear"]
    assert reopened.query([[1.0, 0.0]]) == {
        "ids": [["apple", "pear"]],
        "metadatas": [[{"category": "test"}, {"category": "other"}]],
        "documents": [["Apple", "Pear"]],
        "distances": [[0.0, 2.0]],
    }
    assert reopened.query([[1.0, 0.0]], where={"category": "other"})["ids"] == [
        ["pear"]
    ]
    assert reopened.query([[1.0]])["ids"] == [[]]
    reopened.upsert_embeddings([EmbeddingRecord("apple", [0.0, 1.0])])
    assert reopened.query([[1.0, 0.0]])["distances"] == [[2.0, 2.0]]
    reopened.delete(["apple"])
    assert index.list_ids() == ["pear"]
    assert other.list_ids() == ["apple"]

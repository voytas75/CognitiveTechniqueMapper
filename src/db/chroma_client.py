"""SQLite-backed index for technique embeddings."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from heapq import nsmallest
from math import isfinite
from pathlib import Path
from typing import Iterable, Mapping, Sequence, cast


@dataclass(slots=True)
class EmbeddingRecord:
    """A technique and its vector-search payload."""

    identifier: str
    embedding: Sequence[float]
    metadata: dict[str, str] | None = None
    document: str | None = None


class ChromaClient:
    """Store technique embeddings in SQLite using the existing index interface."""

    def __init__(self, persist_directory: str | Path, collection_name: str) -> None:
        directory = Path(persist_directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._path = directory / "technique_vectors.sqlite3"
        self._name = collection_name
        with closing(sqlite3.connect(self._path)) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS technique_vectors (
                    collection TEXT NOT NULL,
                    id TEXT NOT NULL,
                    embedding TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    document TEXT,
                    PRIMARY KEY(collection, id)
                )
                """
            )

    def upsert_embeddings(self, embeddings: Iterable[EmbeddingRecord]) -> None:
        """Insert or update records in a single transaction."""
        batch = list(embeddings)
        if not batch:
            return
        if any(
            not row.embedding or not all(map(isfinite, row.embedding)) for row in batch
        ):
            raise ValueError("Invalid technique embedding.")
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executemany(
                """
                INSERT INTO technique_vectors VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(collection, id) DO UPDATE SET
                    embedding = excluded.embedding,
                    metadata = excluded.metadata,
                    document = excluded.document
                """,
                [
                    (
                        self._name,
                        row.identifier,
                        json.dumps(list(row.embedding)),
                        json.dumps(row.metadata or {}),
                        row.document,
                    )
                    for row in batch
                ],
            )

    def query(
        self,
        query_embeddings: Sequence[Sequence[float]],
        n_results: int = 5,
        where: Mapping[str, object] | None = None,
    ) -> Mapping[str, Sequence[Sequence[object]]]:
        """Return matching rows by squared Euclidean distance."""
        result: dict[str, list[list[object]]] = {
            key: [] for key in ("ids", "metadatas", "documents", "distances")
        }
        with closing(sqlite3.connect(self._path)) as db:
            rows = cast(
                list[tuple[str, str, str, str | None]],
                db.execute(
                    "SELECT id, embedding, metadata, document FROM technique_vectors "
                    "WHERE collection = ? ORDER BY id",
                    (self._name,),
                ).fetchall(),
            )

        entries: list[EmbeddingRecord] = []
        for identifier, embedding, metadata, document in rows:
            vector = cast(list[float], json.loads(embedding))
            tags = cast(dict[str, str], json.loads(metadata))
            if not where or all(tags.get(key) == value for key, value in where.items()):
                entries.append(EmbeddingRecord(identifier, vector, tags, document))

        for query in query_embeddings:
            matches = nsmallest(
                n_results,
                (
                    (sum((a - b) ** 2 for a, b in zip(query, row.embedding)), row)
                    for row in entries
                    if len(query) == len(row.embedding)
                ),
                key=lambda match: match[0],
            )
            result["ids"].append([row.identifier for _, row in matches])
            result["metadatas"].append([row.metadata for _, row in matches])
            result["documents"].append([row.document for _, row in matches])
            result["distances"].append([distance for distance, _ in matches])
        return result

    def delete(self, ids: Sequence[str]) -> None:
        """Delete only the supplied identifiers from the configured collection."""
        with closing(sqlite3.connect(self._path)) as db, db:
            db.executemany(
                "DELETE FROM technique_vectors WHERE collection = ? AND id = ?",
                [(self._name, identifier) for identifier in ids],
            )

    def list_ids(self) -> list[str]:
        """Return identifiers from the configured collection."""
        with closing(sqlite3.connect(self._path)) as db:
            rows = cast(
                list[tuple[str]],
                db.execute(
                    "SELECT id FROM technique_vectors WHERE collection = ? ORDER BY id",
                    (self._name,),
                ).fetchall(),
            )
        return [identifier for (identifier,) in rows]

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.models import RetrievedDocument


class VectorStore:
    def __init__(
        self,
        data_path: Path,
        embedding_model: str,
        local_files_only: bool = False,
    ) -> None:
        self.data_path = data_path
        self.embedding_model_name = embedding_model
        self.local_files_only = local_files_only
        self._model: SentenceTransformer | None = None
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[dict[str, Any]] = []

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(
                self.embedding_model_name,
                local_files_only=self.local_files_only,
            )
        return self._model

    def load(self) -> None:
        with self.data_path.open("r", encoding="utf-8") as handle:
            self._documents = json.load(handle)

        texts = [f"{doc['title']}. {doc['text']}" for doc in self._documents]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        matrix = np.asarray(embeddings, dtype="float32")

        self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDocument]:
        if self._index is None:
            self.load()

        assert self._index is not None
        query_embedding = self.model.encode([query], normalize_embeddings=True)
        query_matrix = np.asarray(query_embedding, dtype="float32")
        scores, indices = self._index.search(query_matrix, top_k)

        results: list[RetrievedDocument] = []
        for score, index in zip(scores[0], indices[0], strict=False):
            if index < 0:
                continue
            doc = self._documents[int(index)]
            results.append(
                RetrievedDocument(
                    source_id=doc["source_id"],
                    title=doc["title"],
                    text=doc["text"],
                    score=round(float(score), 4),
                )
            )
        return results

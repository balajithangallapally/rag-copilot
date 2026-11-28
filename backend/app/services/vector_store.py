import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from rank_bm25 import BM25Okapi

from app.config import settings
from app.models import DocumentInfo
from app.services.pdf_parser import Chunk

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        VectorParams,
    )

    QDRANT_AVAILABLE = True
except Exception as qdrant_import_err:
    QDRANT_AVAILABLE = False
    QdrantClient = Any  # type: ignore[assignment,misc]
    logger.warning(
        "qdrant_client unavailable (%s); using pure-Python in-memory vector/BM25 fallback",
        qdrant_import_err,
    )

EMBEDDING_DIM = 768
EMBEDDING_MODEL = "models/gemini-embedding-001"


@dataclass
class ScoredChunk:
    """A retrieved chunk paired with its relevance score."""

    chunk: Chunk
    score: float


def _tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25 fallback retrieval."""
    return re.findall(r"\w+", text.lower())


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """Manages Qdrant vector storage with Gemini embeddings and automatic BM25/in-memory fallback."""

    def __init__(self) -> None:
        self.collection_name = settings.collection_name
        self.client: Any = None

        if QDRANT_AVAILABLE:
            if settings.qdrant_url:
                self.client = QdrantClient(
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key or None,
                )
                logger.info("Connected to Qdrant Cloud at %s", settings.qdrant_url)
            else:
                self.client = QdrantClient(":memory:")
                logger.info("Initialized in-memory Qdrant instance")
            self._ensure_collection()

        # In-memory registry for pure-Python vector/BM25 fallback and document metadata lookup
        self._chunks: list[Chunk] = []
        self._vectors: dict[str, list[float]] = {}
        self._doc_pages: dict[str, int] = {}

    def _ensure_collection(self) -> None:
        if not self.client:
            return
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )

    def _embed_texts(self, texts: list[str], task_type: str) -> Optional[list[list[float]]]:
        """Embed texts with Gemini REST API. Returns None if unavailable or failed."""
        if not settings.gemini_api_key:
            return None
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/"
                f"{EMBEDDING_MODEL}:batchEmbedContents?key={settings.gemini_api_key}"
            )
            api_task = "RETRIEVAL_DOCUMENT" if "document" in task_type else "RETRIEVAL_QUERY"
            embeddings: list[list[float]] = []
            batch_size = 50
            with httpx.Client(timeout=20.0) as client:
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    requests_payload = [
                        {
                            "model": EMBEDDING_MODEL,
                            "content": {"parts": [{"text": t}]},
                            "taskType": api_task,
                            "outputDimensionality": EMBEDDING_DIM,
                        }
                        for t in batch
                    ]
                    resp = client.post(url, json={"requests": requests_payload})
                    resp.raise_for_status()
                    data = resp.json()
                    for item in data.get("embeddings", []):
                        embeddings.append(item["values"])
            if len(embeddings) == len(texts):
                return embeddings
            return None
        except Exception as exc:
            logger.warning("Gemini embedding failed, falling back to BM25: %s", exc)
            return None

    def ingest_chunks(self, chunks: list[Chunk], file_name: str, page_count: int) -> None:
        """Store chunks in the in-memory BM25 registry and upsert into Qdrant if embeddings succeed."""
        # Remove any previous version of the same document first
        self.delete_document(file_name)

        self._doc_pages[file_name] = page_count
        if not chunks:
            return

        self._chunks.extend(chunks)

        texts = [c.text for c in chunks]
        vectors = self._embed_texts(texts, task_type="retrieval_document")
        if vectors is not None:
            for chunk, vector in zip(chunks, vectors):
                self._vectors[chunk.chunk_id] = vector
            if self.client is not None:
                points = [
                    PointStruct(
                        id=chunk.chunk_id,
                        vector=vector,
                        payload={
                            "chunk_id": chunk.chunk_id,
                            "text": chunk.text,
                            "page_number": chunk.page_number,
                            "file_name": chunk.file_name,
                            "chunk_index": chunk.chunk_index,
                        },
                    )
                    for chunk, vector in zip(chunks, vectors)
                ]
                self.client.upsert(collection_name=self.collection_name, points=points)
                logger.info("Upserted %d vector points for %s", len(points), file_name)
            else:
                logger.info("Indexed %d vector chunks in memory for %s", len(chunks), file_name)
        else:
            logger.info("Indexed %d chunks for %s in BM25 fallback mode", len(chunks), file_name)

    def search(
        self,
        query: str,
        file_name: Optional[str] = None,
        top_k: int = 8,
    ) -> list[ScoredChunk]:
        """Retrieve top-k chunks using Reciprocal Rank Fusion (RRF) of dense vectors + BM25."""
        if not self._chunks:
            return []

        candidate_limit = max(top_k * 2, 16)
        bm25_ranked = self._bm25_search(
            query=query,
            file_name=file_name,
            top_k=candidate_limit,
        )
        dense_ranked = self._dense_search(
            query=query,
            file_name=file_name,
            top_k=candidate_limit,
        )

        if not dense_ranked:
            return bm25_ranked[:top_k]

        # Reciprocal Rank Fusion (RRF) combining dense vector ranks and BM25 keyword ranks
        rrf_k = 60
        fused_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}

        for rank, sc in enumerate(dense_ranked, start=1):
            cid = sc.chunk.chunk_id
            chunk_by_id[cid] = sc.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        for rank, sc in enumerate(bm25_ranked, start=1):
            cid = sc.chunk.chunk_id
            chunk_by_id[cid] = sc.chunk
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(
            fused_scores.keys(),
            key=lambda cid: fused_scores[cid],
            reverse=True,
        )[:top_k]

        return [
            ScoredChunk(chunk=chunk_by_id[cid], score=fused_scores[cid])
            for cid in ranked_ids
        ]

    def _dense_search(
        self,
        query: str,
        file_name: Optional[str] = None,
        top_k: int = 16,
    ) -> list[ScoredChunk]:
        """Dense vector search via Qdrant or in-memory cosine similarity."""
        query_vectors = self._embed_texts([query], task_type="retrieval_query")
        if query_vectors is None:
            return []

        if self.client is not None:
            try:
                query_filter = None
                if file_name:
                    query_filter = Filter(
                        must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
                    )

                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_vectors[0],
                    query_filter=query_filter,
                    limit=top_k,
                    with_payload=True,
                )
                results: list[ScoredChunk] = []
                for point in response.points:
                    payload = point.payload or {}
                    results.append(
                        ScoredChunk(
                            chunk=Chunk(
                                chunk_id=str(payload.get("chunk_id", point.id)),
                                text=str(payload.get("text", "")),
                                page_number=int(payload.get("page_number", 1)),
                                file_name=str(payload.get("file_name", "")),
                                chunk_index=int(payload.get("chunk_index", 0)),
                            ),
                            score=float(point.score or 0.0),
                        )
                    )
                if results:
                    return results
            except Exception as exc:
                logger.warning("Qdrant search failed, falling back to BM25: %s", exc)
                return []

        candidates = [
            c
            for c in self._chunks
            if (file_name is None or c.file_name == file_name)
            and c.chunk_id in self._vectors
        ]
        if not candidates:
            return []

        q_vec = query_vectors[0]
        return sorted(
            (
                ScoredChunk(
                    chunk=c,
                    score=_cosine_similarity(q_vec, self._vectors[c.chunk_id]),
                )
                for c in candidates
            ),
            key=lambda item: item.score,
            reverse=True,
        )[:top_k]

    def _bm25_search(
        self,
        query: str,
        file_name: Optional[str] = None,
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        """Keyword-based BM25 retrieval over in-memory chunks."""
        candidates = [
            c for c in self._chunks if file_name is None or c.file_name == file_name
        ]
        if not candidates:
            return []

        tokenized_corpus = [_tokenize(c.text) for c in candidates]
        bm25 = BM25Okapi(tokenized_corpus)
        query_tokens = _tokenize(query)

        if not query_tokens:
            return [ScoredChunk(chunk=c, score=0.0) for c in candidates[:top_k]]

        scores = bm25.get_scores(query_tokens)
        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]

        # If all BM25 scores are 0 (no keyword overlap), still return top candidates
        # so the LLM can evaluate and refuse if ungrounded.
        return [ScoredChunk(chunk=c, score=float(s)) for c, s in ranked]

    def list_documents(self) -> list[DocumentInfo]:
        """Return metadata for all ingested documents."""
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            counts[chunk.file_name] = counts.get(chunk.file_name, 0) + 1

        docs: list[DocumentInfo] = []
        for fname, page_count in self._doc_pages.items():
            docs.append(
                DocumentInfo(
                    file_name=fname,
                    page_count=page_count,
                    chunk_count=counts.get(fname, 0),
                )
            )
        return docs

    def delete_document(self, file_name: str) -> None:
        """Remove all chunks and metadata for a given document."""
        removed_ids = {c.chunk_id for c in self._chunks if c.file_name == file_name}
        for cid in removed_ids:
            self._vectors.pop(cid, None)
        self._chunks = [c for c in self._chunks if c.file_name != file_name]
        self._doc_pages.pop(file_name, None)
        if self.client is not None:
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=Filter(
                        must=[FieldCondition(key="file_name", match=MatchValue(value=file_name))]
                    ),
                )
            except Exception as exc:
                logger.debug("Qdrant delete skipped or failed for %s: %s", file_name, exc)


vector_store = VectorStore()

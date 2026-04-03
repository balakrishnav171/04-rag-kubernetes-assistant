"""
Hybrid retriever: semantic + keyword search over ChromaDB collections.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import chromadb
from langchain_openai import OpenAIEmbeddings
from loguru import logger


@dataclass
class RetrievedDoc:
    """A retrieved document with metadata and score."""
    doc_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    collection: str


class HybridRetriever:
    """
    Hybrid retriever combining semantic (vector) search with keyword filtering.
    Searches across multiple ChromaDB collections.
    """

    DEFAULT_COLLECTIONS = ["k8s_runbooks", "k8s_docs", "postmortems"]

    def __init__(
        self,
        chroma_host: str = "localhost",
        chroma_port: int = 8000,
        collections: Optional[List[str]] = None,
    ) -> None:
        self.client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        self.collections = collections or self.DEFAULT_COLLECTIONS
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self._collection_cache: Dict[str, Any] = {}
        logger.info(f"HybridRetriever initialized with collections: {self.collections}")

    def _get_collection(self, name: str):
        if name not in self._collection_cache:
            try:
                self._collection_cache[name] = self.client.get_collection(name)
            except Exception:
                logger.warning(f"Collection '{name}' not found — skipping")
                return None
        return self._collection_cache[name]

    def semantic_search(self, query: str, collection: str, n: int = 5) -> List[RetrievedDoc]:
        """Pure semantic (vector) search."""
        coll = self._get_collection(collection)
        if coll is None:
            return []

        embedding = self.embeddings.embed_query(query)
        results = coll.query(
            query_embeddings=[embedding],
            n_results=min(n, coll.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

        docs = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            docs.append(RetrievedDoc(
                doc_id=meta.get("runbook_name", "unknown"),
                content=doc,
                metadata=meta,
                score=1.0 - dist,  # Convert distance to similarity
                collection=collection,
            ))
        return docs

    def keyword_search(self, query: str, collection: str, n: int = 5) -> List[RetrievedDoc]:
        """Keyword-filtered search (ChromaDB where_document)."""
        coll = self._get_collection(collection)
        if coll is None:
            return []

        # Extract key terms from query
        terms = [t for t in query.lower().split() if len(t) > 4]
        if not terms:
            return self.semantic_search(query, collection, n)

        # Search with keyword filter on the most distinctive term
        keyword = max(terms, key=len)
        embedding = self.embeddings.embed_query(query)

        try:
            results = coll.query(
                query_embeddings=[embedding],
                n_results=min(n, coll.count() or 1),
                include=["documents", "metadatas", "distances"],
                where_document={"$contains": keyword},
            )
        except Exception:
            # Fallback to pure semantic if keyword filter returns no results
            return self.semantic_search(query, collection, n)

        docs = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            docs.append(RetrievedDoc(
                doc_id=meta.get("runbook_name", "unknown"),
                content=doc,
                metadata=meta,
                score=1.0 - dist,
                collection=collection,
            ))
        return docs

    def hybrid_search(
        self,
        query: str,
        collection: str = "k8s_runbooks",
        alpha: float = 0.7,
        n: int = 5,
    ) -> List[RetrievedDoc]:
        """
        Hybrid search combining semantic (alpha) and keyword (1-alpha) scores.
        alpha=1.0 → pure semantic; alpha=0.0 → pure keyword.
        """
        semantic_docs = self.semantic_search(query, collection, n)
        keyword_docs = self.keyword_search(query, collection, n)

        # Merge and re-score using RRF (Reciprocal Rank Fusion)
        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, RetrievedDoc] = {}

        for rank, doc in enumerate(semantic_docs):
            doc_scores[doc.doc_id] = doc_scores.get(doc.doc_id, 0) + alpha / (rank + 1)
            doc_map[doc.doc_id] = doc

        for rank, doc in enumerate(keyword_docs):
            doc_scores[doc.doc_id] = doc_scores.get(doc.doc_id, 0) + (1 - alpha) / (rank + 1)
            if doc.doc_id not in doc_map:
                doc_map[doc.doc_id] = doc

        # Sort by fused score
        sorted_ids = sorted(doc_scores, key=lambda k: doc_scores[k], reverse=True)[:n]
        return [doc_map[did] for did in sorted_ids if did in doc_map]

    def multi_collection_search(self, query: str, n: int = 5) -> List[RetrievedDoc]:
        """Search all available collections and merge results."""
        all_docs: List[RetrievedDoc] = []
        for collection in self.collections:
            docs = self.hybrid_search(query, collection=collection, n=n)
            all_docs.extend(docs)

        # Deduplicate by content hash and sort by score
        seen: set = set()
        unique_docs: List[RetrievedDoc] = []
        for doc in sorted(all_docs, key=lambda d: d.score, reverse=True):
            key = doc.content[:100]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        return unique_docs[:n]

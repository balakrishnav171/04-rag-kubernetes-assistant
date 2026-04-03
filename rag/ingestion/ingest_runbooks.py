"""
Ingest Kubernetes runbooks into ChromaDB for RAG-powered ops assistant.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from loguru import logger

RUNBOOKS_DIR = Path(__file__).parent.parent.parent / "data" / "runbooks"
COLLECTION_NAME = "k8s_runbooks"
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))


def extract_metadata(filename: str, content: str) -> Dict[str, Any]:
    """Extract severity, category, and tags from runbook filename and content."""
    name = filename.replace(".md", "").replace("-", "_")
    severity = "medium"
    category = "kubernetes"

    if any(w in filename for w in ["oom", "crash", "node-not", "etcd"]):
        severity = "critical" if "etcd" in filename else "high"
    elif any(w in filename for w in ["cpu", "deployment", "service"]):
        severity = "high"
    elif any(w in filename for w in ["alert-fatigue", "pvc"]):
        severity = "medium"

    if "database" in filename:
        category = "database"
    elif "etcd" in filename:
        category = "infrastructure"
    elif "alert" in filename:
        category = "observability"

    return {
        "runbook_name": name,
        "filename": filename,
        "severity": severity,
        "category": category,
    }


def load_runbooks(runbooks_dir: Path = RUNBOOKS_DIR) -> List[Document]:
    """Load all markdown runbooks from directory."""
    documents: List[Document] = []
    if not runbooks_dir.exists():
        logger.warning(f"Runbooks directory not found: {runbooks_dir}")
        return documents

    for md_file in sorted(runbooks_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        metadata = extract_metadata(md_file.name, content)
        documents.append(Document(page_content=content, metadata=metadata))
        logger.info(f"Loaded: {md_file.name} (severity={metadata['severity']})")

    logger.info(f"Total runbooks loaded: {len(documents)}")
    return documents


def split_documents(documents: List[Document], chunk_size: int = 500, overlap: int = 50) -> List[Document]:
    """Split documents into chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split {len(documents)} documents into {len(chunks)} chunks")
    return chunks


def embed_and_store(
    chunks: List[Document],
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 50,
) -> int:
    """Embed chunks and store in ChromaDB."""
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small")

    stored = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        texts = [c.page_content for c in batch]
        metadatas = [c.metadata for c in batch]

        # Deterministic IDs based on content hash
        ids = [hashlib.md5(t.encode()).hexdigest() for t in texts]
        vectors = embeddings_model.embed_documents(texts)

        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=texts,
            metadatas=metadatas,
        )
        stored += len(batch)
        logger.info(f"Stored batch {i//batch_size + 1}: {stored}/{len(chunks)} chunks")

    logger.success(f"Ingestion complete: {stored} chunks in collection '{collection_name}'")
    return stored


def main() -> None:
    logger.info("Starting K8s runbook ingestion...")
    docs = load_runbooks()
    if not docs:
        logger.error("No runbooks found. Exiting.")
        return
    chunks = split_documents(docs)
    count = embed_and_store(chunks)
    logger.success(f"Done. {count} chunks stored in ChromaDB.")


if __name__ == "__main__":
    main()

"""
RAG Kubernetes Operations Assistant — FastAPI backend.
"""
from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from loguru import logger
from pydantic import BaseModel

from rag.retrieval.retriever import HybridRetriever, RetrievedDoc

app = FastAPI(
    title="RAG K8s Ops Assistant",
    description="AI-powered Kubernetes troubleshooting assistant using RAG",
    version="1.0.0",
)

retriever = HybridRetriever(
    chroma_host=os.getenv("CHROMA_HOST", "localhost"),
    chroma_port=int(os.getenv("CHROMA_PORT", "8000")),
)

# In-memory session store (use Redis in production)
sessions: Dict[str, List[Dict]] = {}


class ChatRequest(BaseModel):
    session_id: str
    message: str
    collection: str = "k8s_runbooks"


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: List[Dict[str, Any]]
    tokens_used: int = 0


class SearchRequest(BaseModel):
    query: str
    collection: str = "k8s_runbooks"
    limit: int = 5
    alpha: float = 0.7


class SearchResponse(BaseModel):
    results: List[Dict[str, Any]]
    total: int


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    """Ask a question; get answer grounded in runbook context."""
    try:
        from langchain_openai import ChatOpenAI
        from langchain.schema import HumanMessage, SystemMessage, AIMessage

        # Retrieve relevant context
        docs = retriever.hybrid_search(req.message, collection=req.collection, n=3)

        context = "\n\n---\n\n".join(
            f"**{d.metadata.get('runbook_name', 'Unknown')}** (score={d.score:.2f}):\n{d.content}"
            for d in docs
        )

        # Build conversation history
        history = sessions.get(req.session_id, [])

        messages = [
            SystemMessage(content=(
                "You are an expert SRE assistant. Answer Kubernetes troubleshooting questions "
                "using the provided runbook context. Be concise and actionable. "
                "Always cite the runbook you referenced.\n\n"
                f"Context:\n{context}"
            ))
        ]
        for turn in history[-6:]:  # Last 3 turns
            messages.append(HumanMessage(content=turn["human"]))
            messages.append(AIMessage(content=turn["ai"]))
        messages.append(HumanMessage(content=req.message))

        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        response = llm.invoke(messages)
        answer = response.content

        # Save to session
        if req.session_id not in sessions:
            sessions[req.session_id] = []
        sessions[req.session_id].append({"human": req.message, "ai": answer})

        sources = [
            {
                "runbook": d.metadata.get("runbook_name"),
                "score": round(d.score, 3),
                "category": d.metadata.get("category"),
                "severity": d.metadata.get("severity"),
                "snippet": d.content[:200],
            }
            for d in docs
        ]

        return ChatResponse(
            session_id=req.session_id,
            answer=answer,
            sources=sources,
            tokens_used=response.usage_metadata.get("total_tokens", 0) if hasattr(response, "usage_metadata") else 0,
        )

    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search", response_model=SearchResponse)
async def search(query: str, collection: str = "k8s_runbooks", limit: int = 5) -> SearchResponse:
    """Semantic search over runbooks."""
    docs = retriever.hybrid_search(query, collection=collection, n=limit)
    results = [
        {
            "runbook": d.metadata.get("runbook_name"),
            "score": round(d.score, 3),
            "category": d.metadata.get("category"),
            "severity": d.metadata.get("severity"),
            "content": d.content[:500],
        }
        for d in docs
    ]
    return SearchResponse(results=results, total=len(results))


@app.get("/collections")
async def list_collections() -> Dict[str, Any]:
    """List available ChromaDB collections."""
    try:
        client = retriever.client
        collections = [c.name for c in client.list_collections()]
        return {"collections": collections, "total": len(collections)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/chat/{session_id}")
async def clear_session(session_id: str) -> Dict[str, str]:
    """Clear conversation history for a session."""
    sessions.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok", "version": "1.0.0", "service": "rag-k8s-assistant"}

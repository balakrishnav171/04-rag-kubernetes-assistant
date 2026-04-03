"""
Streamlit chat UI for RAG K8s Ops Assistant.
Run: streamlit run ui/app.py
"""
from __future__ import annotations

import uuid
import httpx
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(
    page_title="K8s Ops Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Kubernetes Operations Assistant")
st.caption("Powered by RAG + ChromaDB + GPT-4o | Ask me anything about K8s troubleshooting")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    collection = st.selectbox(
        "Knowledge Base",
        ["k8s_runbooks", "k8s_docs", "postmortems"],
        index=0,
    )
    st.divider()
    st.subheader("📚 Quick Queries")
    quick_queries = [
        "How do I fix CrashLoopBackOff?",
        "Pod OOMKilled — what do I do?",
        "Node NotReady troubleshooting steps",
        "PVC stuck in Pending state",
        "Service returning 503",
    ]
    for q in quick_queries:
        if st.button(q, use_container_width=True):
            st.session_state.quick_query = q

    st.divider()
    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                for src in msg["sources"]:
                    st.write(f"**{src['runbook']}** (score: {src['score']:.2f}) — {src['category']}")
                    st.caption(src.get("snippet", "")[:200])

# Handle quick query from sidebar
user_input = st.session_state.pop("quick_query", None)

# Chat input
prompt = st.chat_input("Ask about K8s troubleshooting...") or user_input
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching runbooks..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/chat",
                    json={
                        "session_id": st.session_state.session_id,
                        "message": prompt,
                        "collection": collection,
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data.get("sources", [])

                st.markdown(answer)
                if sources:
                    with st.expander(f"📚 Sources ({len(sources)})"):
                        for src in sources:
                            st.write(f"**{src['runbook']}** (score: {src['score']:.2f})")
                            st.caption(src.get("snippet", "")[:200])

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })

            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure the API server is running: `uvicorn api.main:app --port 8000`")

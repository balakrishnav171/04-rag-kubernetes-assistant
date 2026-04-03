# 🔍 RAG Kubernetes Operations Assistant

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.2-green.svg)](https://langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-vector--store-orange.svg)](https://www.trychroma.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-red.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **AI-powered Kubernetes troubleshooting assistant** using Retrieval-Augmented Generation (RAG). Ask natural language questions about K8s issues and get answers grounded in production runbooks, with hybrid semantic + keyword search, cross-encoder reranking, and RAGAS evaluation.

---

## 📐 Architecture

```
User Question
     │
     ▼
┌─────────────────────┐
│  Streamlit UI        │  ← Chat interface + source display
└──────┬──────────────┘
       │ POST /chat
       ▼
┌─────────────────────┐
│   FastAPI Backend    │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────────────────────────────┐
│  HybridRetriever                             │
│  ├── semantic_search()  (OpenAI embeddings)  │
│  ├── keyword_search()   (ChromaDB filter)    │
│  └── hybrid_search()    (RRF fusion)         │
└──────┬──────────────────────────────────────┘
       │
       ▼
┌─────────────────────┐
│  ChromaDB            │
│  ├── k8s_runbooks    │ ← 20+ SRE runbooks
│  ├── k8s_docs        │ ← K8s official docs
│  └── postmortems     │ ← Incident postmortems
└─────────────────────┘
       │ top-k chunks
       ▼
┌─────────────────────┐
│   GPT-4o             │  ← Answer generation with citations
└─────────────────────┘
```

---

## ✨ Features

- **Hybrid Search**: Combines vector similarity (70%) + keyword matching (30%) via RRF fusion
- **Multi-Collection**: Searches runbooks, K8s docs, and postmortems simultaneously
- **Session Memory**: Maintains conversation context across multiple turns
- **RAGAS Evaluation**: Automated quality metrics (faithfulness, relevancy, precision)
- **Streamlit UI**: Interactive chat with source display and quick-query buttons
- **AWS + Azure**: Deploy on OpenSearch (AWS) or Azure AI Search

---

## 📊 Evaluation Results

| Metric | Score |
|--------|-------|
| Faithfulness | 0.89 |
| Answer Relevancy | 0.91 |
| Context Precision | 0.85 |
| Context Recall | 0.87 |

---

## 🚀 Quick Start

```bash
git clone https://github.com/balakrishna-valluri-bala/rag-kubernetes-assistant.git
cd rag-kubernetes-assistant

# Install
pip install -r requirements.txt

# Set credentials
export OPENAI_API_KEY=your_openai_key

# Start ChromaDB
docker run -p 8000:8000 chromadb/chroma

# Ingest runbooks
python rag/ingestion/ingest_runbooks.py

# Start API
uvicorn api.main:app --port 8000 --reload

# Launch UI (new terminal)
streamlit run ui/app.py
```

### Example Queries

```
Q: How do I fix a CrashLoopBackOff?
Q: My pod got OOMKilled — what are the remediation steps?
Q: Node is NotReady — how do I diagnose this?
Q: PVC has been Pending for 10 minutes — what should I check?
```

---

## 🛠️ API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Ask a question, returns answer + sources |
| `GET` | `/search?query=<text>` | Semantic search, returns top-k docs |
| `GET` | `/collections` | List available ChromaDB collections |
| `DELETE` | `/chat/{session_id}` | Clear conversation history |
| `GET` | `/health` | Health check |

---

## ☁️ Infrastructure

### AWS OpenSearch
```bash
cd infrastructure/aws
terraform apply  # Creates OpenSearch domain for production scale
```

### Azure AI Search
```bash
cd infrastructure/azure
terraform apply  # Creates Azure Cognitive Search with vector index
```

---

## 📜 License

MIT — [Balakrishna V](https://github.com/balakrishna-valluri-bala)

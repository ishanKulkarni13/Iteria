# Startup Guide

This file documents common commands used to run Iteria.

## 1) Install dependencies

```powershell
uv sync
```

RAG extras:

```powershell
uv sync --extra rag
uv run python -m spacy download en_core_web_sm
```

LLM extras (Gemini):

```powershell
uv sync --extra llm
```

Visualization extras (PCA):

```powershell
uv sync --extra viz
```

## 2) Configure environment

Edit `.env` at the repo root. Set your Gemini API key:

```
GEMINI_API_KEY=YOUR_KEY
```

Common flags:

```
ITERIA_USE_LLM_GENERATOR=true
ITERIA_LLM_PROVIDER=gemini
ITERIA_LLM_MODEL=gemini-2.5-flash
ITERIA_LLM_USE_MEMORY=true
ITERIA_MEMORY_MAX_TURNS=6
ITERIA_CRITIC_ALWAYS_APPROVE=true
```

## 3) Ingest documents (Chroma)

```powershell
uv run python -m engine.rag.ingest --docs-dir data/docs --reset
```

With live logs:

```powershell
uv run python -m engine.rag.ingest --docs-dir data/docs --reset --log-stdout-human
```

## 4) Start API server

```powershell
uv run uvicorn interfaces.fastapi.app:app --reload --port 8000
```

Open Swagger UI:

- http://127.0.0.1:8000/docs

## 5) Optional: Enable Chroma retrieval

```
ITERIA_USE_CHROMA_RETRIEVER=true
ITERIA_CHROMA_PERSIST_DIR=data/vector_db
ITERIA_CHROMA_COLLECTION_NAME=iteria
```

## 6) Optional: Visualize embeddings (PCA)

```powershell
uv run python -m engine.rag.visualize_embeddings --log-file data/logs/ingest.jsonl
```

Save to file:

```powershell
uv run python -m engine.rag.visualize_embeddings --log-file data/logs/ingest.jsonl --out data/logs/embeddings_pca.png
```

# Module Ownership & Boundaries

This file helps multiple developers work in parallel with minimal conflicts.

## Engine Core (routing + orchestration)

- `engine/core/engine.py`
- Owns iteration loop and wiring only
- No provider-specific LLM logic

## Retrieval

- `engine/core/retriever.py`
- `engine/rag/*` (ingest, embeddings, vector store)

## Generation

- Extractive generator: `engine/core/generator.py`
- LLM generator: `engine/llm/generator.py`

## Critic

- Heuristic critic: `engine/core/critic.py`
- Always-approve critic: `engine/core/critic.py`

## Memory

- Single-session memory: `engine/memory/session.py`

## API

- FastAPI: `interfaces/fastapi/app.py`

## Docs

- Architecture: `docs/core-architecture.md`
- Endpoints: `docs/endpoints.md`
- LLM: `docs/llm-integration.md`
- Memory: `docs/memory.md`

## Rules

- Keep cross-module imports minimal
- Prefer new modules over editing core logic
- Update docs when behavior or config changes

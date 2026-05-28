# Memory (Single Session)

This project currently targets a single active user session with short-lived memory.

## What is stored

- In-memory turns: pairs of (user, assistant)
- No disk persistence
- Resets on server restart

## Configuration

```
ITERIA_LLM_USE_MEMORY=true
ITERIA_MEMORY_MAX_TURNS=6
```

If `ITERIA_MEMORY_MAX_TURNS=0`, memory is effectively disabled.

## Implementation

- `engine/memory/session.py` stores the conversation turns
- The LLM generator injects this history into the prompt for continuity

## Upgrade path

When you need multi-user or persistent memory:

- Replace `SingleSessionMemory` with a database-backed store
- Add per-user/session IDs
- Add summarization to cap token growth

# LLM Integration (Gemini)

This document describes how the LLM generator is wired and how to enable it.

## Overview

- Provider: Gemini Developer API (Google AI Studio)
- SDK: Google GenAI (`google-genai`)
- Current phase: generator only, critic can be forced to always approve

## Install

```powershell
uv sync --extra llm
```

## API Key

Create a key in Google AI Studio and set it as an environment variable:

```powershell
$env:GEMINI_API_KEY = "YOUR_KEY"
```

You can also use `GOOGLE_API_KEY`. If both are set, `GOOGLE_API_KEY` wins.

## Enable LLM Generator

Set env vars (or `.env`):

```
ITERIA_USE_LLM_GENERATOR=true
ITERIA_LLM_PROVIDER=gemini
ITERIA_LLM_MODEL=gemini-2.5-flash
ITERIA_LLM_TEMPERATURE=
ITERIA_LLM_USE_MEMORY=true
ITERIA_MEMORY_MAX_TURNS=6
ITERIA_CRITIC_ALWAYS_APPROVE=true
```

## Output Format

The generator prompts Gemini to return JSON:

```json
{
  "answer": "...",
  "citations": [{ "chunk_id": "doc::chunk0", "quote": "short excerpt" }]
}
```

If parsing fails, the raw text is used and citations are empty.

## Notes

- This phase uses short-term in-memory chat history only.
- If `ITERIA_CRITIC_ALWAYS_APPROVE=true`, the critic does not retry or rewrite.
- If the API key is missing, startup will fail with a clear error message.

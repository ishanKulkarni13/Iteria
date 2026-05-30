# LLM Generator Layer

This document tracks the architecture, responsibilities, and ongoing changes in the LLM Generator layer (`engine/llm/`).

## Overview
The LLM Generator layer is responsible for taking retrieved context chunks and the user's query, and generating a grounded response using a Large Language Model (currently Gemini via the Google GenAI SDK).

## Key Components

### `gemini_client.py`
A wrapper around the `google-genai` client. Manages the API connection, keys, and model config.

**Methods:**
- `_build_config(response_schema)` — Shared helper that constructs a `GenerateContentConfig` from current settings. Centralizes config-building so both `generate` and `generate_stream` remain consistent.
- `generate(prompt, response_schema)` — Blocking call. Returns the full response text as a `str`.
- `generate_stream(prompt, response_schema)` — Streaming call. Returns an `Iterator[str]` of raw text chunks (may be partial JSON when `response_schema` is set). Uses the SDK's `generate_content_stream()`.

### `generator.py`
Contains `GeminiGroundedGenerator`, which implements the generator interface for the Iteria engine.

**Methods:**
- `generate(query, contexts)` — Blocking generation. Constructs the prompt, calls `GeminiClient.generate()`, parses the response into a `DraftAnswer`, and updates session memory.
- `generate_stream(query, contexts)` — Streaming generation. Constructs the same prompt, passes it to `GeminiClient.generate_stream()`, and delegates to `_stream_text_from_json_stream()`. After the stream is exhausted, the full accumulated JSON is parsed for citation validation and memory updates.
- `_stream_text_from_json_stream(stream, raw_chunks)` — Custom on-the-fly JSON text field parser. Because we use `response_schema=DraftAnswer`, the API streams chunks of a JSON string. This parser locates the `"text"` field value, decodes escape sequences character by character, and yields only the decoded text. All raw chunks are accumulated in `raw_chunks` for post-stream citation + memory processing.
- `_build_prompt(query, contexts)` — Constructs the prompt with context, history, and question.
- `_parse_response(text, contexts)` — Validates the full JSON using `DraftAnswer.model_validate_json()` and filters citations to known chunk IDs.

## FastAPI Streaming Endpoint

The FastAPI interface exposes a new endpoint:
- **`POST /api/v1/iteria/generate_stream`** — Uses the same `GenerateRequest` body as `/generate`. Returns a `StreamingResponse` with `media_type="text/plain"`, streaming the answer text as it arrives from the Gemini API.

## Completed Work (Current Status)

- **[Completed]** **Native Structured Outputs** — `response_schema=DraftAnswer` and `response_mime_type="application/json"` are used for all generation. Manual regex JSON extraction has been fully removed; `DraftAnswer.model_validate_json()` is used instead.
- **[Completed]** **Refactored `_build_config`** — Config construction shared between `generate` and `generate_stream` via a private helper, eliminating code duplication.
- **[Completed]** **Streaming Responses** — `GeminiClient.generate_stream()` added (uses `generate_content_stream`). `GeminiGroundedGenerator.generate_stream()` added with the custom `_stream_text_from_json_stream` parser. `BaseGenerator` protocol updated. `ExtractiveGroundedGenerator` implements a single-chunk fallback. FastAPI `/generate_stream` endpoint added.

## API Interaction Summary

| Method | Returns | LLM Blocking? | Memory Updated? |
|---|---|---|---|
| `GeminiClient.generate()` | `str` (full raw JSON) | Yes | N/A |
| `GeminiClient.generate_stream()` | `Iterator[str]` (raw JSON chunks) | No | N/A |
| `GeminiGroundedGenerator.generate()` | `DraftAnswer` | Yes | Yes (inline) |
| `GeminiGroundedGenerator.generate_stream()` | `Iterator[str]` (text chunks) | No | Yes (post-stream) |

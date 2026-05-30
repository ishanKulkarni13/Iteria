from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from engine.config.prompts import GENERATOR_SYSTEM
from engine.llm.gemini_client import GeminiClient, GeminiConfig
from engine.memory.session import SingleSessionMemory
from engine.models import Citation, DraftAnswer, RetrievedItem


@dataclass(frozen=True)
class GeminiGeneratorConfig:
	model: str = "gemini-2.5-flash"
	temperature: float | None = None
	use_memory: bool = True
	system_instruction: str = GENERATOR_SYSTEM


class GeminiGroundedGenerator:
	"""LLM-backed generator using Gemini with optional short-term memory."""

	def __init__(
		self,
		*,
		config: GeminiGeneratorConfig,
		memory: SingleSessionMemory | None = None,
		api_key: str | None = None,
	) -> None:
		self._config = config
		self._memory = memory if config.use_memory else None
		self._client = GeminiClient(
			config=GeminiConfig(
				model=config.model,
				api_key=api_key,
				temperature=config.temperature,
				system_instruction=config.system_instruction,
			)
		)

	# ------------------------------------------------------------------
	# Blocking generation
	# ------------------------------------------------------------------

	def generate(self, query: str, *, contexts: list[RetrievedItem]) -> DraftAnswer:
		"""Blocking generation. Returns a fully-parsed DraftAnswer."""
		prompt = self._build_prompt(query=query, contexts=contexts)
		raw = self._client.generate(prompt=prompt, response_schema=DraftAnswer)
		draft = self._parse_response(raw, contexts=contexts)
		if self._memory is not None:
			self._memory.add_turn(user_text=query, assistant_text=draft.text)
		return draft

	# ------------------------------------------------------------------
	# Streaming generation
	# ------------------------------------------------------------------

	def generate_stream(self, query: str, *, contexts: list[RetrievedItem]) -> Iterator[str]:
		"""Stream the answer text in real time.

		Yields decoded text chunks as they arrive from the Gemini API.
		After the stream is exhausted, citation validation and memory updates
		are performed using the fully accumulated JSON response.
		"""
		prompt = self._build_prompt(query=query, contexts=contexts)
		raw_chunks: list[str] = []

		# Consume the raw JSON stream, yielding only the decoded text field.
		yield from self._stream_text_from_json_stream(
			self._client.generate_stream(prompt=prompt, response_schema=DraftAnswer),
			raw_chunks,
		)

		# After streaming completes, parse the full JSON for citations + memory.
		full_raw = "".join(raw_chunks)
		draft = self._parse_response(full_raw, contexts=contexts)
		if self._memory is not None:
			self._memory.add_turn(user_text=query, assistant_text=draft.text)

	def _stream_text_from_json_stream(
		self,
		stream: Iterator[str],
		raw_chunks: list[str],
	) -> Iterator[str]:
		"""Parse and yield only the `text` field value from a streaming JSON response.

		The Gemini API streams chunks of a JSON string like:
		  `{"text": "Hello Wor`  →  `ld", "citations": [...]}`
		This helper extracts and decodes only the `text` field on-the-fly,
		while `raw_chunks` accumulates everything for later parsing.
		"""
		buffer = ""
		in_text_value = False  # True once we've found the opening quote of the text value
		escaped = False
		finished_text = False  # True once we've emitted the full text field

		for chunk in stream:
			raw_chunks.append(chunk)

			if finished_text:
				# Keep consuming (and accumulating) the rest of the stream for citations.
				continue

			buffer += chunk

			# ----------------------------------------------------------
			# Locate the start of the "text" field value if not found yet.
			# ----------------------------------------------------------
			if not in_text_value:
				idx = buffer.find('"text"')
				if idx != -1:
					colon_idx = buffer.find(':', idx + len('"text"'))
					if colon_idx != -1:
						# Skip whitespace then find the opening quote of the value.
						quote_idx = buffer.find('"', colon_idx + 1)
						if quote_idx != -1:
							# Discard the JSON preamble; start parsing the value.
							buffer = buffer[quote_idx + 1:]
							in_text_value = True

			# ----------------------------------------------------------
			# Parse the text value character by character, respecting escapes.
			# ----------------------------------------------------------
			if in_text_value:
				decoded: list[str] = []
				consumed = 0

				for char in buffer:
					if escaped:
						escape_map = {'n': '\n', 't': '\t', 'r': '\r', 'f': '\f', 'b': '\b'}
						decoded.append(escape_map.get(char, char))
						escaped = False
						consumed += 1
					elif char == '\\':
						escaped = True
						consumed += 1
					elif char == '"':
						# Closing quote — text field ends here.
						in_text_value = False
						finished_text = True
						consumed += 1
						break
					else:
						decoded.append(char)
						consumed += 1

				if decoded:
					yield "".join(decoded)

				# Drop the consumed characters from the buffer.
				buffer = buffer[consumed:]

	# ------------------------------------------------------------------
	# Helpers
	# ------------------------------------------------------------------

	def _build_prompt(self, *, query: str, contexts: list[RetrievedItem]) -> str:
		context_lines: list[str] = []
		for item in contexts:
			context_lines.append(f"- id: {item.chunk_id}")
			context_lines.append(f"  text: {item.text.strip()}")
		context_block = "\n".join(context_lines).strip() or "(no context)"

		history_block = ""
		if self._memory is not None:
			history_block = self._memory.format_history()

		return (
			"If the context is insufficient, answer politely and leave citations empty.\n\n"
			"Context:\n"
			f"{context_block}\n\n"
			f"{history_block}\n\n"
			f"Question: {query}\n"
		)

	def _parse_response(
		self,
		text: str,
		*,
		contexts: list[RetrievedItem],
	) -> DraftAnswer:
		try:
			draft = DraftAnswer.model_validate_json(text)
		except Exception:
			return DraftAnswer(text=text.strip() or "No answer generated.", citations=[])

		valid_ids = {c.chunk_id for c in contexts}
		valid_citations: list[Citation] = []
		for c in draft.citations:
			if c.chunk_id in valid_ids:
				valid_citations.append(c)

		return DraftAnswer(text=draft.text.strip() or "No answer generated.", citations=valid_citations)

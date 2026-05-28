from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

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

	def generate(self, query: str, *, contexts: list[RetrievedItem]) -> DraftAnswer:
		prompt = self._build_prompt(query=query, contexts=contexts)
		raw = self._client.generate(prompt=prompt)
		answer, citations = self._parse_response(raw, contexts=contexts)
		if self._memory is not None:
			self._memory.add_turn(user_text=query, assistant_text=answer)
		return DraftAnswer(text=answer, citations=citations)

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
			"Return JSON only with keys: answer (string) and citations (list).\n"
			"Citations must be a list of objects with keys: chunk_id, quote.\n"
			"If the context is insufficient, answer politely and set citations to [].\n\n"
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
	) -> tuple[str, list[Citation]]:
		payload = self._extract_json(text)
		if payload is None:
			return text.strip() or "No answer generated.", []

		answer = str(payload.get("answer") or "").strip() or "No answer generated."
		citations_raw = payload.get("citations")
		citations: list[Citation] = []
		if isinstance(citations_raw, list):
			valid_ids = {c.chunk_id for c in contexts}
			for item in citations_raw:
				if not isinstance(item, dict):
					continue
				chunk_id = str(item.get("chunk_id") or "").strip()
				if not chunk_id or (valid_ids and chunk_id not in valid_ids):
					continue
				quote = item.get("quote")
				quote_str = str(quote).strip() if quote is not None else None
				citations.append(Citation(chunk_id=chunk_id, quote=quote_str))
		return answer, citations

	def _extract_json(self, text: str) -> dict[str, Any] | None:
		try:
			return json.loads(text)
		except json.JSONDecodeError:
			pass
		start = text.find("{")
		end = text.rfind("}")
		if start == -1 or end == -1 or end <= start:
			return None
		try:
			return json.loads(text[start : end + 1])
		except json.JSONDecodeError:
			return None

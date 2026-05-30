from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterator

from pydantic import BaseModel
from google import genai
from google.genai import types


@dataclass(frozen=True)
class GeminiConfig:
	model: str = "gemini-2.5-flash"
	api_key: str | None = None
	temperature: float | None = None
	system_instruction: str | None = None


class GeminiClient:
	def __init__(self, *, config: GeminiConfig) -> None:
		api_key = config.api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
		if not api_key:
			raise ValueError(
				"Gemini API key not configured. Set GEMINI_API_KEY or GOOGLE_API_KEY."
			)
		self._config = config
		self._client = genai.Client(api_key=api_key)

	def _build_config(self, response_schema: type[BaseModel] | None = None) -> types.GenerateContentConfig | None:
		"""Build a GenerateContentConfig from current settings. Returns None if no options are set."""
		config_kwargs: dict[str, Any] = {}
		if self._config.system_instruction:
			config_kwargs["system_instruction"] = self._config.system_instruction
		if self._config.temperature is not None:
			config_kwargs["temperature"] = float(self._config.temperature)
		if response_schema is not None:
			config_kwargs["response_mime_type"] = "application/json"
			config_kwargs["response_schema"] = response_schema
		return types.GenerateContentConfig(**config_kwargs) if config_kwargs else None

	def generate(self, *, prompt: str, response_schema: type[BaseModel] | None = None) -> str:
		"""Generate a complete response (blocking). Returns the full text as a string."""
		cfg = self._build_config(response_schema)
		if cfg:
			response = self._client.models.generate_content(
				model=self._config.model,
				contents=prompt,
				config=cfg,
			)
		else:
			response = self._client.models.generate_content(
				model=self._config.model,
				contents=prompt,
			)
		return str(response.text or "").strip()

	def generate_stream(self, *, prompt: str, response_schema: type[BaseModel] | None = None) -> Iterator[str]:
		"""Stream response chunks from the Gemini API.

		Yields raw text chunks (may be partial JSON when response_schema is set).
		The caller is responsible for accumulating and parsing these chunks.
		"""
		cfg = self._build_config(response_schema)
		if cfg:
			response_stream = self._client.models.generate_content_stream(
				model=self._config.model,
				contents=prompt,
				config=cfg,
			)
		else:
			response_stream = self._client.models.generate_content_stream(
				model=self._config.model,
				contents=prompt,
			)
		for chunk in response_stream:
			yield chunk.text or ""

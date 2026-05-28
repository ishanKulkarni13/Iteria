from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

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

	def generate(self, *, prompt: str) -> str:
		config_kwargs: dict[str, Any] = {}
		if self._config.system_instruction:
			config_kwargs["system_instruction"] = self._config.system_instruction
		if self._config.temperature is not None:
			config_kwargs["temperature"] = float(self._config.temperature)

		if config_kwargs:
			config = types.GenerateContentConfig(**config_kwargs)
			response = self._client.models.generate_content(
				model=self._config.model,
				contents=prompt,
				config=config,
			)
		else:
			response = self._client.models.generate_content(
				model=self._config.model,
				contents=prompt,
			)

		return str(response.text or "").strip()

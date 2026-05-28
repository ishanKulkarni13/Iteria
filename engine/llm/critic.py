from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from engine.config.prompts import CRITIC_SYSTEM
from engine.config.settings import Settings
from engine.llm.gemini_client import GeminiClient, GeminiConfig
from engine.models import (
    CriticResult,
    CriticScores,
    DraftAnswer,
    RetrievedItem,
    compute_overall_score,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeminiCriticConfig:
	model: str = "gemini-2.5-flash"
	temperature: float | None = None
	system_instruction: str = CRITIC_SYSTEM


class GeminiCritic:
	"""LLM-backed critic using Gemini to semantically evaluate groundedness,
	relevance, and completeness.

	Prompt engineering:
	  - Instructs Gemini to return strict JSON with four keys.
	  - Two-stage JSON extraction handles markdown code fences or prose wrapping.

	Error handling:
	  - API failures degrade gracefully: returns a retry=True result with the
	    error message in feedback instead of propagating an exception.
	"""

	def __init__(
		self,
		*,
		settings: Settings,
		config: GeminiCriticConfig | None = None,
		api_key: str | None = None,
	) -> None:
		self._settings = settings
		self._config = config or GeminiCriticConfig(
			model=settings.critic_llm_model,
			temperature=settings.critic_llm_temperature,
		)
		self._client = GeminiClient(
			config=GeminiConfig(
				model=self._config.model,
				api_key=api_key,
				temperature=self._config.temperature,
				system_instruction=self._config.system_instruction,
			)
		)

	# ── Public interface ────────────────────────────────────────────────────

	def evaluate(
		self,
		query: str,
		*,
		draft: DraftAnswer,
		contexts: list[RetrievedItem],
	) -> CriticResult:
		if not contexts:
			return self._reject(feedback="No context was retrieved.")

		prompt = self._build_prompt(query=query, draft=draft, contexts=contexts)

		# FIX: catch all API / network errors — never crash the engine loop
		try:
			raw = self._client.generate(prompt=prompt)
		except Exception as exc:
			return self._reject(
				feedback=f"GeminiCritic API error: {exc}. Falling back to retry."
			)

		payload = self._extract_json(raw)
		if payload is None:
			return self._reject(
				feedback="Critic failed to parse LLM evaluation response JSON."
			)

		groundedness = self._safe_float(payload, "groundedness")
		relevance = self._safe_float(payload, "relevance")
		completeness = self._safe_float(payload, "completeness")
		feedback = str(payload.get("feedback") or "No feedback provided.").strip()

		# Clamp to valid range before passing to the shared formula
		groundedness = max(0.0, min(1.0, groundedness))
		relevance = max(0.0, min(1.0, relevance))
		completeness = max(0.0, min(1.0, completeness))

		# FIX: use shared utility — single source of truth, configurable weights
		overall = compute_overall_score(
			groundedness=groundedness,
			relevance=relevance,
			completeness=completeness,
			w_groundedness=self._settings.critic_weight_groundedness,
			w_relevance=self._settings.critic_weight_relevance,
			w_completeness=self._settings.critic_weight_completeness,
		)

		should_retry = (
			overall < self._settings.accept_overall_threshold
			or groundedness < self._settings.min_groundedness
			or relevance < self._settings.min_relevance
			or completeness < self._settings.min_completeness
		)

		# ── Structured debug logging ────────────────────────────────────────
		logger.debug(
			"GeminiCritic evaluated | model=%s "
			"groundedness=%.3f relevance=%.3f completeness=%.3f overall=%.3f",
			self._config.model,
			groundedness,
			relevance,
			completeness,
			overall,
		)
		logger.debug(
			"GeminiCritic decision | should_retry=%s feedback=%r",
			should_retry,
			feedback,
		)

		return CriticResult(
			scores=CriticScores(
				groundedness=groundedness,
				completeness=completeness,
				relevance=relevance,
				overall=overall,
			),
			feedback=feedback,
			should_retry=should_retry,
		)

	# ── Private helpers ──────────────────────────────────────────────────────

	def _reject(self, *, feedback: str) -> CriticResult:
		"""Return a zero-score, should_retry=True result for failure cases."""
		return CriticResult(
			scores=CriticScores(groundedness=0.0, completeness=0.0, relevance=0.0, overall=0.0),
			feedback=feedback,
			should_retry=True,
		)

	@staticmethod
	def _safe_float(payload: dict[str, Any], key: str) -> float:
		try:
			return float(payload.get(key, 0.0))
		except (ValueError, TypeError):
			return 0.0

	def _build_prompt(
		self,
		*,
		query: str,
		draft: DraftAnswer,
		contexts: list[RetrievedItem],
	) -> str:
		context_lines: list[str] = []
		for item in contexts:
			context_lines.append(f"- id: {item.chunk_id}")
			context_lines.append(f"  text: {item.text.strip()}")
		# No dead-code fallback — callers guarantee contexts is non-empty
		context_block = "\n".join(context_lines).strip()

		citations_lines: list[str] = []
		for c in draft.citations:
			citations_lines.append(f"- chunk_id: {c.chunk_id}")
			if c.quote:
				citations_lines.append(f"  quote: {c.quote}")
		citations_block = "\n".join(citations_lines).strip() or "(no citations)"

		return (
			"Return JSON only with exactly these four keys:\n"
			'- "groundedness": float 0.0–1.0. High if ALL claims are supported by context.\n'
			'- "relevance":    float 0.0–1.0. High if the answer directly addresses the query.\n'
			'- "completeness": float 0.0–1.0. High if all aspects of the query are answered.\n'
			'- "feedback":     string. Actionable description of hallucinations or gaps.\n\n'
			"User Query:\n"
			f"{query}\n\n"
			"Context Chunks:\n"
			f"{context_block}\n\n"
			"Draft Answer:\n"
			f"{draft.text}\n\n"
			"Draft Citations:\n"
			f"{citations_block}\n"
		)

	def _extract_json(self, text: str) -> dict[str, Any] | None:
		"""Two-stage extraction: direct parse → brace-scan fallback."""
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

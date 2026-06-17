from __future__ import annotations

import logging
import re

from engine.config.settings import Settings
from engine.models import (
	CriticResult,
	CriticScores,
	DraftAnswer,
	RetrievedItem,
	compute_overall_score,
)

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
	"""Lower-case alpha-numeric token set (min length 2)."""
	return {t for t in re.findall(r"[a-zA-Z0-9]{2,}", text.lower())}


class SimpleCritic:
	"""Heuristic critic: token-overlap relevance + citation substring groundedness.

	Operates entirely in-process with zero external calls. Use this as the
	default when latency / cost matter more than semantic precision. Swap for
	``GeminiCritic`` when LLM-grade accuracy is required.

	Scoring dimensions
	------------------
	relevance      Token overlap between query and draft.
	completeness   Relevance coverage + answer-length heuristic.
	groundedness   Fraction of citations whose quotes appear verbatim in context.
	               Zero citations → neutral 0.5 (not penalised as hallucination).
	overall        Configurable weighted sum via ``Settings.critic_weight_*``.
	"""

	def __init__(self, *, settings: Settings) -> None:
		self._settings = settings

	def evaluate(
		self,
		query: str,
		*,
		draft: DraftAnswer,
		contexts: list[RetrievedItem],
	) -> CriticResult:
		query_tokens = _tokenize(query)
		answer_tokens = _tokenize(draft.text)

		# ── Relevance ──────────────────────────────────────────────────────
		relevance = (
			len(query_tokens & answer_tokens) / len(query_tokens)
			if query_tokens
			else 0.0
		)

		# If the LLM is declining to answer, force relevance to 0 to trigger a retry
		draft_lower = draft.text.lower()
		declined_phrases = [
			"i cannot provide",
			"i apologize",
			"i am sorry",
			"not present in the",
			"provided context",
			"does not mention",
		]
		if any(phrase in draft_lower for phrase in declined_phrases):
			relevance = 0.0

		# ── Completeness ───────────────────────────────────────────────────
		length_bonus = 1.0 if len(draft.text.strip()) >= 60 else 0.5
		completeness = min(1.0, relevance * 0.7 + 0.3 * length_bonus)
		
		if relevance == 0.0:
			completeness = 0.0

		# ── Groundedness ───────────────────────────────────────────────────
		# Three distinct states:
		#   no citations  → 0.5 neutral (cannot verify, not a hallucination signal)
		#   all fail      → 0.0 (strong hallucination signal)
		#   some pass     → ratio of verified citations
		if not draft.citations:
			groundedness = 0.5
		else:
			retrieved_ids = {c.chunk_id for c in contexts}
			quoted_ok = 0
			for citation in draft.citations:
				if citation.chunk_id not in retrieved_ids:
					continue
				if citation.quote is None:
					quoted_ok += 1
					continue
				ctx = next(
					(c for c in contexts if c.chunk_id == citation.chunk_id), None
				)
				if ctx:
					quote_norm = " ".join(citation.quote.replace("…", "").split())
					ctx_norm = " ".join(ctx.text.split())
					if quote_norm[:40] and quote_norm[:40] in ctx_norm:
						quoted_ok += 1
			groundedness = quoted_ok / len(draft.citations)

		# ── Overall (shared utility — single source of truth) ──────────────
		overall = compute_overall_score(
			groundedness=groundedness,
			relevance=relevance,
			completeness=completeness,
			w_groundedness=self._settings.critic_weight_groundedness,
			w_relevance=self._settings.critic_weight_relevance,
			w_completeness=self._settings.critic_weight_completeness,
		)

		# ── Structured debug logging ────────────────────────────────────────
		logger.debug(
			"SimpleCritic evaluated | "
			"groundedness=%.3f relevance=%.3f completeness=%.3f overall=%.3f",
			groundedness,
			relevance,
			completeness,
			overall,
		)

		# ── Feedback assembly ───────────────────────────────────────────────
		missing_terms: list[str] = []
		if query_tokens:
			missing_terms = sorted(list(query_tokens - answer_tokens))[:8]

		parts: list[str] = []
		if not contexts:
			parts.append("No context was retrieved.")
		if groundedness < self._settings.min_groundedness:
			parts.append(
				"Low groundedness: add explicit citations or remove unsupported claims."
			)
		if relevance < self._settings.min_relevance:
			parts.append("Low relevance: answer does not align with the question.")
		if completeness < self._settings.min_completeness:
			parts.append("Low completeness: the answer is missing requested details.")
		if missing_terms:
			parts.append(f"Missing terms: {', '.join(missing_terms)}")

		feedback = " ".join(parts).strip() or "Looks good."

		should_retry = (
			overall < self._settings.accept_overall_threshold
			or groundedness < self._settings.min_groundedness
			or relevance < self._settings.min_relevance
			or completeness < self._settings.min_completeness
			or not contexts
		)

		logger.debug(
			"SimpleCritic decision | should_retry=%s feedback=%r",
			should_retry,
			feedback,
		)

		return CriticResult(
			scores=CriticScores(
				groundedness=float(groundedness),
				completeness=float(completeness),
				relevance=float(relevance),
				overall=float(overall),
			),
			feedback=feedback,
			should_retry=bool(should_retry),
		)


__all__ = ["SimpleCritic"]

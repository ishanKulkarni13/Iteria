from __future__ import annotations

import logging

from engine.models import CriticResult, CriticScores, DraftAnswer, RetrievedItem

logger = logging.getLogger(__name__)


class AlwaysApproveCritic:
	"""Development/debug critic stub that always approves with perfect scores.

	Use during:
	  - Early development when the generator is being tuned.
	  - Integration tests where the critic loop must not interfere.
	  - Benchmarking generator throughput without critic overhead.

	⚠️  Never use in production — it bypasses all quality validation.
	Enable via: ITERIA_CRITIC_ALWAYS_APPROVE=true
	"""

	def __init__(self) -> None:
		pass  # intentionally no settings — this critic has no configurable behaviour

	def evaluate(
		self,
		query: str,
		*,
		draft: DraftAnswer,
		contexts: list[RetrievedItem],
	) -> CriticResult:
		del query, draft, contexts  # unused — always approves regardless of content
		logger.debug("AlwaysApproveCritic: bypassing all quality checks → Approved.")
		return CriticResult(
			scores=CriticScores(
				groundedness=1.0,
				completeness=1.0,
				relevance=1.0,
				overall=1.0,
			),
			feedback="Approved.",
			should_retry=False,
		)


__all__ = ["AlwaysApproveCritic"]

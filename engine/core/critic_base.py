from __future__ import annotations

from typing import Protocol

from engine.models import CriticResult, DraftAnswer, RetrievedItem


class BaseCritic(Protocol):
	"""Structural protocol satisfied by all critic implementations.

	The engine depends on this interface exclusively — never on concrete classes.
	Any class with a matching ``evaluate`` signature satisfies this protocol
	automatically (no inheritance required).
	"""

	def evaluate(
		self,
		query: str,
		*,
		draft: DraftAnswer,
		contexts: list[RetrievedItem],
	) -> CriticResult:
		"""Evaluate the quality of a draft answer against retrieved context.

		Args:
			query:    The original user query for this iteration.
			draft:    The candidate answer produced by the generator.
			contexts: The document chunks retrieved for this iteration.

		Returns:
			A ``CriticResult`` containing per-dimension scores, human-readable
			feedback, and a ``should_retry`` flag that drives the rewrite loop.
		"""
		raise NotImplementedError


__all__ = ["BaseCritic"]

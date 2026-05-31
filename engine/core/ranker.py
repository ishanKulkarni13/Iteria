from __future__ import annotations

from typing import Protocol

from engine.models import RetrievedItem
from engine.config.settings import Settings


class BaseRanker(Protocol):
    def rank(self, query: str, contexts: list[RetrievedItem], top_k: int) -> list[RetrievedItem]:
        """Rank and return the top_k retrieved items for the given query."""
        ...


class DummyRanker:
    """A placeholder ranker that returns contexts as-is."""

    def __init__(self, *, settings: Settings | None = None) -> None:
        self.settings = settings

    def rank(self, query: str, contexts: list[RetrievedItem], top_k: int) -> list[RetrievedItem]:
        return contexts[:top_k]


class CrossEncoderRanker:
    """Ranker that uses a HuggingFace cross-encoder for high-accuracy scoring."""

    def __init__(self, *, settings: Settings) -> None:
        self.settings = settings
        # Lazy import so the rest of the project can run without it if unused
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(self.settings.ranker_model)

    def rank(self, query: str, contexts: list[RetrievedItem], top_k: int) -> list[RetrievedItem]:
        if not contexts:
            return []

        # CrossEncoder expects pairs of (query, document)
        pairs = [[query, ctx.text] for ctx in contexts]
        scores = self._model.predict(pairs)

        # Update the scores on the items
        for idx, score in enumerate(scores):
            # We convert the score to float since predict returns numpy floats
            contexts[idx].score = float(score)

        # Sort descending by the new score
        ranked = sorted(contexts, key=lambda x: x.score, reverse=True)
        return ranked[:top_k]

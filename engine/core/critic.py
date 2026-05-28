from __future__ import annotations

import re
from typing import Protocol

from engine.config.settings import Settings
from engine.models import (
    CriticResult,
    CriticScores,
    DraftAnswer,
    RetrievedItem,
    compute_overall_score,
)


class BaseCritic(Protocol):
    """Structural protocol that all critic implementations must satisfy.

    The engine depends only on this interface, making critics fully swappable.
    """

    def evaluate(
        self,
        query: str,
        *,
        draft: DraftAnswer,
        contexts: list[RetrievedItem],
    ) -> CriticResult:
        raise NotImplementedError


def _tokenize(text: str) -> set[str]:
    """Lower-case alpha-numeric token set. Ignores stop words by length (≥ 2 chars)."""
    return {t for t in re.findall(r"[a-zA-Z0-9]{2,}", text.lower())}


class SimpleCritic:
    """Heuristic critic that scores groundedness/completeness/relevance.

    Uses token overlap and citation substring matching. Operates entirely
    locally with zero latency. Swap for GeminiCritic when semantic accuracy
    is required.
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
        # How much of the query vocabulary appears in the answer.
        if not query_tokens:
            relevance = 0.0
        else:
            relevance = len(query_tokens & answer_tokens) / len(query_tokens)

        # ── Completeness ───────────────────────────────────────────────────
        # Query-token coverage + length heuristic (≥ 60 chars = "substantial").
        length_bonus = 1.0 if len(draft.text.strip()) >= 60 else 0.5
        completeness = min(1.0, relevance * 0.7 + 0.3 * length_bonus)

        # ── Groundedness ───────────────────────────────────────────────────
        # FIX: three distinct states instead of binary:
        #   • No citations at all   → 0.5  (neutral — can't verify, not penalised)
        #   • Citations present but all fail validation → 0.0  (hallucination signal)
        #   • Some citations pass   → ratio of valid citations
        retrieved_ids = {c.chunk_id for c in contexts}
        if not draft.citations:
            groundedness = 0.5  # neutral: no citations to validate
        else:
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

        # ── Overall score (shared utility — single source of truth) ────────
        overall = compute_overall_score(
            groundedness=groundedness,
            relevance=relevance,
            completeness=completeness,
            w_groundedness=self._settings.critic_weight_groundedness,
            w_relevance=self._settings.critic_weight_relevance,
            w_completeness=self._settings.critic_weight_completeness,
        )

        # ── Feedback assembly ───────────────────────────────────────────────
        missing_terms: list[str] = []
        if query_tokens:
            missing_terms = sorted(list(query_tokens - answer_tokens))[:8]

        feedback_parts: list[str] = []
        if not contexts:
            feedback_parts.append("No context was retrieved.")
        if groundedness < self._settings.min_groundedness:
            feedback_parts.append(
                "Low groundedness: add explicit citations or remove unsupported claims."
            )
        if relevance < self._settings.min_relevance:
            feedback_parts.append("Low relevance: answer does not align with the question.")
        if completeness < self._settings.min_completeness:
            feedback_parts.append("Low completeness: the answer is missing requested details.")
        if missing_terms:
            feedback_parts.append(f"Missing terms: {', '.join(missing_terms)}")

        feedback = " ".join(feedback_parts).strip() or "Looks good."

        should_retry = (
            overall < self._settings.accept_overall_threshold
            or groundedness < self._settings.min_groundedness
            or relevance < self._settings.min_relevance
            or completeness < self._settings.min_completeness
            or not contexts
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


class AlwaysApproveCritic:
    """Critic stub that always approves — used during development/debug phases.

    Requires no settings. If you find yourself using this in production,
    that is a bug — switch to SimpleCritic or GeminiCritic.
    """

    def __init__(self) -> None:
        pass

    def evaluate(
        self,
        query: str,
        *,
        draft: DraftAnswer,
        contexts: list[RetrievedItem],
    ) -> CriticResult:
        del query, draft, contexts  # intentionally unused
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

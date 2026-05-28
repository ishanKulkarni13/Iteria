"""critic.py — Backward-compatible re-export facade.

All concrete implementations have been split into focused modules:

    engine.core.critic_base   → BaseCritic  (structural protocol)
    engine.core.critic_simple → SimpleCritic (heuristic evaluator)
    engine.core.critic_stub   → AlwaysApproveCritic (dev/debug bypass)

This file re-exports all three so that existing imports such as:

    from engine.core.critic import SimpleCritic, AlwaysApproveCritic, BaseCritic

continue to work without any changes to call sites.
"""
from __future__ import annotations

from engine.core.critic_base import BaseCritic
from engine.core.critic_simple import SimpleCritic
from engine.core.critic_stub import AlwaysApproveCritic

__all__ = [
	"BaseCritic",
	"SimpleCritic",
	"AlwaysApproveCritic",
]

"""Core agentic loop components for Iteria.

Exports the critic protocol and all built-in critic implementations.
Concrete modules:
    critic_base   → BaseCritic protocol
    critic_simple → SimpleCritic (heuristic)
    critic_stub   → AlwaysApproveCritic (dev/debug bypass)
    critic        → backward-compat re-export facade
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

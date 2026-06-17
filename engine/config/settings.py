from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

GLOBAL_ENV_PATH = Path.home() / ".iteria" / ".env"


class Settings(BaseSettings):
	model_config = SettingsConfigDict(
		env_prefix="ITERIA_",
		env_file=(str(GLOBAL_ENV_PATH), ".env"),
		extra="ignore",
	)

	# Iteration controller
	max_iterations: int = Field(default=3, ge=1, le=10)
	top_k: int = Field(default=4, ge=1, le=50)

	# Critic thresholds
	accept_overall_threshold: float = Field(default=0.35, ge=0, le=1)
	min_groundedness: float = Field(default=0.30, ge=0, le=1)
	min_relevance: float = Field(default=0.20, ge=0, le=1)
	min_completeness: float = Field(default=0.20, ge=0, le=1)

	# Fallback local-docs chunking (used only until vector DB integration is ready)
	chunk_size: int = Field(default=800, ge=100, le=5000)
	chunk_overlap: int = Field(default=120, ge=0, le=1000)

	# RAG / Chroma retriever (query-time)
	use_chroma_retriever: bool = False
	chroma_persist_dir: str = "data/vector_db"
	chroma_collection_name: str = "iteria"
	
	embedding_provider: Literal["local", "gemini"] = "gemini"
	embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
	gemini_embedding_model: str = "gemini-embedding-2"

	# Ranker configuration
	use_ranker: bool = False
	ranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
	ranker_top_k: int = Field(default=3, ge=1, le=50)
	retriever_broad_top_k: int = Field(default=15, ge=1, le=100)


	# LLM generator (Gemini) and short-term memory
	use_llm_generator: bool = False
	llm_provider: str = "gemini"
	llm_model: str = "gemini-2.5-flash"
	llm_temperature: float | None = Field(default=None, ge=0)
	llm_use_memory: bool = True
	memory_max_turns: int = Field(default=6, ge=0, le=50)

	# Critic configuration
	# critic_type is strictly validated — typos raise a startup error
	critic_type: Literal["heuristic", "gemini"] = "heuristic"
	critic_llm_provider: str = "gemini"
	critic_llm_model: str = "gemini-2.5-flash"
	critic_llm_temperature: float | None = Field(default=None, ge=0)

	# Scoring weights (must sum to 1.0 — validated by the shared utility)
	critic_weight_groundedness: float = Field(default=0.45, ge=0, le=1)
	critic_weight_relevance: float = Field(default=0.30, ge=0, le=1)
	critic_weight_completeness: float = Field(default=0.25, ge=0, le=1)

	# Temporary phase toggle: critic always approves
	critic_always_approve: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
	return Settings()


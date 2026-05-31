from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from engine.config.settings import Settings


@dataclass(frozen=True)
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize: bool = True


class BaseEmbedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


class SentenceTransformerEmbedder:
    def __init__(self, *, config: EmbeddingConfig | None = None) -> None:
        self.config = config or EmbeddingConfig()

        # Lazy import so the rest of the project can run without the extra.
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(self.config.model_name)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )
        return [e.tolist() for e in embeddings]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class GeminiEmbedder:
    def __init__(self, *, model_name: str = "gemini-embedding-2") -> None:
        self.model_name = model_name
        from google import genai
        
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set.")
            
        self._client = genai.Client(api_key=api_key)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        
        from google.genai import types
        
        all_embeddings = []
        for text in texts:
            response = self._client.models.embed_content(
                model=self.model_name,
                contents=text,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                )
            )
            # The response object has an 'embeddings' property containing the result
            all_embeddings.append(response.embeddings[0].values)
                
        return all_embeddings

    def embed_query(self, query: str) -> list[float]:
        from google.genai import types
        response = self._client.models.embed_content(
            model=self.model_name,
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY"
            )
        )
        return response.embeddings[0].values


def get_embedder(settings: Settings) -> BaseEmbedder:
    if settings.embedding_provider.lower() == "gemini":
        return GeminiEmbedder(model_name=settings.gemini_embedding_model)
    else:
        return SentenceTransformerEmbedder(
            config=EmbeddingConfig(model_name=settings.embedding_model_name)
        )

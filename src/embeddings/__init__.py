"""Embedding modules for document vectorization."""
from .gemini import GeminiEmbeddings
from .base import EmbeddingProvider

__all__ = ["GeminiEmbeddings", "EmbeddingProvider"]

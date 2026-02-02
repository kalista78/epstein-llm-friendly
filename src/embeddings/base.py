"""Base embedding provider interface."""
from abc import ABC, abstractmethod
from typing import List, Optional
from dataclasses import dataclass


@dataclass
class EmbeddingResult:
    """Result from embedding operation."""
    text: str
    embedding: List[float]
    token_count: int
    model: str


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    async def embed_text(self, text: str) -> EmbeddingResult:
        """Embed a single text string."""
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        """Embed multiple texts in batch."""
        pass

    @abstractmethod
    def get_dimensions(self) -> int:
        """Return the embedding dimensions."""
        pass

    @abstractmethod
    def get_max_tokens(self) -> int:
        """Return maximum input tokens."""
        pass

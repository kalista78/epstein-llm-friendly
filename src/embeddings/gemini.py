"""
Embedding Integration for Epstein Dataset RAG System.

Supports:
- Google Gemini API (gemini-embedding-001)
- OpenRouter API (access to various embedding models)

Just update your .env file with the appropriate API key:
- GEMINI_API_KEY for direct Gemini access
- OPENROUTER_API_KEY for OpenRouter access

Gemini Pricing: $0.15 per 1M tokens (standard), $0.075 per 1M (batch)
Max tokens: 2,048 per request
Dimensions: 768 (default), 128-3072 (configurable)
"""

import os
import asyncio
from typing import List, Optional
from dataclasses import dataclass, field
import logging
from enum import Enum

import httpx

from .base import EmbeddingProvider, EmbeddingResult

logger = logging.getLogger(__name__)


class EmbeddingBackend(Enum):
    """Supported embedding backends."""
    GEMINI = "gemini"
    OPENROUTER = "openrouter"


@dataclass
class EmbeddingConfig:
    """Configuration for embeddings - auto-detects backend from env."""
    # Auto-detected from environment
    backend: Optional[EmbeddingBackend] = None

    # Model settings
    model: str = ""  # Will be set based on backend
    dimensions: int = 768

    # Gemini-specific
    gemini_api_key: Optional[str] = None
    gemini_model: str = "models/gemini-embedding-001"
    task_type: str = "RETRIEVAL_DOCUMENT"

    # OpenRouter-specific
    openrouter_api_key: Optional[str] = None
    openrouter_model: str = "google/gemini-embedding-001"  # or other models
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Common settings
    batch_size: int = 100
    max_retries: int = 3
    retry_delay: float = 1.0

    def __post_init__(self):
        """Auto-detect backend from environment variables."""
        # Check environment for API keys
        self.gemini_api_key = self.gemini_api_key or os.getenv("GEMINI_API_KEY")
        self.openrouter_api_key = self.openrouter_api_key or os.getenv("OPENROUTER_API_KEY")

        # Auto-select backend if not specified
        if self.backend is None:
            if self.gemini_api_key:
                self.backend = EmbeddingBackend.GEMINI
                self.model = self.gemini_model
                logger.info("Using Gemini API for embeddings")
            elif self.openrouter_api_key:
                self.backend = EmbeddingBackend.OPENROUTER
                self.model = self.openrouter_model
                logger.info("Using OpenRouter API for embeddings")
            else:
                raise ValueError(
                    "No API key found. Set either GEMINI_API_KEY or OPENROUTER_API_KEY in your .env file."
                )


class GeminiEmbeddings(EmbeddingProvider):
    """
    Multi-backend embedding provider supporting Gemini and OpenRouter.

    Usage:
        # Auto-detects backend from environment
        embeddings = GeminiEmbeddings()
        result = await embeddings.embed_text("Some document text")

        # Or explicitly configure
        config = EmbeddingConfig(backend=EmbeddingBackend.OPENROUTER)
        embeddings = GeminiEmbeddings(config)
    """

    MAX_TOKENS = 2048

    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        self._client = None

        logger.info(
            f"Initialized embeddings: backend={self.config.backend.value}, "
            f"model={self.config.model}, dimensions={self.config.dimensions}"
        )

    def get_dimensions(self) -> int:
        return self.config.dimensions

    def get_max_tokens(self) -> int:
        return self.MAX_TOKENS

    async def embed_text(self, text: str) -> EmbeddingResult:
        """Embed a single text string using configured backend."""
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")

        # Truncate if needed
        max_chars = self.MAX_TOKENS * 4
        if len(text) > max_chars:
            logger.warning(f"Text truncated from {len(text)} to {max_chars} chars")
            text = text[:max_chars]

        if self.config.backend == EmbeddingBackend.GEMINI:
            return await self._embed_gemini(text)
        else:
            return await self._embed_openrouter(text)

    async def _embed_gemini(self, text: str) -> EmbeddingResult:
        """Embed using Google Gemini API directly."""
        import google.generativeai as genai

        genai.configure(api_key=self.config.gemini_api_key)

        for attempt in range(self.config.max_retries):
            try:
                result = await asyncio.to_thread(
                    genai.embed_content,
                    model=self.config.gemini_model,
                    content=text,
                    task_type=self.config.task_type,
                    output_dimensionality=self.config.dimensions
                )

                return EmbeddingResult(
                    text=text,
                    embedding=result["embedding"],
                    token_count=len(text) // 4,
                    model=self.config.gemini_model
                )

            except Exception as e:
                logger.warning(f"Gemini embed attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))
                else:
                    raise

    async def _embed_openrouter(self, text: str) -> EmbeddingResult:
        """Embed using OpenRouter API."""
        url = f"{self.config.openrouter_base_url}/embeddings"

        headers = {
            "Authorization": f"Bearer {self.config.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/epstein-dataset",
            "X-Title": "Epstein Dataset RAG"
        }

        payload = {
            "model": self.config.openrouter_model,
            "input": text,
        }

        # Add dimensions if supported
        if self.config.dimensions:
            payload["dimensions"] = self.config.dimensions

        for attempt in range(self.config.max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=30.0
                    )
                    response.raise_for_status()
                    data = response.json()

                    embedding = data["data"][0]["embedding"]
                    usage = data.get("usage", {})

                    return EmbeddingResult(
                        text=text,
                        embedding=embedding,
                        token_count=usage.get("total_tokens", len(text) // 4),
                        model=self.config.openrouter_model
                    )

            except Exception as e:
                logger.warning(f"OpenRouter embed attempt {attempt + 1} failed: {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))
                else:
                    raise

    async def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        """Embed multiple texts in batch."""
        if not texts:
            return []

        results = []

        for i in range(0, len(texts), self.config.batch_size):
            batch = texts[i:i + self.config.batch_size]
            logger.info(f"Processing batch {i // self.config.batch_size + 1}, size={len(batch)}")

            tasks = [self.embed_text(text) for text in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for j, result in enumerate(batch_results):
                if isinstance(result, Exception):
                    logger.error(f"Failed to embed text at index {i + j}: {result}")
                    results.append(EmbeddingResult(
                        text=batch[j],
                        embedding=[0.0] * self.config.dimensions,
                        token_count=0,
                        model=self.config.model
                    ))
                else:
                    results.append(result)

        return results

    async def embed_for_query(self, query: str) -> EmbeddingResult:
        """Embed a search query (optimized for retrieval)."""
        original_task = self.config.task_type
        self.config.task_type = "RETRIEVAL_QUERY"

        try:
            return await self.embed_text(query)
        finally:
            self.config.task_type = original_task


class CostEstimator:
    """Utility to estimate embedding costs."""

    # Gemini pricing
    GEMINI_PRICE_PER_MILLION = 0.15
    GEMINI_BATCH_PRICE_PER_MILLION = 0.075

    # OpenRouter pricing varies by model
    OPENROUTER_PRICES = {
        "google/gemini-embedding-001": 0.15,
        "openai/text-embedding-3-small": 0.02,
        "openai/text-embedding-3-large": 0.13,
    }

    @staticmethod
    def estimate_tokens(text: str) -> int:
        """Rough token estimate."""
        return len(text) // 4

    @classmethod
    def estimate_cost(
        cls,
        texts: List[str],
        backend: EmbeddingBackend = EmbeddingBackend.GEMINI,
        model: str = "google/gemini-embedding-001",
        use_batch: bool = True
    ) -> dict:
        """Estimate embedding cost."""
        total_tokens = sum(cls.estimate_tokens(t) for t in texts)

        if backend == EmbeddingBackend.GEMINI:
            price = cls.GEMINI_BATCH_PRICE_PER_MILLION if use_batch else cls.GEMINI_PRICE_PER_MILLION
        else:
            price = cls.OPENROUTER_PRICES.get(model, 0.15)

        cost = (total_tokens / 1_000_000) * price

        return {
            "total_tokens": total_tokens,
            "total_texts": len(texts),
            "price_per_million": price,
            "estimated_cost": cost,
            "backend": backend.value,
            "model": model
        }

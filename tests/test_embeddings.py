"""Tests for embedding providers."""
import pytest
from unittest.mock import patch, MagicMock

from src.embeddings.base import EmbeddingResult
from src.embeddings.gemini import (
    GeminiEmbeddings,
    EmbeddingConfig,
    EmbeddingBackend,
    CostEstimator
)


class TestCostEstimator:
    """Tests for cost estimation."""

    def test_estimate_tokens(self):
        """Test token estimation."""
        text = "Hello world this is a test"
        tokens = CostEstimator.estimate_tokens(text)
        assert tokens == len(text) // 4

    def test_estimate_cost_gemini(self):
        """Test cost estimation for Gemini."""
        texts = ["Hello world"] * 1000
        result = CostEstimator.estimate_cost(
            texts,
            backend=EmbeddingBackend.GEMINI,
            use_batch=True
        )

        assert "total_tokens" in result
        assert "estimated_cost" in result
        assert result["backend"] == "gemini"

    def test_estimate_cost_openrouter(self):
        """Test cost estimation for OpenRouter."""
        texts = ["Hello world"] * 1000
        result = CostEstimator.estimate_cost(
            texts,
            backend=EmbeddingBackend.OPENROUTER,
            model="openai/text-embedding-3-small"
        )

        assert result["backend"] == "openrouter"


class TestEmbeddingConfig:
    """Tests for embedding configuration."""

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"})
    def test_auto_detect_gemini(self):
        """Test auto-detection of Gemini backend."""
        config = EmbeddingConfig()
        assert config.backend == EmbeddingBackend.GEMINI
        assert config.gemini_api_key == "test-key"

    @patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}, clear=True)
    def test_auto_detect_openrouter(self):
        """Test auto-detection of OpenRouter backend."""
        config = EmbeddingConfig()
        assert config.backend == EmbeddingBackend.OPENROUTER

    @patch.dict("os.environ", {}, clear=True)
    def test_no_api_key_raises(self):
        """Test that missing API key raises error."""
        with pytest.raises(ValueError, match="No API key found"):
            EmbeddingConfig()


class TestGeminiEmbeddings:
    """Tests for Gemini embeddings provider."""

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"})
    def test_initialization(self):
        """Test provider initialization."""
        embeddings = GeminiEmbeddings()
        assert embeddings.get_dimensions() == 768
        assert embeddings.get_max_tokens() == 2048

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"})
    @pytest.mark.asyncio
    async def test_embed_empty_text_raises(self):
        """Test that empty text raises error."""
        embeddings = GeminiEmbeddings()
        with pytest.raises(ValueError, match="Text cannot be empty"):
            await embeddings.embed_text("")

    @patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"})
    @pytest.mark.asyncio
    async def test_embed_batch_empty(self):
        """Test that empty batch returns empty list."""
        embeddings = GeminiEmbeddings()
        results = await embeddings.embed_batch([])
        assert results == []

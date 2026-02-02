"""
Hybrid Search Module.

Combines:
- BM25 keyword search (Meilisearch)
- Vector similarity search
- Reciprocal Rank Fusion (RRF) for merging

This approach handles:
- Exact name matches
- Case/Bates numbers
- OCR noise
- Semantic queries
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

from .vector_store import VectorStore, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class HybridResult:
    """Combined search result."""
    chunk_id: int
    page_id: int
    document_id: int
    text: str

    # Scores
    keyword_score: float
    vector_score: float
    combined_score: float
    keyword_rank: Optional[int]
    vector_rank: Optional[int]

    # Metadata
    source: str
    page_number: int
    bates_number: Optional[str]
    doc_type: str
    metadata: Dict[str, Any]


class HybridSearch:
    """
    Hybrid search combining keyword and vector retrieval.

    Usage:
        search = HybridSearch(vector_store, meilisearch_client)
        results = await search.search(
            query="Who visited Little Saint James in 2005?",
            top_k=20
        )
    """

    # RRF constant (standard value)
    RRF_K = 60

    def __init__(
        self,
        vector_store: VectorStore,
        meilisearch_url: str = "http://localhost:7700",
        meilisearch_key: Optional[str] = None,
        index_name: str = "pages"
    ):
        self.vector_store = vector_store
        self.meilisearch_url = meilisearch_url
        self.meilisearch_key = meilisearch_key
        self.index_name = index_name
        self._meili_client = None

    async def _get_meili_client(self):
        """Get Meilisearch client."""
        if self._meili_client is None:
            import meilisearch
            self._meili_client = meilisearch.Client(
                self.meilisearch_url,
                self.meilisearch_key
            )
        return self._meili_client

    async def search(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
        top_k: int = 20,
        keyword_weight: float = 0.5,
        filters: Optional[Dict[str, Any]] = None,
        keyword_only: bool = False,
        vector_only: bool = False
    ) -> List[HybridResult]:
        """
        Perform hybrid search.

        Args:
            query: Search query text
            query_embedding: Pre-computed query embedding (optional)
            top_k: Number of results to return
            keyword_weight: Weight for keyword vs vector (0-1)
            filters: Metadata filters
            keyword_only: Only use keyword search
            vector_only: Only use vector search

        Returns:
            List of HybridResult sorted by combined score
        """
        # Fetch more results than needed for better fusion
        fetch_k = top_k * 5

        keyword_results = []
        vector_results = []

        # Keyword search
        if not vector_only:
            keyword_results = await self._keyword_search(query, fetch_k, filters)
            logger.info(f"Keyword search returned {len(keyword_results)} results")

        # Vector search
        if not keyword_only and query_embedding:
            vector_results = await self._vector_search(
                query_embedding, fetch_k, filters
            )
            logger.info(f"Vector search returned {len(vector_results)} results")

        # Merge results using RRF
        if keyword_only:
            merged = self._convert_keyword_results(keyword_results)
        elif vector_only:
            merged = self._convert_vector_results(vector_results)
        else:
            merged = self._rrf_fusion(
                keyword_results,
                vector_results,
                keyword_weight
            )

        return merged[:top_k]

    async def _keyword_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Perform keyword search via Meilisearch."""
        try:
            client = await self._get_meili_client()
            index = client.index(self.index_name)

            # Build filter string
            filter_str = None
            if filters:
                conditions = []
                for key, value in filters.items():
                    if isinstance(value, list):
                        conditions.append(f"{key} IN {value}")
                    else:
                        conditions.append(f'{key} = "{value}"')
                filter_str = " AND ".join(conditions)

            results = index.search(
                query,
                {
                    "limit": top_k,
                    "filter": filter_str,
                    "attributesToRetrieve": [
                        "id", "page_id", "document_id", "text",
                        "source", "page_number", "bates_number", "doc_type"
                    ]
                }
            )

            return results.get("hits", [])

        except Exception as e:
            logger.warning(f"Meilisearch search failed: {e}")
            return []

    async def _vector_search(
        self,
        query_embedding: List[float],
        top_k: int,
        filters: Optional[Dict[str, Any]]
    ) -> List[SearchResult]:
        """Perform vector similarity search."""
        return await self.vector_store.search(
            query_vector=query_embedding,
            top_k=top_k,
            filters=filters
        )

    def _rrf_fusion(
        self,
        keyword_results: List[Dict[str, Any]],
        vector_results: List[SearchResult],
        keyword_weight: float
    ) -> List[HybridResult]:
        """
        Merge results using Reciprocal Rank Fusion.

        RRF score = sum(1 / (k + rank)) for each ranking list
        """
        vector_weight = 1 - keyword_weight

        # Build score maps
        scores = {}  # chunk_id -> {keyword_rank, vector_rank, scores, data}

        # Process keyword results
        for rank, hit in enumerate(keyword_results, 1):
            chunk_id = hit.get("id")
            if chunk_id not in scores:
                scores[chunk_id] = {
                    "data": hit,
                    "keyword_rank": rank,
                    "vector_rank": None,
                    "keyword_score": keyword_weight / (self.RRF_K + rank),
                    "vector_score": 0.0
                }
            else:
                scores[chunk_id]["keyword_rank"] = rank
                scores[chunk_id]["keyword_score"] = keyword_weight / (self.RRF_K + rank)

        # Process vector results
        for rank, result in enumerate(vector_results, 1):
            chunk_id = result.chunk_id
            if chunk_id not in scores:
                scores[chunk_id] = {
                    "data": {
                        "id": chunk_id,
                        "page_id": result.page_id,
                        "document_id": result.document_id,
                        "text": result.text,
                        **result.metadata
                    },
                    "keyword_rank": None,
                    "vector_rank": rank,
                    "keyword_score": 0.0,
                    "vector_score": vector_weight / (self.RRF_K + rank)
                }
            else:
                scores[chunk_id]["vector_rank"] = rank
                scores[chunk_id]["vector_score"] = vector_weight / (self.RRF_K + rank)

        # Convert to HybridResult and sort
        results = []
        for chunk_id, info in scores.items():
            combined = info["keyword_score"] + info["vector_score"]
            data = info["data"]

            results.append(HybridResult(
                chunk_id=chunk_id,
                page_id=data.get("page_id", 0),
                document_id=data.get("document_id", 0),
                text=data.get("text", ""),
                keyword_score=info["keyword_score"],
                vector_score=info["vector_score"],
                combined_score=combined,
                keyword_rank=info["keyword_rank"],
                vector_rank=info["vector_rank"],
                source=data.get("source", ""),
                page_number=data.get("page_number", 0),
                bates_number=data.get("bates_number"),
                doc_type=data.get("doc_type", ""),
                metadata={k: v for k, v in data.items()
                         if k not in ["id", "page_id", "document_id", "text"]}
            ))

        results.sort(key=lambda x: x.combined_score, reverse=True)
        return results

    def _convert_keyword_results(
        self,
        results: List[Dict[str, Any]]
    ) -> List[HybridResult]:
        """Convert keyword-only results to HybridResult."""
        return [
            HybridResult(
                chunk_id=r.get("id", 0),
                page_id=r.get("page_id", 0),
                document_id=r.get("document_id", 0),
                text=r.get("text", ""),
                keyword_score=1.0 / (self.RRF_K + i + 1),
                vector_score=0.0,
                combined_score=1.0 / (self.RRF_K + i + 1),
                keyword_rank=i + 1,
                vector_rank=None,
                source=r.get("source", ""),
                page_number=r.get("page_number", 0),
                bates_number=r.get("bates_number"),
                doc_type=r.get("doc_type", ""),
                metadata=r
            )
            for i, r in enumerate(results)
        ]

    def _convert_vector_results(
        self,
        results: List[SearchResult]
    ) -> List[HybridResult]:
        """Convert vector-only results to HybridResult."""
        return [
            HybridResult(
                chunk_id=r.chunk_id,
                page_id=r.page_id,
                document_id=r.document_id,
                text=r.text,
                keyword_score=0.0,
                vector_score=r.score,
                combined_score=r.score,
                keyword_rank=None,
                vector_rank=i + 1,
                source=r.metadata.get("source", ""),
                page_number=r.metadata.get("page_number", 0),
                bates_number=r.metadata.get("bates_number"),
                doc_type=r.metadata.get("doc_type", ""),
                metadata=r.metadata
            )
            for i, r in enumerate(results)
        ]

"""
Vector Store Module.

Supports LanceDB (MVP) and Qdrant (production).
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Vector search result."""
    chunk_id: int
    page_id: int
    document_id: int
    text: str
    score: float
    metadata: Dict[str, Any]


class VectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    async def add_vectors(
        self,
        ids: List[int],
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """Add vectors to the store."""
        pass

    @abstractmethod
    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search for similar vectors."""
        pass

    @abstractmethod
    async def delete(self, ids: List[int]) -> None:
        """Delete vectors by ID."""
        pass


class LanceDBStore(VectorStore):
    """
    LanceDB vector store implementation.

    Recommended for MVP: simple, local-first, good performance.
    """

    def __init__(
        self,
        db_path: str = "./data/vectors",
        table_name: str = "chunks"
    ):
        self.db_path = db_path
        self.table_name = table_name
        self._db = None
        self._table = None

    async def _ensure_connection(self):
        """Ensure database connection."""
        if self._db is None:
            import lancedb
            self._db = lancedb.connect(self.db_path)

            # Create table if not exists
            if self.table_name not in self._db.table_names():
                # Will be created on first insert
                self._table = None
            else:
                self._table = self._db.open_table(self.table_name)

    async def add_vectors(
        self,
        ids: List[int],
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """Add vectors to LanceDB."""
        await self._ensure_connection()

        # Prepare data
        data = []
        for i, (id_, vec, meta) in enumerate(zip(ids, vectors, metadata)):
            record = {
                "id": id_,
                "vector": vec,
                **meta
            }
            data.append(record)

        if self._table is None:
            # Create table with first batch
            self._table = self._db.create_table(self.table_name, data)
        else:
            # Add to existing table
            self._table.add(data)

        logger.info(f"Added {len(data)} vectors to LanceDB")

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search LanceDB for similar vectors."""
        await self._ensure_connection()

        if self._table is None:
            return []

        # Build query
        query = self._table.search(query_vector).limit(top_k)

        # Apply filters
        if filters:
            filter_str = " AND ".join(
                f"{k} = '{v}'" if isinstance(v, str) else f"{k} = {v}"
                for k, v in filters.items()
            )
            query = query.where(filter_str)

        results = query.to_list()

        return [
            SearchResult(
                chunk_id=r.get("id", 0),
                page_id=r.get("page_id", 0),
                document_id=r.get("document_id", 0),
                text=r.get("text", ""),
                score=r.get("_distance", 0.0),
                metadata={k: v for k, v in r.items()
                          if k not in ["id", "vector", "_distance"]}
            )
            for r in results
        ]

    async def delete(self, ids: List[int]) -> None:
        """Delete vectors by ID."""
        await self._ensure_connection()

        if self._table is not None:
            filter_str = f"id IN ({','.join(map(str, ids))})"
            self._table.delete(filter_str)


class QdrantStore(VectorStore):
    """
    Qdrant vector store implementation.

    Recommended for production: battle-tested, good filtering, scalable.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "epstein_chunks",
        vector_size: int = 768
    ):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._client = None

    async def _ensure_connection(self):
        """Ensure Qdrant client connection."""
        if self._client is None:
            from qdrant_client import QdrantClient
            from qdrant_client.http import models

            self._client = QdrantClient(host=self.host, port=self.port)

            # Create collection if not exists
            collections = self._client.get_collections().collections
            if self.collection_name not in [c.name for c in collections]:
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE
                    )
                )

    async def add_vectors(
        self,
        ids: List[int],
        vectors: List[List[float]],
        metadata: List[Dict[str, Any]]
    ) -> None:
        """Add vectors to Qdrant."""
        await self._ensure_connection()
        from qdrant_client.http import models

        points = [
            models.PointStruct(
                id=id_,
                vector=vec,
                payload=meta
            )
            for id_, vec, meta in zip(ids, vectors, metadata)
        ]

        self._client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        logger.info(f"Added {len(points)} vectors to Qdrant")

    async def search(
        self,
        query_vector: List[float],
        top_k: int = 10,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Search Qdrant for similar vectors."""
        await self._ensure_connection()
        from qdrant_client.http import models

        # Build filter
        qdrant_filter = None
        if filters:
            conditions = []
            for key, value in filters.items():
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value)
                    )
                )
            qdrant_filter = models.Filter(must=conditions)

        results = self._client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True
        )

        return [
            SearchResult(
                chunk_id=r.id,
                page_id=r.payload.get("page_id", 0),
                document_id=r.payload.get("document_id", 0),
                text=r.payload.get("text", ""),
                score=r.score,
                metadata=r.payload
            )
            for r in results
        ]

    async def delete(self, ids: List[int]) -> None:
        """Delete vectors by ID."""
        await self._ensure_connection()
        from qdrant_client.http import models

        self._client.delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=ids)
        )

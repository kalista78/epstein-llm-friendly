"""
MCP Server for Epstein Dataset RAG System.

Exposes tools for LLM agents to:
- Search documents (hybrid keyword + vector)
- Fetch page content
- Look up entities and relationships
- Build evidence packs with citations

Usage:
    python -m src.mcp_server.server
"""

import os
import json
import logging
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """A citation for evidence."""
    source: str
    document_id: int
    page_number: int
    bates_number: Optional[str]
    file_sha256: str
    snippet: str


@dataclass
class SearchHit:
    """A search result with full citation."""
    text: str
    score: float
    citation: Citation
    doc_type: str
    retrieval_mode: str  # keyword, vector, hybrid


class EpsteinMCPServer:
    """
    MCP Server exposing Epstein dataset tools for LLM agents.

    Tools:
    - search: Hybrid search across documents
    - fetch_page: Get full page content
    - entity_lookup: Find entity by name
    - entity_neighbors: Get entity connections
    - timeline: Get events for entity in date range
    - evidence_pack: Build curated evidence with citations
    """

    def __init__(self):
        self.server = Server("epstein-dataset")
        self._setup_tools()

        # These will be initialized on startup
        self.search_engine = None
        self.embeddings = None
        self.db = None

    def _setup_tools(self):
        """Register all MCP tools."""

        @self.server.list_tools()
        async def list_tools() -> List[Tool]:
            return [
                Tool(
                    name="search",
                    description=(
                        "Search the Epstein document corpus using hybrid keyword + semantic search. "
                        "Returns documents with full citations (source, page, Bates number). "
                        "Use for finding evidence about people, events, dates, or topics."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Search query - can be a question or keywords"
                            },
                            "top_k": {
                                "type": "integer",
                                "description": "Number of results (default: 10, max: 50)",
                                "default": 10
                            },
                            "filters": {
                                "type": "object",
                                "description": "Optional filters: doc_type, source, date_range",
                                "properties": {
                                    "doc_type": {"type": "string"},
                                    "source": {"type": "string"},
                                    "date_start": {"type": "string"},
                                    "date_end": {"type": "string"}
                                }
                            },
                            "mode": {
                                "type": "string",
                                "enum": ["hybrid", "keyword", "vector"],
                                "description": "Search mode (default: hybrid)",
                                "default": "hybrid"
                            }
                        },
                        "required": ["query"]
                    }
                ),
                Tool(
                    name="fetch_page",
                    description=(
                        "Fetch the full text content of a specific page. "
                        "Use after search to get complete context around a snippet."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "document_id": {
                                "type": "integer",
                                "description": "Document ID from search results"
                            },
                            "page_number": {
                                "type": "integer",
                                "description": "Page number to fetch"
                            }
                        },
                        "required": ["document_id", "page_number"]
                    }
                ),
                Tool(
                    name="entity_lookup",
                    description=(
                        "Look up an entity (person, organization, location) by name. "
                        "Returns canonical name, aliases, mention count, and document count."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Entity name to look up"
                            }
                        },
                        "required": ["name"]
                    }
                ),
                Tool(
                    name="entity_neighbors",
                    description=(
                        "Find entities connected to a given entity through document co-occurrence. "
                        "Use for investigating relationships and connections."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "entity_id": {
                                "type": "integer",
                                "description": "Entity ID from entity_lookup"
                            },
                            "depth": {
                                "type": "integer",
                                "description": "Connection depth (1-3, default: 1)",
                                "default": 1
                            },
                            "min_co_occurrences": {
                                "type": "integer",
                                "description": "Minimum co-occurrence count (default: 2)",
                                "default": 2
                            }
                        },
                        "required": ["entity_id"]
                    }
                ),
                Tool(
                    name="timeline",
                    description=(
                        "Get a chronological timeline of mentions for an entity within a date range. "
                        "Each event includes date, context snippet, and citation."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "entity_id": {
                                "type": "integer",
                                "description": "Entity ID from entity_lookup"
                            },
                            "date_start": {
                                "type": "string",
                                "description": "Start date (YYYY-MM-DD)"
                            },
                            "date_end": {
                                "type": "string",
                                "description": "End date (YYYY-MM-DD)"
                            }
                        },
                        "required": ["entity_id"]
                    }
                ),
                Tool(
                    name="evidence_pack",
                    description=(
                        "Build a curated evidence pack for a query. "
                        "Returns deduplicated, high-quality excerpts with strict citations. "
                        "Use for summarization tasks requiring evidence."
                    ),
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Query describing what evidence to gather"
                            },
                            "max_items": {
                                "type": "integer",
                                "description": "Maximum evidence items (default: 10, max: 25)",
                                "default": 10
                            }
                        },
                        "required": ["query"]
                    }
                )
            ]

        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
            """Route tool calls to implementations."""
            try:
                if name == "search":
                    result = await self._search(
                        query=arguments["query"],
                        top_k=arguments.get("top_k", 10),
                        filters=arguments.get("filters"),
                        mode=arguments.get("mode", "hybrid")
                    )
                elif name == "fetch_page":
                    result = await self._fetch_page(
                        document_id=arguments["document_id"],
                        page_number=arguments["page_number"]
                    )
                elif name == "entity_lookup":
                    result = await self._entity_lookup(
                        name=arguments["name"]
                    )
                elif name == "entity_neighbors":
                    result = await self._entity_neighbors(
                        entity_id=arguments["entity_id"],
                        depth=arguments.get("depth", 1),
                        min_co_occurrences=arguments.get("min_co_occurrences", 2)
                    )
                elif name == "timeline":
                    result = await self._timeline(
                        entity_id=arguments["entity_id"],
                        date_start=arguments.get("date_start"),
                        date_end=arguments.get("date_end")
                    )
                elif name == "evidence_pack":
                    result = await self._evidence_pack(
                        query=arguments["query"],
                        max_items=arguments.get("max_items", 10)
                    )
                else:
                    result = {"error": f"Unknown tool: {name}"}

                return [TextContent(
                    type="text",
                    text=json.dumps(result, indent=2, default=str)
                )]

            except Exception as e:
                logger.exception(f"Tool {name} failed")
                return [TextContent(
                    type="text",
                    text=json.dumps({"error": str(e)})
                )]

    async def _search(
        self,
        query: str,
        top_k: int = 10,
        filters: Optional[Dict] = None,
        mode: str = "hybrid"
    ) -> Dict[str, Any]:
        """Execute search and return results with citations."""
        # Cap top_k
        top_k = min(top_k, 50)

        # Get query embedding for vector search
        query_embedding = None
        if mode in ["hybrid", "vector"] and self.embeddings:
            result = await self.embeddings.embed_for_query(query)
            query_embedding = result.embedding

        # Execute search
        results = await self.search_engine.search(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k,
            filters=filters,
            keyword_only=(mode == "keyword"),
            vector_only=(mode == "vector")
        )

        # Format results with citations
        hits = []
        for r in results:
            hits.append({
                "text": r.text[:500] + "..." if len(r.text) > 500 else r.text,
                "score": round(r.combined_score, 4),
                "citation": {
                    "source": r.source,
                    "document_id": r.document_id,
                    "page_number": r.page_number,
                    "bates_number": r.bates_number
                },
                "doc_type": r.doc_type,
                "retrieval_mode": "keyword" if r.vector_rank is None else (
                    "vector" if r.keyword_rank is None else "hybrid"
                )
            })

        return {
            "query": query,
            "mode": mode,
            "total_results": len(hits),
            "hits": hits
        }

    async def _fetch_page(
        self,
        document_id: int,
        page_number: int
    ) -> Dict[str, Any]:
        """Fetch full page content."""
        # Query database for page
        # This is a placeholder - implement with actual DB query
        return {
            "document_id": document_id,
            "page_number": page_number,
            "text": "[Page content would be fetched from database]",
            "metadata": {}
        }

    async def _entity_lookup(self, name: str) -> Dict[str, Any]:
        """Look up entity by name."""
        # Placeholder - implement with actual entity search
        return {
            "query": name,
            "matches": []
        }

    async def _entity_neighbors(
        self,
        entity_id: int,
        depth: int = 1,
        min_co_occurrences: int = 2
    ) -> Dict[str, Any]:
        """Find connected entities."""
        # Placeholder
        return {
            "entity_id": entity_id,
            "depth": depth,
            "neighbors": []
        }

    async def _timeline(
        self,
        entity_id: int,
        date_start: Optional[str] = None,
        date_end: Optional[str] = None
    ) -> Dict[str, Any]:
        """Get entity timeline."""
        # Placeholder
        return {
            "entity_id": entity_id,
            "date_range": {"start": date_start, "end": date_end},
            "events": []
        }

    async def _evidence_pack(
        self,
        query: str,
        max_items: int = 10
    ) -> Dict[str, Any]:
        """Build curated evidence pack."""
        max_items = min(max_items, 25)

        # Get search results
        search_results = await self._search(query, top_k=max_items * 2)

        # Deduplicate and curate
        seen_pages = set()
        evidence = []

        for hit in search_results["hits"]:
            page_key = (hit["citation"]["document_id"], hit["citation"]["page_number"])
            if page_key in seen_pages:
                continue
            seen_pages.add(page_key)

            evidence.append({
                "excerpt": hit["text"],
                "citation": hit["citation"],
                "relevance_score": hit["score"]
            })

            if len(evidence) >= max_items:
                break

        return {
            "query": query,
            "evidence_count": len(evidence),
            "evidence": evidence,
            "note": "All excerpts are from publicly released documents. Citations include source, page, and Bates numbers where available."
        }

    async def run(self):
        """Run the MCP server."""
        async with stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options()
            )


async def main():
    """Entry point."""
    logging.basicConfig(level=logging.INFO)
    server = EpsteinMCPServer()
    await server.run()


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())

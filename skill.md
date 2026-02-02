# Epstein Dataset RAG Skill

This skill enables Claude Code to search and analyze the Epstein document corpus.

## Trigger

Use this skill when users ask about:
- Jeffrey Epstein case documents
- Flight logs, contact lists, emails from the investigation
- Connections between people in the Epstein documents
- Evidence from DOJ, House Committee, or FBI releases
- Searching the Epstein corpus

## MCP Server Configuration

Add to your Claude Code MCP settings (`~/.claude/settings.json`):

```json
{
  "mcpServers": {
    "epstein-dataset": {
      "command": "python",
      "args": ["-m", "src.mcp_server.server"],
      "cwd": "/path/to/epsteindataset",
      "env": {
        "GEMINI_API_KEY": "your-key-here"
      }
    }
  }
}
```

## Available Tools

### search
Search the document corpus with hybrid keyword + semantic search.

```
Arguments:
- query (required): Search query text
- top_k: Number of results (default: 10, max: 50)
- filters: Optional filters (doc_type, source, date_range)
- mode: "hybrid" | "keyword" | "vector" (default: "hybrid")

Example:
search(query="flight log 2005 Palm Beach", top_k=20, filters={"doc_type": "flight_log"})
```

### fetch_page
Get full page content for detailed analysis.

```
Arguments:
- document_id (required): Document ID from search results
- page_number (required): Page number to fetch

Example:
fetch_page(document_id=12345, page_number=3)
```

### entity_lookup
Find entities (people, organizations, locations) by name.

```
Arguments:
- name (required): Entity name to look up

Example:
entity_lookup(name="Little Saint James")
```

### entity_neighbors
Discover connections between entities through document co-occurrence.

```
Arguments:
- entity_id (required): Entity ID from entity_lookup
- depth: Connection depth 1-3 (default: 1)
- min_co_occurrences: Minimum co-occurrence count (default: 2)

Example:
entity_neighbors(entity_id=42, depth=2)
```

### timeline
Get chronological mentions of an entity.

```
Arguments:
- entity_id (required): Entity ID
- date_start: Start date (YYYY-MM-DD)
- date_end: End date (YYYY-MM-DD)

Example:
timeline(entity_id=42, date_start="2005-01-01", date_end="2005-12-31")
```

### evidence_pack
Build a curated evidence pack with strict citations.

```
Arguments:
- query (required): Query describing what evidence to gather
- max_items: Maximum items (default: 10, max: 25)

Example:
evidence_pack(query="travel to Caribbean islands 2004-2006", max_items=15)
```

## Response Guidelines

When responding to queries about this corpus:

1. **Always cite sources**: Include document ID, page number, and Bates number
2. **Frame as mentions**: Say "Document X mentions..." not "Person Y did..."
3. **Preserve redactions**: Never speculate about redacted content
4. **Respect privacy**: Do not identify or speculate about victims
5. **Provide context**: Offer to fetch surrounding pages for full context

## Example Interaction

```
User: Who flew on the private jet in early 2005?
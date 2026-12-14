# Use the RAG from any AI assistant (MCP)

`semantic_rag.mcp_server` exposes the document collection through the
[Model Context Protocol](https://modelcontextprotocol.io), so any MCP client can use it:
Claude Desktop, Claude Code, Cursor, VS Code (Copilot), Windsurf, and others.

## What the assistant gets

| Tool | What it does | Needs OpenRouter key |
|---|---|---|
| `ask_documents(question, domains?, use_cache?)` | Full pipeline: detects the domain and document, answers with `[S#]` citations, or returns `status: "not_found"` | yes |
| `search_documents(query, domains?, top_k?)` | Ranked passages (document, page/section, relevance) without generating an answer; the assistant writes the answer itself | **no** |
| `list_documents()` | Indexed documents by domain, plus rejected files and why | no |
| `ingest_documents(reset?)` | Index new/changed files from `DOCS_DIRS` | no |

Also exposed:
- **The `rag://documents` resource:** the document catalogue as JSON.
- **The `grounded_answer` prompt:** tells the assistant to answer only from `search_documents` results and to say "I couldn't find an answer…" otherwise.

`search_documents` is the cheapest way to use the RAG: retrieval runs locally and the assistant's own model
writes the answer. `ask_documents` gives the tested, citation-checked answer with refusal built in.

## Setup

The server reads the project's `.env` and index no matter which folder the client starts it from.
Index the documents once first (`python -m semantic_rag.ingest`).

The command for every stdio client is the console script installed in the project's virtual environment:

```
C:\Users\niruj\semantic_rag_project\.venv\Scripts\rag-mcp.exe
```

(On Linux/macOS: `<project>/.venv/bin/rag-mcp`.) The first tool call after start waits about 40 s while
the embedding and reranking models load; later calls take seconds.

### Claude Desktop
Settings → Developer → Edit Config (`%APPDATA%\Claude\claude_desktop_config.json`), then restart Claude:

```json
{
  "mcpServers": {
    "semantic-rag": {
      "command": "C:\\Users\\niruj\\semantic_rag_project\\.venv\\Scripts\\rag-mcp.exe"
    }
  }
}
```

### Claude Code

```bash
claude mcp add semantic-rag -- C:\Users\niruj\semantic_rag_project\.venv\Scripts\rag-mcp.exe
```

### Cursor
`%USERPROFILE%\.cursor\mcp.json` (all projects) or `.cursor/mcp.json` (one project): the same JSON as Claude Desktop.

### VS Code (Copilot agent mode)
`.vscode/mcp.json`:

```json
{
  "servers": {
    "semantic-rag": {
      "type": "stdio",
      "command": "C:\\Users\\niruj\\semantic_rag_project\\.venv\\Scripts\\rag-mcp.exe"
    }
  }
}
```

### Any client over HTTP
Start the server:

```bash
rag-mcp --transport streamable-http --port 8765
```

Point the client at `http://127.0.0.1:8765/mcp`. For example, in Claude Code:

```bash
claude mcp add --transport http semantic-rag http://127.0.0.1:8765/mcp
```

The HTTP server has **no authentication** and binds to `127.0.0.1` by default. Don't expose it on a
network address without putting an authenticating proxy in front of it.

## Things to know

- **One process per local index.** With `QDRANT_MODE=local`, the index can be opened by one process at a
  time, so the MCP server, the Streamlit UI and the API can't run together. Run Qdrant in Docker
  (`docker compose up -d qdrant`, `QDRANT_MODE=server`) to use them side by side.
- **Telemetry and cache.** MCP requests are logged like UI/API requests and use their own cache scope
  (`tenant_id = "mcp"`).
- **Errors.** An unknown domain, a missing API key or a failed start come back as readable tool errors,
  not crashes.

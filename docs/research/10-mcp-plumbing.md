# MCP Python SDK & FastMCP: Client and Server Plumbing

**Question:** How do you use the official MCP Python SDK and FastMCP to build (1) a CLIENT
that launches/connects to an MCP server, discovers tools via `list_tools`, and invokes them
via `call_tool`, and (2) a minimal MCP SERVER exposing a few tools? Covers transports
(stdio vs streamable HTTP), the session lifecycle (`initialize`), tool schema/result shapes,
async usage, and the current pinned `mcp` package version + Python support.

**TL;DR:**
- The official `mcp` package is at **v1.28.0** (June 16, 2026); requires Python >=3.10.
- The standalone `fastmcp` package is at **v3.4.2** (June 6, 2026); it was originally part of the SDK but is now a separate, widely-used package.
- Both packages expose async APIs: `ClientSession` for low-level clients; `fastmcp.Client` for a simpler high-level wrapper.
- Two transports: **stdio** (launch a subprocess, communicate over stdin/stdout) for local dev; **streamable HTTP** for production deployments.
- Session lifecycle always starts with `initialize` request → `initialize` response → `initialized` notification, all handled automatically by the SDKs.
- For `curate-mcp`: use `fastmcp.Client("server.py")` for rollouts (stdio, subprocess-per-episode) and a `FastMCP` mock server for dry-runs.

---

## MCP Concepts (tools, transports, lifecycle)

### What MCP Is

MCP (Model Context Protocol) is a JSON-RPC 2.0-based protocol that standardises how
clients (LLMs, agents) discover and call **tools** on servers. Each connection has three
phases:

1. **Initialization** — client sends `initialize` (protocol version + capabilities);
   server replies with its capabilities; client sends `notifications/initialized`.
2. **Operation** — client calls `tools/list`, `tools/call`, `resources/list`, etc.
3. **Shutdown** — client closes the transport (stdin pipe for stdio; HTTP connection for HTTP).

### Transports

| Transport | When to use | How it works |
|---|---|---|
| **stdio** | Local dev, tests, rollouts where server is a subprocess | Client spawns server process; JSON-RPC messages flow over stdin/stdout |
| **Streamable HTTP** | Production, remote servers | Server runs as HTTP service; recommended for scalability; supports `stateless_http=True` |

### Tool Schema Shape

A tool returned by `list_tools()` has:
```python
tool.name          # str — e.g. "migrate_table"
tool.description   # str — from function docstring
tool.inputSchema   # dict — JSON Schema for parameters
```

A `call_tool()` result has:
```python
result.content     # list[TextContent | ImageContent | EmbeddedResource]
result.isError     # bool
```
The most common case is `result.content[0].text` for a text response.

---

## Writing a Client (connect, list_tools, call_tool) — Code

### Low-level: Official `mcp` SDK (`ClientSession` + `stdio_client`)

Source: [modelcontextprotocol.io — Build a client](https://modelcontextprotocol.io/docs/develop/build-client)

```python
import asyncio
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def run():
    server_params = StdioServerParameters(
        command="python",
        args=["mock_server.py"],
        env=None,                # inherits current env; pass dict to override
    )

    async with AsyncExitStack() as stack:
        # 1. Open transport (launches subprocess)
        read, write = await stack.enter_async_context(stdio_client(server_params))

        # 2. Create session
        session: ClientSession = await stack.enter_async_context(
            ClientSession(read, write)
        )

        # 3. Initialize (mandatory first call; handles protocol handshake)
        await session.initialize()

        # 4. Discover tools
        tools_response = await session.list_tools()
        for tool in tools_response.tools:
            print(tool.name, tool.description)
            # tool.inputSchema is a JSON Schema dict

        # 5. Call a tool
        result = await session.call_tool(
            "migrate_table",
            {"source": "users_old", "target": "users_v2", "dry_run": True},
        )
        print(result.content[0].text)   # TextContent for most tools
        print("error?", result.isError)

asyncio.run(run())
```

### High-level: `fastmcp.Client` (simpler, recommended for curate-mcp)

Source: [gofastmcp.com — Client](https://gofastmcp.com/clients/client)

```python
import asyncio
from fastmcp import Client

# STDIO: pass script path — FastMCP launches the subprocess automatically
client = Client("mock_server.py")

async def run():
    async with client:                          # auto-initializes
        tools = await client.list_tools()
        for t in tools:
            print(t.name)

        result = await client.call_tool(
            "migrate_table",
            {"source": "users_old", "target": "users_v2", "dry_run": True},
        )
        print(result.data)                      # FastMCP unwraps TextContent

asyncio.run(run())
```

For **in-memory testing** (no subprocess, ideal for unit tests):

```python
from fastmcp import Client, FastMCP

server = FastMCP("MockServer")

@server.tool
def echo(msg: str) -> str:
    """Echo a message."""
    return msg

client = Client(server)          # in-process, no network

async def test():
    async with client:
        result = await client.call_tool("echo", {"msg": "hello"})
        print(result.data)       # "hello"
```

### HTTP Transport (low-level `mcp` SDK)

```python
from mcp.client.streamable_http import streamablehttp_client

async with streamablehttp_client("https://myserver.example.com/mcp") as (read, write, _):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
```

---

## Writing a Minimal Server (FastMCP) — Code

Source: [gofastmcp.com — Tools](https://gofastmcp.com/servers/tools);
[PyPI mcp 1.28.0](https://pypi.org/project/mcp/);
[FastMCP GitHub v3.4.2](https://github.com/PrefectHQ/fastmcp)

### Via `fastmcp` (standalone package, preferred)

```python
# mock_server.py
from fastmcp import FastMCP

mcp = FastMCP("DataMigrationMock")

@mcp.tool
def list_tables(schema: str = "public") -> list[str]:
    """List tables in the given schema."""
    return ["users", "orders", "products"]

@mcp.tool
def migrate_table(source: str, target: str, dry_run: bool = True) -> dict:
    """Simulate migrating a table."""
    return {
        "source": source,
        "target": target,
        "rows_migrated": 0 if dry_run else 42,
        "dry_run": dry_run,
        "status": "ok",
    }

@mcp.tool
async def validate_schema(table: str) -> str:
    """Async tool: validate table schema."""
    # async I/O would go here; sync tools run in a threadpool automatically
    return f"Schema for {table} is valid"

if __name__ == "__main__":
    # Default: stdio transport (for subprocess-based clients)
    mcp.run()

    # To run as HTTP server instead:
    # mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
```

FastMCP auto-generates JSON Schema from type hints and docstrings. No manual
schema writing needed.

### Via `mcp.server.fastmcp` (built into the official SDK)

The official `mcp` package (v1.28.0) ships `mcp.server.fastmcp.FastMCP`:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Demo", json_response=True)

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

mcp.run()
```

> **Note:** `json_response=True` is recommended for streamable HTTP when stateless
> mode is needed. For stdio (default), omit it.

---

## Recommendations for curate-mcp (client abstraction + mock server design; pinned `mcp` version)

### Version pinning

```toml
# pyproject.toml
[project]
requires-python = ">=3.10"
dependencies = [
    "mcp>=1.28,<2",       # official SDK; upper-bound <2 as recommended in SDK README
    "fastmcp>=3.4,<4",    # standalone FastMCP (richer client API, active dev)
]
```

### Client abstraction design

For rollouts, wrap `fastmcp.Client` in a thin `MCPEnvClient` class:
- Accept either a script path (stdio) or URL (HTTP) to select transport automatically.
- Expose `list_tools() -> list[ToolDef]` and `call_tool(name, args) -> str | dict`.
- Use in-memory `Client(server_instance)` during unit tests to avoid subprocesses.

```python
# src/curate_mcp/env/mcp_client.py  (sketch)
from fastmcp import Client, FastMCP
from typing import Union

class MCPEnvClient:
    def __init__(self, target: Union[str, FastMCP]):
        self._client = Client(target)   # str -> stdio or HTTP; FastMCP -> in-memory

    async def __aenter__(self):
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *args):
        await self._client.__aexit__(*args)

    async def list_tools(self):
        return await self._client.list_tools()

    async def call_tool(self, name: str, args: dict):
        result = await self._client.call_tool(name, args)
        return result.data
```

### Mock server design (data-migration flavored)

Keep the mock server in `tests/mock_server.py` or `src/curate_mcp/env/mock_server.py`.
Expose 4–6 tools that simulate a data-migration workflow:

| Tool | Purpose |
|---|---|
| `list_tables` | Discover tables in a schema |
| `get_table_schema` | Return column definitions |
| `migrate_table` | Move rows (supports dry_run) |
| `validate_migration` | Check row counts match |
| `rollback_migration` | Undo last migration |

This gives the RL agent a realistic multi-step task (discover → plan → execute → verify)
without any external dependencies.

Use `FastMCP` from either `fastmcp` or `mcp.server.fastmcp` — they share the same
decorator API.

---

## Open Questions / Risks

1. **Windows stdio subprocess behavior**: On Windows, `asyncio` subprocess handling can
   be finicky. Test `stdio_client` early; may need `asyncio.set_event_loop_policy(WindowsProactorEventLoopPolicy())` or to use `uvloop` alternative.
   _Uncertainty: not confirmed on Windows 11 with Python 3.12._

2. **`fastmcp` vs `mcp.server.fastmcp`**: The standalone `fastmcp` package (PrefectHQ)
   is more actively developed and has a richer client API. The bundled `mcp.server.fastmcp`
   is stable but lags. Recommend pinning standalone `fastmcp` for both server _and_ client.

3. **Protocol version**: Current spec is `2025-03-26`. The SDK negotiates this
   automatically; ensure mock server and client are on the same `mcp` package version
   to avoid version-mismatch errors.

4. **`call_tool` result shape**: `result.content` is a `list` — always check
   `result.isError` and handle multi-item content lists. The `fastmcp.Client`
   `.data` shortcut simplifies this but may hide error details.

5. **Multi-turn rollout lifecycle**: For GRPO, each rollout episode should spin up a
   fresh `MCPEnvClient` context (or reuse a long-lived one per episode group). The
   in-memory transport is ideal for training to avoid subprocess overhead at scale.

6. **FastMCP v3 client API stability**: v3 was released January 2026; v3.4.2 is current
   as of June 2026. The client API (`fastmcp.Client`) is relatively new — review
   changelog before pinning for training runs.

---

## Sources

- [MCP Python SDK — GitHub (modelcontextprotocol/python-sdk)](https://github.com/modelcontextprotocol/python-sdk)
- [Build an MCP Client — modelcontextprotocol.io](https://modelcontextprotocol.io/docs/develop/build-client)
- [MCP Session Lifecycle Specification (2025-03-26)](https://modelcontextprotocol.io/specification/2025-03-26/basic/lifecycle)
- [mcp package — PyPI (v1.28.0, June 16 2026)](https://pypi.org/project/mcp/)
- [FastMCP — GitHub (PrefectHQ/fastmcp, v3.4.2)](https://github.com/PrefectHQ/fastmcp)
- [FastMCP Tools documentation — gofastmcp.com](https://gofastmcp.com/servers/tools)
- [FastMCP Client documentation — gofastmcp.com](https://gofastmcp.com/clients/client)
- [Build an MCP Server with Python — Real Python](https://realpython.com/python-mcp-client/)

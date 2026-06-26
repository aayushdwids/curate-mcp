# Lesson 01 — What Is MCP?

> **Prerequisites:** None. This is the first lesson.
> **Phase:** 1 (Env harness)

---

## The one-sentence version

MCP (Model Context Protocol) is a standard way for an AI agent to discover and call
**tools** — functions living on a server — without the client needing to know how they
were written.

---

## Why do we need it?

Imagine you are building a robot arm and a brain separately. You need a plug-and-socket
standard so any brain can drive any arm without custom wiring. MCP is that standard for
LLMs and tool servers.

Before MCP, every tool-calling system had its own bespoke protocol. MCP standardises
three things:

1. How a client **discovers** which tools are available (`list_tools`).
2. How a client **calls** a tool with arguments (`call_tool`).
3. How the server **returns** the result.

---

## Core vocabulary

| Term | Plain meaning |
|---|---|
| **Server** | A program that owns tools. It sits and waits for requests. |
| **Client** | The code that connects to a server and calls its tools. In our project, the rollout loop is the client. |
| **Tool** | A named function exposed by the server. It has a name, a description, and a JSON schema for its arguments. |
| **Transport** | How messages physically travel. Two options: **stdio** (text through stdin/stdout — good for local dev) and **HTTP** (over the network — good for production). |
| **Session** | A live connection between one client and one server, starting with a handshake (`initialize`) and ending when the connection closes. |

---

## How a session works — three phases

```
1. Handshake
   Client → Server:  "initialize" (here is my protocol version)
   Server → Client:  "here are my capabilities"
   Client → Server:  "initialized" (got it, let's go)

2. Tool use  (repeats as many times as needed)
   Client → Server:  list_tools()
   Server → Client:  [{"name": "migrate_table", "description": "...", "inputSchema": {...}}, ...]

   Client → Server:  call_tool("migrate_table", {"source": "users_old", "target": "users_v2"})
   Server → Client:  {"rows_migrated": 42, "status": "ok"}

3. Shutdown
   Client closes the transport (stdout pipe or HTTP connection).
```

The SDKs handle phases 1 and 3 automatically — you only write code for phase 2.

---

## Stdio transport — how subprocess communication works

In **stdio transport** the client *spawns* the server as a child process. All JSON-RPC
messages travel through that process's stdin and stdout:

```
Client (Python)  ──stdin──►  Server process  (produces tool results)
                 ◄─stdout──
```

This is what we use during local development and training rollouts because:
- No network port needed.
- Server starts fresh every episode.
- Easy to test without running a daemon.

---

## What a tool looks like in code

On the **server side** (`mcp.server.fastmcp.FastMCP` decorator):

```python
@mcp.tool()
def get_schema(table: str) -> dict:
    """Get column metadata for one source table."""
    return call_tool(env, "get_schema", {"table": table})
```

FastMCP auto-generates the JSON schema from the type hints. No manual schema needed.

On the **client side** (`mcp.ClientSession`):

```python
result = await session.call_tool("get_schema", {"table": "contacts"})
data = result.content[0].text   # or result.structuredContent
```

The client does not need to know the tool is a Python function — it just sends a name
and a dict of arguments.

---

## Where this lives in our project

### The server — `mcp_server.py`

`src/curate_mcp/mcp_server.py` is a thin FastMCP server that wraps our mock migration
tools. It does **not** reimplement the tool logic — it calls through to
`migration_tools.call_tool` so the real in-process tests and the MCP protocol path
stay in sync.

Key lines:

```python
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("curate-mcp-migration")
env = make_default_env()          # one fresh MigrationEnv per server process

@mcp.tool()
def list_source_tables() -> dict:
    """List all source table names."""
    return call_tool(env, "list_source_tables", {})
```

Run it with: `python -m curate_mcp.mcp_server`

### The client — `mcp_client.py`

`src/curate_mcp/mcp_client.py` defines `MCPToolExecutor`. It:

1. Launches the server as a subprocess over stdio.
2. Runs the MCP handshake (`initialize`).
3. Exposes two methods the rollout loop uses: `list_tools()` and `call_tool(name, args)`.

It is interchangeable with `InProcessToolExecutor` — the rollout loop doesn't know or
care which one it has.

```python
async with MCPToolExecutor(default_server_params()) as executor:
    tools = await executor.list_tools()         # ToolSpec objects
    result = await executor.call_tool("get_schema", {"table": "contacts"})
    # result.content is a dict; result.is_error is a bool
```

---

## The ten migration tools

Our mock server exposes these tools (defined in `mcp_server.py`, business logic in
`migration_tools.py`):

| Tool name | What it does |
|---|---|
| `list_source_tables` | Returns the list of available source tables |
| `get_schema` | Returns column definitions for one table |
| `profile_data` | Null rates, row count, sample rows |
| `propose_field_mapping` | Declares a source→target column mapping |
| `validate_mapping` | Type-checks the mapping before use |
| `transform_records` | Applies the mapping to source rows → staging area |
| `dedupe_records` | Removes duplicates from a staged batch |
| `load_to_target` | Writes a staged batch to the target store |
| `validate_load` | Post-load assertions (row counts, uniqueness, etc.) |
| `get_record_counts` | Quick row counts across source / staging / target |

The agent must call these in sensible order to complete a migration — that multi-step
calling is exactly what we are training the model to do.

---

## Key terms

| Term | Definition |
|---|---|
| MCP | Model Context Protocol — a JSON-RPC 2.0 standard for LLM tool use |
| JSON-RPC | A protocol where requests and responses are JSON with a method name and parameters |
| stdio transport | Communicating through a process's stdin/stdout pipes |
| `list_tools` | MCP call that returns the available tools and their schemas |
| `call_tool` | MCP call that invokes one tool with arguments |
| `ClientSession` | The official `mcp` SDK class managing one connection |
| `FastMCP` | High-level decorator-based server builder (from `mcp.server.fastmcp`) |
| `ToolSpec` | Our internal type wrapping a tool's name, description, and JSON schema |
| `ToolResult` | Our internal type wrapping a tool's return value and error flag |

---

## See also

- Research deep dive: [`../research/10-mcp-plumbing.md`](../research/10-mcp-plumbing.md)
- Server code: [`../../src/curate_mcp/mcp_server.py`](../../src/curate_mcp/mcp_server.py)
- Client code: [`../../src/curate_mcp/mcp_client.py`](../../src/curate_mcp/mcp_client.py)
- Next lesson: [02-rlvr.md](02-rlvr.md) — why we reward the model with programs, not humans

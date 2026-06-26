"""An MCP-backed `ToolExecutor`: connects to an MCP server over stdio, discovers its
tools, and calls them — the "real protocol" path for the rollout loop.

It is interchangeable with `InProcessToolExecutor`; the rollout loop doesn't know which
one it has. Use it as an async context manager so the subprocess + session are cleaned up.
"""

from __future__ import annotations

import json
import sys
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from curate_mcp.types import ToolResult, ToolSpec

_SRC_DIR = Path(__file__).resolve().parents[1]  # .../src


def default_server_params() -> StdioServerParameters:
    """Launch our mock migration server with this repo's `src/` on the path (works without
    installing the package — important since the project is a uv 'virtual' project)."""
    bootstrap = (
        f"import sys; sys.path.insert(0, {str(_SRC_DIR)!r}); "
        "from curate_mcp.mcp_server import main; main()"
    )
    return StdioServerParameters(command=sys.executable, args=["-c", bootstrap])


def _extract_content(result: Any) -> dict:
    """Normalise an MCP CallToolResult into a plain dict.

    FastMCP returns a dict tool result as `structuredContent`; we fall back to parsing the
    first text block as JSON, and finally to wrapping raw text.
    """
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        # FastMCP wraps non-dict returns under {"result": ...}; unwrap if present.
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            try:
                return json.loads(text)
            except (ValueError, TypeError):
                return {"text": text}
    return {}


class MCPToolExecutor:
    def __init__(self, server_params: StdioServerParameters) -> None:
        self._params = server_params
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> "MCPToolExecutor":
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(self._params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._session = None
        self._stack = None

    async def list_tools(self) -> list[ToolSpec]:
        assert self._session is not None, "use MCPToolExecutor as an async context manager"
        resp = await self._session.list_tools()
        return [ToolSpec(name=t.name, description=t.description or "",
                         parameters=t.inputSchema or {}) for t in resp.tools]

    async def call_tool(self, name: str, arguments: dict) -> ToolResult:
        assert self._session is not None, "use MCPToolExecutor as an async context manager"
        result = await self._session.call_tool(name, arguments or {})
        content = _extract_content(result)
        is_error = bool(getattr(result, "isError", False)) or bool(content.get("error"))
        return ToolResult(name=name, content=content, is_error=is_error)

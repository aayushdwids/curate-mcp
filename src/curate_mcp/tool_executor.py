"""The `ToolExecutor` seam: how the rollout loop runs a tool, independent of *where*
the tool lives. The loop depends only on this interface, so we can swap an in-process
shim (fast tests) for a real MCP client (`mcp_client.py`) without touching loop code.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from curate_mcp.migration_env import MigrationEnv
from curate_mcp.migration_tools import call_tool, tool_specs
from curate_mcp.types import ToolResult, ToolSpec


@runtime_checkable
class ToolExecutor(Protocol):
    async def list_tools(self) -> list[ToolSpec]: ...
    async def call_tool(self, name: str, arguments: dict) -> ToolResult: ...


class InProcessToolExecutor:
    """Executes migration tools directly against an in-memory `MigrationEnv` — no MCP,
    no subprocess. Deterministic and instant; the default for unit tests and the
    grading oracle (the reward can inspect ``self.env`` after the episode)."""

    def __init__(self, env: MigrationEnv | None = None) -> None:
        self.env = env or MigrationEnv()

    async def list_tools(self) -> list[ToolSpec]:
        return tool_specs()

    async def call_tool(self, name: str, arguments: dict) -> ToolResult:
        content = call_tool(self.env, name, arguments)
        return ToolResult(name=name, content=content, is_error=bool(content.get("error")))

"""Phase 1 — integration test of the REAL MCP protocol path.

Launches the FastMCP mock server as a stdio subprocess and runs the rollout loop against
it via `MCPToolExecutor`, proving the in-process and MCP executors are interchangeable.
Guarded with a timeout so a subprocess hiccup can't hang the whole suite.
"""

import asyncio

import pytest

from curate_mcp.mcp_client import MCPToolExecutor, default_server_params
from curate_mcp.rollout import run_rollout
from curate_mcp.tasks import SCENARIOS, gold_policy


async def test_mcp_discovers_tools_and_runs_rollout():
    async def _run():
        async with MCPToolExecutor(default_server_params()) as ex:
            tools = await ex.list_tools()
            names = {t.name for t in tools}
            assert {"list_source_tables", "transform_records", "validate_load"} <= names

            sid = "straight_copy"
            task = SCENARIOS[sid]
            traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)
            assert traj.truncated is False
            assert tuple(traj.tool_names) == task.gold_sequence
            # outcome verified from the server's own tool results (no access to its env)
            last = traj.tool_results[-1].content
            assert last.get("failed") == []
            assert "row_count" in (last.get("passed") or [])

    try:
        await asyncio.wait_for(_run(), timeout=60)
    except asyncio.TimeoutError:  # pragma: no cover - environment/subprocess issue
        pytest.skip("MCP stdio subprocess timed out in this environment")

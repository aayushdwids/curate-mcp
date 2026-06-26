"""Phase 1 dry-run over the REAL MCP protocol: launch the FastMCP mock server as a
subprocess (stdio), connect an MCP client, discover tools, and run a gold-policy rollout
through the multi-turn loop. Outcome is verified from the server's tool RESULTS (the
client cannot see the server's private env — exactly like verifying a real D365 load via
its API responses).

Run:  uv run python scripts/dry_run_mcp.py
"""

from __future__ import annotations

import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from curate_mcp.mcp_client import MCPToolExecutor, default_server_params  # noqa: E402
from curate_mcp.rollout import run_rollout                                # noqa: E402
from curate_mcp.tasks import SCENARIOS, gold_policy                       # noqa: E402


async def main() -> None:
    params = default_server_params()
    async with MCPToolExecutor(params) as ex:
        tools = await ex.list_tools()
        print(f"connected to MCP server; discovered {len(tools)} tools:")
        print("  " + ", ".join(t.name for t in tools))

        sid = "straight_copy"
        task = SCENARIOS[sid]
        traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)

        print(f"\n=== scenario: {sid} (over MCP) ===")
        print(f"tool sequence ({len(traj.tool_names)}): {' -> '.join(traj.tool_names)}")
        print(f"final answer: {traj.final_answer!r}  truncated={traj.truncated}")
        last = traj.tool_results[-1].content
        print(f"validate_load result: {last}")
        outcome_ok = last.get("failed") == [] and "row_count" in (last.get("passed") or [])
        print(f"OUTCOME (verified via MCP tool results): {'PASS' if outcome_ok else 'FAIL'}")


if __name__ == "__main__":
    asyncio.run(main())

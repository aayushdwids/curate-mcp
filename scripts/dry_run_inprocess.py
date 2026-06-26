"""Phase 1/2 dry-run (no MCP, no model, no GPU): drive each scenario's gold policy through
the rollout loop with the in-process executor, then score it with the DUMMY reward (Phase 1)
and the full COMPOSITE reward (Phase 2). Prints real output proving the wiring.

Run:  uv run python scripts/dry_run_inprocess.py
"""

from __future__ import annotations

import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from curate_mcp.migration_env import make_default_env          # noqa: E402
from curate_mcp.rewards import composite_reward, dummy_reward    # noqa: E402
from curate_mcp.rollout import run_rollout                       # noqa: E402
from curate_mcp.tasks import SCENARIOS, gold_policy              # noqa: E402
from curate_mcp.tool_executor import InProcessToolExecutor       # noqa: E402


async def main() -> None:
    for sid, task in SCENARIOS.items():
        env = make_default_env()
        ex = InProcessToolExecutor(env)
        traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)
        breakdown = composite_reward(traj, task, env, budget=task.step_budget)

        print(f"\n=== scenario: {sid} ===")
        print(f"prompt: {task.prompt}")
        print(f"tool sequence ({len(traj.tool_names)}): {' -> '.join(traj.tool_names)}")
        print(f"final answer: {traj.final_answer!r}  truncated={traj.truncated}")
        print(f"dummy_reward (Phase 1): {dummy_reward(traj)}")
        print(f"composite (Phase 2): {breakdown.as_dict()}")


if __name__ == "__main__":
    asyncio.run(main())

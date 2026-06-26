"""The multi-turn rollout loop — the core engineering of the whole project.

generate -> (tool call) -> execute against a tool server -> feed result back -> repeat
-> final answer -> score the trajectory.

This is the trajectory generator GRPO samples K times per task. Here it is written in the
clearest possible form (one async function) so the mechanism is legible; later it is the
same shape whether the policy is a stub or a vLLM-decoded model, and whether the executor
is in-process or a real MCP client. See docs/learn/04-multi-turn-rollouts.md.
"""

from __future__ import annotations

from curate_mcp.policy import Policy
from curate_mcp.tool_executor import ToolExecutor
from curate_mcp.types import Task, Trajectory


async def run_rollout(task: Task, policy: Policy, executor: ToolExecutor,
                      max_turns: int = 12) -> Trajectory:
    """Run one episode and return its `Trajectory`.

    The loop runs up to `max_turns` tool-calling turns. If the policy emits a final
    answer it returns immediately (``truncated=False``); if the turn budget is exhausted
    first it returns the partial trajectory with ``truncated=True``.
    """
    traj = Trajectory(task_id=task.id)
    traj.messages.append({"role": "user", "content": task.prompt})

    for _ in range(max_turns):
        action = policy.act(traj)

        if action.is_final:
            traj.final_answer = action.final_answer
            traj.messages.append({"role": "assistant", "content": action.final_answer})
            return traj

        call = action.tool_call
        traj.tool_calls.append(call)
        traj.messages.append({
            "role": "assistant", "content": None,
            "tool_call": {"name": call.name, "arguments": call.arguments},
        })

        result = await executor.call_tool(call.name, call.arguments)
        traj.tool_results.append(result)
        traj.messages.append({
            "role": "tool", "name": call.name,
            "content": result.content, "is_error": result.is_error,
        })

    traj.truncated = True
    return traj

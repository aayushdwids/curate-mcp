"""Phase 1 — tests for the rollout loop, the in-process ToolExecutor, and the stub Policy.

The loop is async (the MCP executor is inherently async); the in-process executor is used
here so tests stay fast and free of subprocess/asyncio fragility on Windows.
"""

from curate_mcp.migration_env import make_default_env
from curate_mcp.tool_executor import InProcessToolExecutor
from curate_mcp.policy import ScriptedPolicy
from curate_mcp.rollout import run_rollout
from curate_mcp.types import Action, Task, Trajectory


def _trivial_task() -> Task:
    return Task(id="t", prompt="do it", gold_sequence=("list_source_tables",),
                check=lambda env: True)


async def test_executor_lists_tools_and_calls():
    ex = InProcessToolExecutor(make_default_env())
    tools = await ex.list_tools()
    assert any(t.name == "list_source_tables" for t in tools)
    res = await ex.call_tool("list_source_tables", {})
    assert res.is_error is False
    assert "contacts" in res.content["tables"]


async def test_executor_marks_errors():
    ex = InProcessToolExecutor(make_default_env())
    res = await ex.call_tool("nope", {})
    assert res.is_error is True


def test_scripted_policy_emits_actions_in_order():
    p = ScriptedPolicy([Action.call("list_source_tables"), Action.finish("done")])
    traj = Trajectory(task_id="t")
    assert p.act(traj).tool_call.name == "list_source_tables"
    assert p.act(traj).final_answer == "done"
    # exhausted -> defaults to a final answer (never loops forever)
    assert p.act(traj).is_final


async def test_rollout_completes_on_final_answer():
    ex = InProcessToolExecutor(make_default_env())
    policy = ScriptedPolicy([
        Action.call("list_source_tables"),
        Action.call("get_schema", {"table": "contacts"}),
        Action.finish("done"),
    ])
    traj = await run_rollout(_trivial_task(), policy, ex, max_turns=12)
    assert traj.truncated is False
    assert traj.final_answer == "done"
    assert traj.tool_names == ["list_source_tables", "get_schema"]
    assert len(traj.tool_results) == 2


async def test_rollout_truncates_at_max_turns():
    ex = InProcessToolExecutor(make_default_env())
    # a policy that never finishes (always calls a tool)
    never_finish = ScriptedPolicy([Action.call("list_source_tables")] * 100)
    traj = await run_rollout(_trivial_task(), never_finish, ex, max_turns=3)
    assert traj.truncated is True
    assert len(traj.tool_calls) == 3
    assert traj.final_answer is None


async def test_rollout_feeds_tool_result_back_to_policy():
    ex = InProcessToolExecutor(make_default_env())

    class FeedbackPolicy:
        """Calls list_source_tables, then finishes only if it SAW 'contacts' in the result."""

        def act(self, traj: Trajectory) -> Action:
            if not traj.tool_results:
                return Action.call("list_source_tables")
            last = traj.tool_results[-1].content
            saw = "contacts" in last.get("tables", [])
            return Action.finish("ok" if saw else "missing")

    traj = await run_rollout(_trivial_task(), FeedbackPolicy(), ex, max_turns=12)
    assert traj.final_answer == "ok"  # proves the result was visible on the next turn

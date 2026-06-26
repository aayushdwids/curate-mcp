"""Phase 2 — tests for the composite verifiable reward and its components.

Components: outcome (binary RLVR signal), format (schema-valid tool calls), tool-selection
(edit distance vs gold sequence), and a length/step penalty. Plus the composite and a
TRL-shaped adapter.
"""

from curate_mcp.migration_env import make_default_env
from curate_mcp.rewards import (
    RewardWeights,
    composite_reward,
    dummy_reward,
    format_reward,
    length_penalty,
    outcome_reward,
    tool_selection_reward,
    trl_reward_adapter,
)
from curate_mcp.rollout import run_rollout
from curate_mcp.tasks import SCENARIOS, gold_policy
from curate_mcp.policy import ScriptedPolicy
from curate_mcp.tool_executor import InProcessToolExecutor
from curate_mcp.types import Action, ToolCall, Trajectory


async def _run_gold(sid):
    env = make_default_env()
    ex = InProcessToolExecutor(env)
    task = SCENARIOS[sid]
    traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)
    return traj, task, env


# --- outcome -------------------------------------------------------------------------

async def test_outcome_reward_1_for_correct_migration():
    _, task, env = await _run_gold("straight_copy")
    assert outcome_reward(task, env) == 1.0


async def test_outcome_reward_0_for_no_migration():
    env = make_default_env()
    ex = InProcessToolExecutor(env)
    task = SCENARIOS["straight_copy"]
    await run_rollout(task, ScriptedPolicy([Action.finish("nope")]), ex)
    assert outcome_reward(task, env) == 0.0


# --- format --------------------------------------------------------------------------

async def test_format_reward_all_valid_for_gold():
    traj, _, _ = await _run_gold("straight_copy")
    assert format_reward(traj) == 1.0


def test_format_reward_half_when_one_call_malformed():
    traj = Trajectory(task_id="t")
    traj.tool_calls = [
        ToolCall("get_schema", {"table": "contacts"}),  # valid
        ToolCall("get_schema", {}),                       # missing required "table"
    ]
    assert format_reward(traj) == 0.5


def test_format_reward_zero_for_empty():
    assert format_reward(Trajectory(task_id="t")) == 0.0


# --- tool selection ------------------------------------------------------------------

def test_tool_selection_exact_match_is_one():
    task = SCENARIOS["straight_copy"]
    traj = Trajectory(task_id="t")
    traj.tool_calls = [ToolCall(n) for n in task.gold_sequence]
    assert tool_selection_reward(traj, task) == 1.0


def test_tool_selection_divergent_below_one():
    task = SCENARIOS["straight_copy"]
    traj = Trajectory(task_id="t")
    traj.tool_calls = [ToolCall(n) for n in task.gold_sequence] + [ToolCall("list_source_tables")]
    r = tool_selection_reward(traj, task)
    assert 0.0 <= r < 1.0


def test_tool_selection_empty_is_zero():
    task = SCENARIOS["straight_copy"]
    assert tool_selection_reward(Trajectory(task_id="t"), task) == 0.0


# --- length penalty ------------------------------------------------------------------

def test_length_penalty_zero_within_budget():
    traj = Trajectory(task_id="t")
    traj.tool_calls = [ToolCall("x")] * 3
    assert length_penalty(traj, budget=5) == 0.0


def test_length_penalty_grows_over_budget():
    traj = Trajectory(task_id="t")
    traj.tool_calls = [ToolCall("x")] * 8
    assert length_penalty(traj, budget=5) == 3.0
    traj.tool_calls = [ToolCall("x")] * 10
    assert length_penalty(traj, budget=5) == 5.0


# --- composite + adapter -------------------------------------------------------------

async def test_composite_combines_components():
    traj, task, env = await _run_gold("dedupe")
    w = RewardWeights(outcome=1.0, format=0.3, selection=0.5, length=0.05)
    b = composite_reward(traj, task, env, weights=w, budget=task.step_budget)
    assert b.outcome == 1.0
    assert b.format == 1.0
    assert b.selection == 1.0
    assert b.length == 0.0
    expected = 1.0 * 1.0 + 0.3 * 1.0 + 0.5 * 1.0 - 0.05 * 0.0
    assert abs(b.total - expected) < 1e-9


async def test_trl_adapter_returns_one_float_per_completion():
    t1, task1, e1 = await _run_gold("straight_copy")
    t2, task2, e2 = await _run_gold("dedupe")
    rewards = trl_reward_adapter(
        prompts=[task1.prompt, task2.prompt],
        completions=["<traj1>", "<traj2>"],
        trajectories=[t1, t2], tasks=[task1, task2], envs=[e1, e2],
    )
    assert isinstance(rewards, list)
    assert len(rewards) == 2
    assert all(isinstance(x, float) for x in rewards)


async def test_dummy_reward_rewards_a_completed_episode():
    traj, _, _ = await _run_gold("straight_copy")
    assert dummy_reward(traj) == 1.0
    assert dummy_reward(Trajectory(task_id="t", truncated=True)) == 0.0

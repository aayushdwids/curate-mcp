"""Phase 1 — the migration scenarios and their gold ("perfect agent") policies.

Each scenario's gold policy drives a correct multi-turn migration; afterwards the
scenario's programmatic `check(env)` must pass. The gold policy reads tool RESULTS to
thread the returned `mapping_id`/`job_id` — i.e. it uses the feed-back loop, like a real
agent would.
"""

import pytest

from curate_mcp.migration_env import make_default_env
from curate_mcp.rollout import run_rollout
from curate_mcp.tasks import SCENARIOS, gold_policy
from curate_mcp.tool_executor import InProcessToolExecutor


def test_there_are_multiple_scenarios():
    assert set(SCENARIOS) >= {"straight_copy", "dedupe", "rename_cast"}


@pytest.mark.parametrize("sid", list(SCENARIOS))
async def test_gold_policy_completes_and_passes_check(sid):
    env = make_default_env()
    ex = InProcessToolExecutor(env)
    task = SCENARIOS[sid]
    traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)

    assert traj.truncated is False
    assert traj.final_answer is not None
    # the gold policy emits exactly the scenario's gold tool sequence
    assert tuple(traj.tool_names) == task.gold_sequence
    # and the migration outcome is verifiably correct
    assert task.check(env) is True


async def test_empty_policy_fails_check():
    """A policy that does nothing should NOT satisfy the outcome check (sanity that the
    check is real, not vacuously true)."""
    from curate_mcp.policy import ScriptedPolicy
    from curate_mcp.types import Action

    env = make_default_env()
    ex = InProcessToolExecutor(env)
    task = SCENARIOS["straight_copy"]
    traj = await run_rollout(task, ScriptedPolicy([Action.finish("giving up")]), ex)
    assert traj.final_answer == "giving up"
    assert task.check(env) is False

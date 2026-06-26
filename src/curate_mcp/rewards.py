"""The composite verifiable reward — the scoring half of RLVR.

A trajectory is scored by four components, deliberately separable so each can be unit-
tested, logged, and ablated (research shows starting with outcome+format and enriching is
safer for small models — see docs/research/02-rlvr-reward-design.md):

  R = w_outcome * outcome      # binary, programmatic check of the migration (the RLVR signal)
    + w_format  * format       # fraction of tool calls with schema-valid arguments
    + w_select  * selection    # how close the tool ORDER is to the gold sequence
    - w_length  * length       # penalty for tool calls beyond a budget (anti reward-hacking)

The same per-trajectory logic is exposed through a TRL-shaped adapter so it can later be
passed to `GRPOTrainer` unchanged (see docs/research/16-trl-grpo-usage.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import jsonschema

from curate_mcp.migration_env import MigrationEnv
from curate_mcp.migration_tools import TOOLS
from curate_mcp.types import Task, Trajectory


# --------------------------------------------------------------------------------------
# Components
# --------------------------------------------------------------------------------------

def outcome_reward(task: Task, env: MigrationEnv) -> float:
    """1.0 iff the scenario's programmatic check passes against the final env state."""
    return 1.0 if task.check(env) else 0.0


def _args_valid(name: str, arguments: dict) -> bool:
    spec = TOOLS.get(name)
    if spec is None:
        return False
    try:
        jsonschema.validate(instance=arguments, schema=spec.parameters)
        return True
    except jsonschema.exceptions.ValidationError:
        return False


def format_reward(traj: Trajectory) -> float:
    """Fraction of tool calls whose arguments validate against the tool's JSON schema."""
    if not traj.tool_calls:
        return 0.0
    valid = sum(1 for c in traj.tool_calls if _args_valid(c.name, c.arguments))
    return valid / len(traj.tool_calls)


def _levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def tool_selection_reward(traj: Trajectory, task: Task) -> float:
    """1.0 for the exact gold tool ORDER; decreasing with insertions/deletions/substitutions."""
    observed = traj.tool_names
    gold = list(task.gold_sequence)
    if not observed and not gold:
        return 1.0
    dist = _levenshtein(observed, gold)
    return max(0.0, 1.0 - dist / max(len(observed), len(gold)))


def length_penalty(traj: Trajectory, budget: int) -> float:
    """Non-negative penalty equal to the number of tool calls beyond `budget` (0 within)."""
    return float(max(0, len(traj.tool_calls) - budget))


# --------------------------------------------------------------------------------------
# Composite
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RewardWeights:
    outcome: float = 1.0
    format: float = 0.3
    selection: float = 0.5
    length: float = 0.05


@dataclass(frozen=True)
class RewardBreakdown:
    outcome: float
    format: float
    selection: float
    length: float
    total: float

    def as_dict(self) -> dict:
        return {"outcome": self.outcome, "format": self.format, "selection": self.selection,
                "length": self.length, "total": self.total}


def composite_reward(traj: Trajectory, task: Task, env: MigrationEnv,
                     weights: RewardWeights | None = None,
                     budget: int | None = None) -> RewardBreakdown:
    """Combine the four components into a single reward, returning the full breakdown so
    each component can be logged (e.g. to W&B) separately."""
    w = weights or RewardWeights()
    b = budget if budget is not None else task.step_budget
    outcome = outcome_reward(task, env)
    fmt = format_reward(traj)
    sel = tool_selection_reward(traj, task)
    length = length_penalty(traj, b)
    total = (w.outcome * outcome + w.format * fmt + w.selection * sel - w.length * length)
    return RewardBreakdown(outcome=outcome, format=fmt, selection=sel, length=length, total=total)


# --------------------------------------------------------------------------------------
# Phase-1 dummy reward + TRL-shaped adapter
# --------------------------------------------------------------------------------------

def dummy_reward(traj: Trajectory) -> float:
    """A trivial reward used to prove the Phase-1 wiring: 1.0 if the episode finished with
    a final answer and at least one successful tool call, else 0.0. Replaced by
    `composite_reward` in Phase 2."""
    if traj.truncated or traj.final_answer is None:
        return 0.0
    ok = any(not r.is_error for r in traj.tool_results)
    return 1.0 if ok else 0.0


def trl_reward_adapter(prompts, completions, trajectories=None, tasks=None, envs=None,
                       weights: RewardWeights | None = None, **kwargs) -> list[float]:
    """Matches TRL's reward-function contract `f(prompts, completions, **kwargs) -> list[float]`.

    In real training, TRL's multi-turn rollout (environment_factory / rollout_func) produces
    one trajectory + final env per completion and passes them through as extra columns; here
    we accept them explicitly and return one composite reward per completion. The per-trajectory
    scoring logic is identical to what GRPOTrainer would call.
    """
    n = len(completions)
    trajectories = trajectories or [None] * n
    tasks = tasks or [None] * n
    envs = envs or [None] * n
    rewards: list[float] = []
    for traj, task, env in zip(trajectories, tasks, envs):
        if traj is None or task is None or env is None:
            rewards.append(0.0)
        else:
            rewards.append(float(composite_reward(traj, task, env, weights=weights).total))
    return rewards

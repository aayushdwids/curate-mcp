"""The `Policy` seam: what produces the next action given the episode so far.

A real policy will decode the next assistant turn from the LLM (parsing a tool call or a
final answer). For this milestone we ship a deterministic `ScriptedPolicy` that replays a
fixed list of actions — enough to drive and test the loop with no model and no GPU. Its
interface matches what a model-backed policy will implement, so it drops in later.
"""

from __future__ import annotations

from typing import Callable, Protocol, runtime_checkable

from curate_mcp.types import Action, Trajectory


@runtime_checkable
class Policy(Protocol):
    def act(self, trajectory: Trajectory) -> Action:
        """Return the next action given the episode so far (history + last tool result)."""
        ...


class ScriptedPolicy:
    """Replays a fixed sequence of `Action`s; once exhausted it always returns a final
    answer so the rollout loop can never spin forever."""

    def __init__(self, actions: list[Action], default: str = "done") -> None:
        self._actions = list(actions)
        self._i = 0
        self._default = default

    def act(self, trajectory: Trajectory) -> Action:  # noqa: ARG002 (history unused by stub)
        if self._i < len(self._actions):
            action = self._actions[self._i]
            self._i += 1
            return action
        return Action.finish(self._default)

    def reset(self) -> None:
        self._i = 0


class CallbackPolicy:
    """Drives an episode from a list of step functions, each `f(trajectory) -> Action`.

    Unlike `ScriptedPolicy`, a step can READ the trajectory so far — so it can thread an
    id returned by an earlier tool (e.g. a `mapping_id` or `job_id`) into a later call.
    Used to express per-scenario "gold" (perfect-agent) policies."""

    def __init__(self, steps: list[Callable[[Trajectory], Action]], default: str = "done") -> None:
        self._steps = list(steps)
        self._i = 0
        self._default = default

    def act(self, trajectory: Trajectory) -> Action:
        if self._i < len(self._steps):
            step = self._steps[self._i]
            self._i += 1
            return step(trajectory)
        return Action.finish(self._default)

    def reset(self) -> None:
        self._i = 0

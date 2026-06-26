"""Core data types shared across the harness.

Kept deliberately small and dependency-free so the teaching code (rollout loop,
rewards) reads cleanly and so these objects can be logged/serialized easily.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ToolSpec:
    """Describes one callable tool: a name, a human description, and a JSON-schema
    for its arguments (the same schema a model would be shown). `handler` runs the
    tool against a `MigrationEnv` (used by the in-process executor and the MCP server)."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict] | None = None


@dataclass
class ToolCall:
    """A request by the policy/model to invoke a tool with arguments."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    """The structured result of executing a `ToolCall`."""

    name: str
    content: dict[str, Any]
    is_error: bool = False


@dataclass
class Action:
    """One step the policy can take: either a tool call OR a final answer."""

    tool_call: ToolCall | None = None
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None

    @staticmethod
    def call(name: str, arguments: dict[str, Any] | None = None) -> "Action":
        return Action(tool_call=ToolCall(name=name, arguments=arguments or {}))

    @staticmethod
    def finish(text: str) -> "Action":
        return Action(final_answer=text)


@dataclass
class Trajectory:
    """The full record of one multi-turn episode — the unit the reward scores."""

    task_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    final_answer: str | None = None
    truncated: bool = False

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]


@dataclass(frozen=True)
class Task:
    """A migration scenario: the prompt shown to the model, the gold tool sequence
    (for the tool-selection reward) and a programmatic `check(env) -> bool` that
    decides outcome correctness with no LLM judge."""

    id: str
    prompt: str
    gold_sequence: tuple[str, ...]
    check: Callable[[Any], bool]
    step_budget: int = 12

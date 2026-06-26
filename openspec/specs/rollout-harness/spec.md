# rollout-harness Specification

## Purpose
TBD - created by archiving change scaffold-curate-mcp-harness. Update Purpose after archive.
## Requirements
### Requirement: Multi-turn rollout loop
The system SHALL provide a rollout function that drives a multi-turn episode: it asks a
`Policy` for the next action, and if the action is a tool call it executes that call via a
`ToolExecutor`, appends the observed result, and repeats until the policy emits a final
answer or a configured `max_turns` limit is reached. It SHALL return a `Trajectory`
capturing the task, every message, every tool call and result, the final answer, and a
`truncated` flag.

#### Scenario: Episode completes on final answer
- **WHEN** the policy emits one or more tool calls and then a final answer within `max_turns`
- **THEN** the rollout returns a `Trajectory` whose `tool_calls` are in call order, whose
  `final_answer` is set, and whose `truncated` flag is `False`

#### Scenario: Episode hits the turn limit
- **WHEN** the policy never emits a final answer before `max_turns` tool-calling turns elapse
- **THEN** the rollout stops, returns the partial `Trajectory`, and sets `truncated = True`

#### Scenario: Tool result is fed back to the policy
- **WHEN** the policy emits a tool call and the executor returns a result
- **THEN** that result is appended to the trajectory and made visible to the policy on the
  next turn (the policy's next action can depend on it)

### Requirement: Pluggable Policy abstraction
The system SHALL define a `Policy` interface that, given the current observation
(task + history), returns the next action (a tool call or a final answer). It SHALL ship a
deterministic stub policy usable without any model weights or GPU, so the loop can be
exercised and tested offline.

#### Scenario: Stub policy drives a scripted episode
- **WHEN** a stub policy configured with a scripted tool sequence is run through the loop
- **THEN** the loop executes that exact sequence of tool calls and then the final answer,
  deterministically and without loading any model

### Requirement: Pluggable ToolExecutor abstraction
The system SHALL define a `ToolExecutor` interface exposing `list_tools()` and
`call_tool(name, arguments)`. It SHALL ship an in-process executor (direct Python calls,
no MCP, for fast deterministic tests) and SHALL support an MCP-backed executor that speaks
the real MCP protocol to a server. Both implementations SHALL be interchangeable in the
rollout loop without changing loop code.

#### Scenario: In-process and MCP executors are interchangeable
- **WHEN** the same task + policy is run once with the in-process executor and once with
  the MCP executor against the equivalent mock server
- **THEN** both runs execute the same tool calls and produce equivalent trajectories


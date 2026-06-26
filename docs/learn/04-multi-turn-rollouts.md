# Lesson 04 — Multi-Turn Rollouts

> **Prerequisites:** [03-grpo-vs-ppo.md](03-grpo-vs-ppo.md)
> **Phase:** 1 (Env harness)

---

## What is a rollout?

A **rollout** is one complete episode: the model plays through a task from start to
finish, one step at a time, and we record everything that happened. Think of it like
recording a chess game — every move, every board state.

A **multi-turn** rollout means the model can go back and forth with the environment
many times before reaching a final answer. For us, each "turn" is the model either
calling a tool or deciding it is done.

---

## The generate → call → feed back → repeat loop

Here is the loop for one migration episode:

```
1. Show the model the task prompt ("migrate contacts to crm_contacts")

2. Model generates a tool call:
   {"name": "list_source_tables", "arguments": {}}

3. We execute that tool against the MCP server.
   Result: {"tables": ["contacts", "accounts", "leads"]}

4. We feed that result back to the model as context.

5. Model generates the next tool call:
   {"name": "get_schema", "arguments": {"table": "contacts"}}

6. Execute, feed back result.

7. ...repeat up to max_turns...

8. Model generates a final answer instead of a tool call.

9. We run check(env) to score the trajectory.
```

That entire sequence — from prompt to final answer — is one rollout. GRPO samples K
of these (all starting from the same prompt) to compute its group-relative advantages.

---

## The flat token buffer — how it looks to the model

The model does not see "turns" as separate events. It sees one long sequence of tokens,
growing as the episode progresses:

```
[system_prompt] [user_prompt]          ← context
[tool_call_1]                          ← model generated (TRAINED)
[tool_result_1]                        ← environment returned (MASKED)
[tool_call_2]                          ← model generated (TRAINED)
[tool_result_2]                        ← environment returned (MASKED)
[final_answer]                         ← model generated (TRAINED)
```

This is important: the tool results are just tokens appended to the conversation. The
model reads them as context for what to do next — exactly as you would read a tool's
output before deciding your next action.

---

## Loss masking — training only on what the model said

When we compute the loss (the gradient signal), we only want to train on tokens the
**model generated**. Tool results and the user's prompt were not the model's choice —
training on them would be like grading a student on the teacher's words.

| Token type | Loss mask | Reason |
|---|---|---|
| System / user prompt | 0 (masked out) | Not model-generated |
| Model's tool calls | 1 (included) | Model's own output |
| Model's reasoning | 1 (included) | Model's own output |
| Tool results from server | 0 (masked out) | Environment-generated |
| Padding | 0 (masked out) | Not part of the trajectory |

The code computes:

```python
loss = (policy_loss + kl_penalty) * loss_mask
normalized_loss = loss.sum() / loss_mask.sum()
```

`loss_mask.sum()` counts only the unmasked (model-generated) tokens, so longer
reasoning is not unfairly penalised relative to a short single-turn answer.

TRL's `GRPOTrainer` builds this mask automatically when you use its
`environment_factory` interface. If you write a custom rollout function you must build
it yourself, incrementally as turns accumulate.

---

## The Trajectory object — our data structure

Every rollout produces a `Trajectory`. In `src/curate_mcp/types.py`:

```python
@dataclass
class Trajectory:
    task_id: str
    messages: list[dict]       # full conversation (for re-feeding to the model)
    tool_calls: list[ToolCall] # every tool the model called
    tool_results: list[ToolResult] # every result the server returned
    final_answer: str | None   # None if truncated
    truncated: bool            # True if we hit max_turns without a final answer

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]  # used by tool_selection_reward
```

Each `ToolCall` has a `name` and `arguments` dict. Each `ToolResult` has a `content`
dict and an `is_error` flag. These feed directly into the reward functions in
`rewards.py`.

---

## The rollout loop — `rollout.py`

`src/curate_mcp/rollout.py` contains the entire loop as a single async function,
`run_rollout`. Read it — it is short:

```python
async def run_rollout(task, policy, executor, max_turns=12) -> Trajectory:
    traj = Trajectory(task_id=task.id)
    traj.messages.append({"role": "user", "content": task.prompt})

    for _ in range(max_turns):
        action = policy.act(traj)          # generate next step

        if action.is_final:               # model said "I'm done"
            traj.final_answer = action.final_answer
            traj.messages.append({"role": "assistant", "content": action.final_answer})
            return traj

        call = action.tool_call
        traj.tool_calls.append(call)
        traj.messages.append({"role": "assistant", ..., "tool_call": {...}})

        result = await executor.call_tool(call.name, call.arguments)
        traj.tool_results.append(result)
        traj.messages.append({"role": "tool", ..., "content": result.content})

    traj.truncated = True   # ran out of turns without a final answer
    return traj
```

The loop has three seams you can swap independently:

| Seam | Type | What you swap |
|---|---|---|
| `policy` | `Policy` protocol | `ScriptedPolicy` (testing) → real LLM (training) |
| `executor` | `ToolExecutor` protocol | `InProcessToolExecutor` (fast) ↔ `MCPToolExecutor` (real MCP) |
| `task` | `Task` dataclass | any migration scenario from `tasks.py` |

---

## The Policy — `policy.py`

`src/curate_mcp/policy.py` defines the `Policy` protocol and two concrete implementations:

- **`ScriptedPolicy`** — replays a fixed list of `Action` objects. Used in tests and
  dry-runs where you want deterministic behaviour without a GPU.
- **`CallbackPolicy`** — plays each step via a lambda that can *read* the trajectory
  so far. Used by the "gold" perfect-agent policies in `tasks.py` to thread IDs
  (like `mapping_id` or `job_id`) from one tool's result into the next call.

In real training, both are replaced by a model-backed policy that calls the LLM to
generate the next action.

---

## An `Action` — the unit of one step

```python
@dataclass
class Action:
    tool_call: ToolCall | None = None
    final_answer: str | None = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None
```

An `Action` is either a tool call or a final answer — never both, never neither.
`Action.call("get_schema", {"table": "contacts"})` is a convenience constructor;
`Action.finish("Migration complete")` signals the end of the episode.

---

## Truncated trajectories

If the model uses all `max_turns` without emitting a final answer, `run_rollout` sets
`traj.truncated = True` and returns. The reward function in `rewards.py` checks:

```python
def dummy_reward(traj: Trajectory) -> float:
    if traj.truncated or traj.final_answer is None:
        return 0.0   # no reward for running out of turns
    ...
```

Truncation is always scored 0. This discourages the model from dragging on forever.

---

## Key terms

| Term | Definition |
|---|---|
| Rollout | One complete episode from prompt to final answer (or truncation) |
| Multi-turn | An episode with multiple back-and-forth tool calls before the final answer |
| Trajectory | The data structure recording everything that happened in one rollout |
| Loss mask | A binary array selecting which tokens contribute to the gradient |
| Action | One step the model takes: either a tool call or a final answer |
| Policy | The model's strategy for producing the next action given the conversation so far |
| ToolCall | A request to run a named tool with a dict of arguments |
| ToolResult | What the MCP server returns: content dict + is_error flag |
| Truncated | Episode ended because max_turns was reached, not because the model finished |
| TITO invariant | Token-In Token-Out: never decode sampled tokens and re-encode them (causes token drift) |

---

## See also

- Research deep dive: [`../research/04-multiturn-rollouts.md`](../research/04-multiturn-rollouts.md)
- Rollout loop: [`../../src/curate_mcp/rollout.py`](../../src/curate_mcp/rollout.py)
- Policy implementations: [`../../src/curate_mcp/policy.py`](../../src/curate_mcp/policy.py)
- Data types: [`../../src/curate_mcp/types.py`](../../src/curate_mcp/types.py)
- Next lesson: [05-composite-reward.md](05-composite-reward.md) — how we score a finished trajectory

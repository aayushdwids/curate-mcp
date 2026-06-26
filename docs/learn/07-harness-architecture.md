# Lesson 7 — How our harness fits together

You've met the concepts (MCP, RLVR, GRPO, rollouts, rewards, LoRA). This lesson is the
**map**: how the actual code in [`src/curate_mcp/`](../../src/curate_mcp/) wires those ideas
into something you can run today — and where a real model + trainer plug in later.

## The one big idea: two "seams"

The whole design hangs on two small interfaces (think of them as power sockets). The rollout
loop only talks to these, so we can change *what's plugged in* without touching the loop:

- **`Policy`** — "what should I do next?" Given the conversation so far, it returns an
  **Action** (either a tool call or a final answer). Today it's a hand-written stub; later
  it's the LLM decoding its next move. → [`policy.py`](../../src/curate_mcp/policy.py)
- **`ToolExecutor`** — "actually run this tool." `list_tools()` and `call_tool(name, args)`.
  Today it's either an in-process shim or a real MCP client — *the loop can't tell which*.
  → [`tool_executor.py`](../../src/curate_mcp/tool_executor.py), [`mcp_client.py`](../../src/curate_mcp/mcp_client.py)

Because both ends are swappable, the same loop runs in a fast unit test (in-process, no
network) and over the real MCP protocol (subprocess + stdio).

## The data that flows: a `Trajectory`

A **Trajectory** is the diary of one episode: the prompt, every assistant message, every
tool call + result, the final answer, and whether it ran out of turns. It's the thing the
reward reads. → [`types.py`](../../src/curate_mcp/types.py)

## The loop itself

```
run_rollout(task, policy, executor, max_turns):
    start a Trajectory from the task prompt
    repeat up to max_turns:
        action = policy.act(trajectory)          # generate
        if action is a final answer: stop        # done
        result = await executor.call_tool(...)    # execute the tool
        append the call + result to the trajectory  # feed back
    return the trajectory (mark truncated if we ran out of turns)
```

That's the **core engineering** of the whole project, in ~30 lines.
→ [`rollout.py`](../../src/curate_mcp/rollout.py). This is exactly the trajectory GRPO will
sample K times per task.

## The world the tools act on

- **`MigrationEnv`** — an in-memory fake of a data-migration system: immutable `source`
  tables flow through `staging` into `target` tables. `reset()` gives every episode a clean
  start. Swap the fixtures to retarget to another domain. → [`migration_env.py`](../../src/curate_mcp/migration_env.py)
- **The 10 tools** (`list_source_tables`, `get_schema`, `propose_field_mapping`,
  `validate_mapping`, `transform_records`, `dedupe_records`, `load_to_target`,
  `validate_load`, …) are plain functions over `MigrationEnv`. They enforce **ordering
  gates** (you can't `transform` before a `validate`) so the agent must learn the real
  workflow. → [`migration_tools.py`](../../src/curate_mcp/migration_tools.py)

Both the in-process executor and the MCP server call these *same* functions — one source of
truth, so the test path and the protocol path can never disagree.
→ [`mcp_server.py`](../../src/curate_mcp/mcp_server.py)

## Scoring: the reward

After the loop, the **composite reward** scores the trajectory:
`outcome` (did the migration verifiably succeed?) + `format` (valid tool-call args) +
`tool-selection` (right tools, right order) − `length` (penalty for needless calls). It also
ships a TRL-shaped adapter so the *identical* scoring drops into the real trainer later.
→ [`rewards.py`](../../src/curate_mcp/rewards.py) · concept: [Lesson 5](05-composite-reward.md)

## Tasks = scenarios

Each **Task** bundles a prompt, a gold tool sequence, and a programmatic `check(env) -> bool`
(the verifiable outcome). The "gold policy" for each scenario is a perfect agent we use to
prove the loop + reward end-to-end without a model. → [`tasks.py`](../../src/curate_mcp/tasks.py)

## Picture it

```
            ┌─────────────┐   action    ┌──────────────┐
   prompt → │   Policy    │ ──────────► │  run_rollout │
            │ (stub→LLM)  │ ◄────────── │   (loop)     │
            └─────────────┘  trajectory └──────┬───────┘
                                               │ call_tool
                                       ┌───────▼────────┐
                                       │  ToolExecutor  │  in-process  ── MigrationEnv
                                       │  (seam)        │  OR  MCP client ── stdio ── FastMCP server ── MigrationEnv
                                       └───────┬────────┘
                                               │ Trajectory
                                       ┌───────▼────────┐
                                       │ composite reward│ → number(s) GRPO learns from
                                       └────────────────┘
```

## Where training plugs in (later)

Swap the stub `Policy` for the LLM (decoded by vLLM), let GRPO sample **K** trajectories per
task, score each with our reward, and update small **LoRA** adapters. The multi-turn "seam"
in [`scripts/train_grpo.py`](../../scripts/train_grpo.py) is where our loop meets TRL's
`GRPOTrainer`. Nothing about the loop or reward changes. See
[`docs/SUMMARY.md`](../SUMMARY.md) for the exact commands.

## Key terms
- **Seam / interface** — a small contract (`Policy`, `ToolExecutor`) that lets you swap
  implementations without rewriting the code that uses them.
- **Trajectory** — the full record of one episode; the unit the reward scores.
- **Gold policy** — a hand-written "perfect agent" used to test the pipeline without a model.

## See also
- Concepts: [01 MCP](01-what-is-mcp.md) · [02 RLVR](02-rlvr.md) · [03 GRPO](03-grpo-vs-ppo.md)
  · [04 rollouts](04-multi-turn-rollouts.md) · [05 reward](05-composite-reward.md) · [06 LoRA](06-lora-qlora.md)
- Code: everything under [`src/curate_mcp/`](../../src/curate_mcp/) · Handoff: [`docs/SUMMARY.md`](../SUMMARY.md)

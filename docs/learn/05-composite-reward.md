# Lesson 05 — The Composite Reward

> **Prerequisites:** [02-rlvr.md](02-rlvr.md), [04-multi-turn-rollouts.md](04-multi-turn-rollouts.md)
> **Phase:** 2 (Real composite reward)

---

## One number to rule them all

After the rollout is over, we need to collapse everything the model did into **one
number** that GRPO can use to update weights. We call this the **reward**.

Scoring a multi-turn migration is harder than scoring a one-shot answer:
- Did the migration succeed? (the big one)
- Were the tool calls well-formed JSON?
- Did the model call the tools in a sensible order?
- Did the model waste extra turns it did not need?

We break the reward into four components and add them up.

---

## Component 1 — Outcome reward (the RLVR signal)

This is the verifiable reward from lesson 02. A Python function checks whether the
migration state is correct after the episode ends.

```
R_outcome = 1.0  if check(env) returns True
           = 0.0  otherwise
```

This is the **primary signal**. It dominates the others (weight = 1.0). Everything
else is there to give the model learning signal even on failed episodes.

In `rewards.py`:

```python
def outcome_reward(task: Task, env: MigrationEnv) -> float:
    return 1.0 if task.check(env) else 0.0
```

---

## Component 2 — Format reward

A tool call is **well-formed** if its arguments match the tool's JSON schema. For
example, `get_schema` expects `{"table": str}`. Passing `{"tbl": 123}` is malformed.

```
R_format = fraction of tool calls with valid arguments
          (between 0.0 and 1.0)
```

This reward is **dense** (computed for every tool call, not just at the end). Even
when the migration fails, the model can get partial credit for calling tools correctly.

In `rewards.py`:

```python
def format_reward(traj: Trajectory) -> float:
    if not traj.tool_calls:
        return 0.0
    valid = sum(1 for c in traj.tool_calls if _args_valid(c.name, c.arguments))
    return valid / len(traj.tool_calls)
```

`_args_valid` uses `jsonschema.validate` against the tool's declared parameter schema.
If the tool name is not recognised at all, the call also scores 0.

---

## Component 3 — Tool selection reward

Did the model call the **right tools in the right order**?

Each scenario in `tasks.py` defines a `gold_sequence` — the ideal tool order:

```python
_STRAIGHT_COPY = Task(
    gold_sequence=("list_source_tables", "get_schema", "propose_field_mapping",
                   "validate_mapping", "transform_records", "load_to_target", "validate_load"),
    ...
)
```

We compare the model's actual tool sequence to the gold sequence using **edit
distance** (Levenshtein distance) — the minimum number of insertions, deletions, and
substitutions needed to turn one list into the other. We then normalise to [0, 1]:

```
R_selection = 1.0 - (edit_distance / max(len(actual), len(gold)))
```

Perfect match = 1.0. Every wrong or missing tool call reduces the score.

In `rewards.py`:

```python
def tool_selection_reward(traj: Trajectory, task: Task) -> float:
    observed = traj.tool_names          # list of tool names in order
    gold = list(task.gold_sequence)
    dist = _levenshtein(observed, gold)
    return max(0.0, 1.0 - dist / max(len(observed), len(gold)))
```

---

## Component 4 — Length penalty (anti reward-hacking)

Without a penalty, the model might learn to make many redundant tool calls. If the
tool-selection reward gives partial credit per correct call, calling `list_source_tables`
five times could inflate the score.

The length penalty discourages extra tool calls beyond a reasonable budget:

```
P_length = max(0, num_tool_calls - step_budget)
```

Each extra call beyond the budget costs 0.05 reward points (configurable). Within
budget, the penalty is zero.

In `rewards.py`:

```python
def length_penalty(traj: Trajectory, budget: int) -> float:
    return float(max(0, len(traj.tool_calls) - budget))
```

---

## What is reward hacking?

**Reward hacking** is when a model learns to score high rewards through a loophole
rather than by actually solving the task.

Examples:
- Calling `list_source_tables` 10 times inflates the turn count but might game a
  poorly designed selection reward.
- Submitting empty `{}` as mapping arguments that pass a shallow schema check but
  produce no useful migration.
- Stopping after one tool call to avoid the length penalty, even though the task
  requires five.

Our composite reward mitigates this:
- The outcome reward is the largest term — no real migration means the big score is 0.
- The length penalty normalises to the *reference* trajectory length (the gold), so
  extra calls dilute rather than inflate.
- The MCP server enforces prerequisites (e.g., `transform_records` requires a valid
  mapping first), so the server itself blocks some shortcuts.

---

## Putting it together — `composite_reward`

```
R_total = 1.0 × R_outcome
        + 0.3 × R_format
        + 0.5 × R_selection
        − 0.05 × P_length
```

The full function in `rewards.py`:

```python
def composite_reward(traj, task, env, weights=None, budget=None) -> RewardBreakdown:
    w = weights or RewardWeights()   # outcome=1.0, format=0.3, selection=0.5, length=0.05
    b = budget if budget is not None else task.step_budget
    outcome  = outcome_reward(task, env)
    fmt      = format_reward(traj)
    sel      = tool_selection_reward(traj, task)
    length   = length_penalty(traj, b)
    total    = (w.outcome * outcome + w.format * fmt + w.selection * sel
                - w.length * length)
    return RewardBreakdown(outcome=outcome, format=fmt, selection=sel,
                           length=length, total=total)
```

It returns a `RewardBreakdown` dataclass so each component can be logged to W&B
separately. When training stalls, you look at the components: "are we failing on
format or outcome?"

---

## A worked example

Model attempts a "straight copy" (7-step gold sequence). It calls 8 tools — all with
valid JSON — but in a slightly wrong order (called `get_record_counts` instead of
`validate_mapping`), and the final row count does not match (migration failed).

| Component | Calculation | Score |
|---|---|---|
| Outcome | check fails | 0.0 |
| Format | 8/8 calls have valid JSON | 1.0 |
| Selection | 1 wrong tool out of max(8, 7) = 8 → 1 − 1/8 | 0.875 |
| Length penalty | 8 − 7 = 1 extra call | 1 |
| **Total** | 1.0×0 + 0.3×1.0 + 0.5×0.875 − 0.05×1 | **0.688** |

The model still gets 0.688 reward even though it failed the migration — because it
called tools correctly and in mostly the right order. This partial credit gives GRPO
a gradient to learn from.

---

## The Phase 1 dummy reward

Before the real composite reward was built, `rewards.py` includes a simpler
`dummy_reward` used to verify the pipeline:

```python
def dummy_reward(traj: Trajectory) -> float:
    if traj.truncated or traj.final_answer is None:
        return 0.0
    ok = any(not r.is_error for r in traj.tool_results)
    return 1.0 if ok else 0.0
```

1.0 if the episode completed with at least one successful tool call; 0.0 otherwise.
This is enough to test the wiring before adding the migration-specific logic.

---

## Key terms

| Term | Definition |
|---|---|
| Composite reward | A weighted sum of multiple reward components |
| Outcome reward | Binary check: did the migration succeed? (the RLVR verifiable signal) |
| Format reward | Fraction of tool calls with valid JSON arguments per the tool's schema |
| Tool selection reward | How closely the model's tool order matches the gold sequence |
| Length penalty | Cost for making more tool calls than the step budget allows |
| Step budget | The expected number of tool calls for a scenario (from `task.step_budget`) |
| Edit distance | Minimum edits (insert/delete/substitute) to transform one sequence into another |
| Gold sequence | The ideal tool order, defined per scenario in `tasks.py` |
| Reward hacking | Exploiting a loophole in the reward function to score high without solving the task |
| RewardBreakdown | Our dataclass holding the four components + total for W&B logging |

---

## See also

- Research deep dive: [`../research/02-rlvr-reward-design.md`](../research/02-rlvr-reward-design.md)
- Migration task design: [`../research/14-migration-task-design.md`](../research/14-migration-task-design.md)
- Reward code: [`../../src/curate_mcp/rewards.py`](../../src/curate_mcp/rewards.py)
- Task scenarios: [`../../src/curate_mcp/tasks.py`](../../src/curate_mcp/tasks.py)
- Next lesson: [06-lora-qlora.md](06-lora-qlora.md) — how to train a 3B model on one GPU

# Lesson 02 — Reinforcement Learning and RLVR

> **Prerequisites:** [01-what-is-mcp.md](01-what-is-mcp.md)
> **Phase:** 1 & 2

---

## Reinforcement Learning in 5 minutes

**Reinforcement Learning (RL)** is a way of training a program by letting it try things
and telling it whether each attempt was good or bad. Three pieces:

| Piece | What it means | In our project |
|---|---|---|
| **Agent** | The thing that takes actions | The language model |
| **Environment** | The world it acts in | The mock migration MCP server |
| **Reward** | A number saying how well it did | A Python function that checks the migration result |

The loop is always the same:

```
Agent sees situation → Agent acts → Environment gives reward → Agent updates → repeat
```

For a language model, "acting" means generating text. The model generates a tool call,
the environment runs it, and the environment returns a reward number. The model's
parameters are then nudged so it is more likely to generate actions that earned high
rewards.

---

## Why not just use examples (supervised learning)?

In **supervised fine-tuning (SFT)** you show the model thousands of (question, perfect
answer) pairs and train it to copy them. It is like learning to cook by reading recipes.

Problems with SFT for tool use:
- You need lots of *perfect* labelled trajectories — expensive to collect.
- The model learns to imitate without understanding *why* the answer is right.
- It can memorise instead of generalise.

RL lets the model discover good trajectories through trial and error, even when you
cannot easily write them all down.

---

## What is RLVR?

**RLVR — Reinforcement Learning with Verifiable Rewards** — is a special flavour of RL
where the reward comes from a deterministic program rather than a human judge or a
second neural network trained to mimic human preferences.

### The key question: is this task "verifiable"?

A task is verifiable when a Python function can check whether the answer is correct
without any subjective judgment:

| Task | Verifier | Why it works |
|---|---|---|
| Math problem | Compare final answer to known answer | Math has one right answer |
| Code | Run unit tests | Tests are deterministic |
| Data migration | Check row counts + schema in the target | The expected state is defined |

Compare this to "write a poem" — there is no correct poem, so no deterministic verifier.

### The RLVR formula

```
Old way (RLHF): policy → reward_model (another neural net) → reward
New way (RLVR): policy → verifier (a Python function) → reward
```

By removing the reward model, you remove an entire learned neural network that can
itself be wrong, biased, or hacked. The verifier either passes or fails. No learned
parameters, no drift.

---

## Famous example: DeepSeek-R1

DeepSeek-R1 (Jan 2025) used exactly **two** verifiable reward signals to train a model
to reason through math problems:

1. **Accuracy reward** — does the final answer match the known answer? (0 or 1)
2. **Format reward** — did the model use `<think>` tags properly? (0 or 1)

Those two simple signals drove the model from 15.6% → 71% on a hard math benchmark
(AIME 2024). No human labels at training time.

The lesson: simple verifiable signals are surprisingly powerful.

---

## What makes our migration task verifiable?

When the model completes a migration, we run a Python function called `check` that
inspects the final state of the migration environment:

```python
# from src/curate_mcp/tasks.py, Scenario 1 (straight copy)
def _check_straight_copy(env: MigrationEnv) -> bool:
    return len(env.target.get("crm_contacts", [])) == len(env.source["contacts"])
```

This function returns `True` if the target table has exactly as many rows as the source.
No LLM judge. No human. Just Python comparing two integers.

Every scenario in `tasks.py` ships its own `check` function. The `Task` datatype
(in `types.py`) bundles the prompt, the gold tool sequence, and the `check` together:

```python
# from src/curate_mcp/types.py
@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    gold_sequence: tuple[str, ...]
    check: Callable[[Any], bool]   # <-- the verifiable reward
    step_budget: int = 12
```

---

## Reward is not just pass/fail — it's a number

In `rewards.py` the outcome reward is the primary signal, but the full composite reward
also gives partial credit for format and tool selection. Even when the migration fails,
the model gets small positive signals if it called tools with valid JSON arguments.

This matters because GRPO (the next lesson) needs *variance* across attempts to learn.
If the model always scores 0.0, there is nothing to learn from.

---

## The RLVR cycle in our project

```
Task prompt (from tasks.py)
    ↓
Model generates tool calls  (policy / rollout.py)
    ↓
MCP server executes them   (mcp_server.py / mcp_client.py)
    ↓
check(env) → True or False  (tasks.py)
    ↓
composite_reward(...)       (rewards.py) → a float
    ↓
GRPO uses that float to update model weights
```

No human in that loop. That is RLVR.

---

## What reward hacking is (and why it matters)

**Reward hacking** happens when the model learns to score high rewards by exploiting
the verifier rather than actually solving the task.

Example: if our verifier only checks row counts, the model might learn to duplicate a
row it already has instead of migrating from the source. Row count matches; migration
is wrong.

Mitigations we use:
- The verifier checks *both* row counts and that the data came from the right source.
- A length penalty discourages the model from making many extra tool calls that happen
  to trigger a partial-credit signal.
- The MCP server resets to a fresh `MigrationEnv` every episode, so nothing carries
  over between runs.

---

## Key terms

| Term | Definition |
|---|---|
| RL | Reinforcement Learning — training via trial and error with rewards |
| RLVR | RL with Verifiable Rewards — reward is a deterministic program |
| Agent | The model that takes actions |
| Environment | The MCP server + migration state the agent interacts with |
| Reward | A scalar number measuring how well the agent did |
| Policy | The model's strategy for choosing actions given the current state |
| Verifier | A Python function that checks correctness without human judgment |
| Reward hacking | Gaming the verifier to score high without solving the real task |
| SFT | Supervised Fine-Tuning — training on labelled (input, correct output) pairs |

---

## See also

- Research deep dive: [`../research/02-rlvr-reward-design.md`](../research/02-rlvr-reward-design.md)
- Reward code: [`../../src/curate_mcp/rewards.py`](../../src/curate_mcp/rewards.py)
- Task scenarios: [`../../src/curate_mcp/tasks.py`](../../src/curate_mcp/tasks.py)
- Next lesson: [03-grpo-vs-ppo.md](03-grpo-vs-ppo.md) — the RL algorithm we use and why it fits one GPU

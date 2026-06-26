# Learn curate-mcp from scratch

A beginner track — **one concept per lesson, explained before the code that uses it**. No ML
background assumed; every acronym is defined on first use. Read in order, or jump to what you
need. Each lesson links a deeper [research note](../research/00-overview.md) and the code it
explains.

| # | Lesson | You'll understand |
|---|--------|-------------------|
| 1 | [What is MCP?](01-what-is-mcp.md) | The Model Context Protocol: tools, client vs server, how our mock migration server/client work |
| 2 | [RLVR](02-rlvr.md) | Reinforcement learning in 5 minutes, then "RL with Verifiable Rewards" — the reward is a *program* that checks the answer |
| 3 | [GRPO vs PPO](03-grpo-vs-ppo.md) | The RL algorithm: sample K answers, learn from how each scores *relative to the group*; no critic → cheap on one GPU |
| 4 | [Multi-turn rollouts](04-multi-turn-rollouts.md) | generate → tool call → execute → feed back → repeat → score; and "loss masking" |
| 5 | [The composite reward](05-composite-reward.md) | outcome + format + tool-selection − length penalty, and what "reward hacking" is |
| 6 | [LoRA & QLoRA](06-lora-qlora.md) | Fine-tune tiny adapters instead of the whole model so it fits one GPU |
| 7 | [Harness architecture](07-harness-architecture.md) | How all the code modules fit together (the map) |

**Then:** the design rationale lives in [`../DECISIONS.md`](../DECISIONS.md), the full research
in [`../research/`](../research/00-overview.md), and the "what runs + what to do next" handoff
in [`../SUMMARY.md`](../SUMMARY.md).

> These lessons stay in lock-step with the code: a concept is taught before the module that
> uses it. If you change the harness, update the matching lesson.

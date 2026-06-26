# curate-mcp

Teaching a small open-weight model to be an expert at **reliable multi-turn MCP tool use for data migration** — using reinforcement learning, on a single GPU, from scratch. Lead use case: **Dynamics 365 (D365) data migration**.

> **Status:** ✅ Phases 0-2 built and verified (research + environment + scaffolding +
> dry-run). Training/eval (Phases 3-4) are designed and handed off. This is a from-scratch
> learning project with a parallel teaching track in [`docs/learn/`](docs/learn/).
>
> **This milestone — research + environment + scaffolding only (no training).**
> The first autonomous run does *not* train and spends *no* money: it researched the
> methodology (16 cited notes in [`docs/research/`](docs/research/00-overview.md)), pinned a
> known-good dependency stack, set up and smoke-tested the environment, scaffolded the
> harness, and dry-ran the multi-turn rollout loop against a **real MCP server** with a stub
> model and a verifiable reward. **`pytest`: 36 passed.** Training and eval are designed and
> handed off — to be run later when a GPU + budget are available. See
> [`docs/SUMMARY.md`](docs/SUMMARY.md) for the full handoff.

## Quickstart (what runs today — free, no GPU)

```bash
uv sync --extra dev                         # create the venv + install the tiny harness deps
uv run pytest                               # 36 passed
uv run python scripts/dry_run_inprocess.py  # rollout loop (in-process) + dummy & composite reward
uv run python scripts/dry_run_mcp.py        # rollout loop over the REAL MCP stdio protocol
uv run python scripts/run_eval.py           # harness self-eval (3/3 scenarios PASS)
uv run python scripts/train_grpo.py         # prints the GPU training PLAN, then exits (does NOT train)
```

---

## Why this exists

The [Model Context Protocol (MCP)](https://modelcontextprotocol.io) is becoming the
standard way to give AI agents tools. But today only large **closed** models (GPT,
Claude, Gemini) use MCP tools reliably across multiple turns. Small **open-weight**
models are inconsistent — they don't know how to "use the toolbox" well.

That's a real problem for anyone who needs tool-using agents to run **locally / on-prem**
for cost or data-sovereignty reasons. The motivating case here is **sensitive data
migration** — e.g. a company migrating into **Dynamics 365 (D365)** whose data can't
leave the premises and so can't be sent to a closed API.

## What we're building

Take a small open-weight model (~3–4B, e.g. `Qwen2.5-3B-Instruct` or `Qwen3-4B`) that
already has basic function-calling, and use **reinforcement learning** to make it an
expert at reliable multi-turn MCP tool-calling **for data-migration workflows** —
ideally approaching parity with big closed models on tool-use tasks. The design is
**tailorable per client/use case** (D365 first, others later). Then open-source the
result.

Inspired by [Osmosis-MCP-4B](https://huggingface.co/Osmosis), but deliberately
**simpler**.

### Domain: data migration (D365 first)

The verifiable tool-use tasks are framed around data migration. D365 migrations
typically run through the **Data Management Framework (DMF)** and **data entities**:
mapping legacy source fields to target entities, transforming/deduplicating records,
loading them, and validating the result. This domain is a natural fit for **verifiable
rewards** — outcomes like "record counts match", "field mapping is correct", and
"validation passes" can be checked programmatically. The harness is kept general enough
to retarget to other clients and migration scenarios.

## The approach (in plain terms)

| Term | What it means here |
|------|--------------------|
| **RLVR** — RL with Verifiable Rewards | We only pick tasks whose final answer is *checkable* (math, or "use the weather tool then decide what to wear"), so reward can be computed automatically — no human labelling. |
| **GRPO** — Group Relative Policy Optimization | The RL algorithm. Sample K answers per prompt, score each, learn from how each scores *relative to the group*. No separate value/critic model → simpler than PPO. |
| **Multi-turn rollout loop** | model generates → emits a tool call → we execute it against a **real MCP server** → feed the result back → repeat until a final answer → score the whole trajectory. This is the core engineering. |
| **Composite reward** | outcome correctness + format reward (valid, parseable tool calls) + tool-selection correctness + a length/step penalty (to prevent *reward hacking* — the model gaming the score without doing the task). |
| **LoRA** — Low-Rank Adaptation | Parameter-efficient fine-tuning so the whole thing trains on a single GPU. |

Full beginner explanations live in [`docs/learn/`](docs/learn/) — each concept is
explained *before* the code that uses it.

## Planned stack

- **Base model:** Hugging Face Hub (~3–4B, function-calling capable)
- **RL trainer:** [TRL `GRPOTrainer`](https://huggingface.co/docs/trl) or [Unsloth](https://github.com/unslothai/unsloth) (single-GPU friendly; lighter than VeRL)
- **Rollout / inference:** [vLLM](https://github.com/vllm-project/vllm) (or SGLang)
- **MCP plumbing:** official [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) / FastMCP as the client to real MCP servers
- **RL environments:** evaluating the [`verifiers`](https://github.com/willccbb/verifiers) library for multi-turn tool-use envs
- **Tracking:** Weights & Biases · **Release:** HF Hub
- **Eval:** GSM8K (verifiable math) + a tool-use benchmark (BFCL or τ-bench)

## Phased plan

This milestone covers **phases 0–2** (research, environment, scaffolding, rewards).
Phases 3–4 are **designed and handed off**, not run — no training, no spend, this run.

0. **Research + environment** — detect hardware; research the methodology and the exact
   compatible dependency matrix; pin & install the stack; smoke-test imports/init.
1. **Env harness + dummy reward** — prove the multi-turn rollout loop runs end-to-end
   against a (real or mock) MCP server, using a stub/tiny model or mocked generation.
2. **Real composite reward** — implement and unit-test each reward component.
3. **Training** *(handoff only — do not run yet)* — wire up GRPO + LoRA; run later when
   GPU + budget exist.
4. **Eval** *(handoff only)* — run the eval harness and record results later.

Each in-scope phase is built *and validated*, scaled to the detected hardware, with
real command output as proof before moving on.

## Repo layout

```
curate-mcp/
├── README.md            ← you are here
├── CLAUDE.md            ← guidance for the Claude Code agent
├── pyproject.toml       ← harness deps (mcp, pytest) · uv.lock pins them
├── requirements-train.txt   ← PINNED training matrix for a later Linux+GPU box (not installed)
├── openspec/            ← spec-driven development: specs + change proposals
├── docs/
│   ├── learn/           ← beginner lessons (one concept per file, before its code)
│   ├── research/        ← 16 synthesized, cited notes from the research fan-out (+ 00-overview)
│   ├── DECISIONS.md     ← every autonomous decision + assumption, with rationale
│   └── SUMMARY.md       ← what was researched, env chosen, what runs, exact next steps
├── src/curate_mcp/      ← rollout loop, policy, tool executor, MCP client+server, rewards, tasks
├── scripts/             ← dry-runs (in-process + MCP), eval, and the guarded GRPO train skeleton
└── tests/               ← TDD: 36 tests (tools, rollout, scenarios, rewards, real-MCP integration)
```

## Hardware & cost

Built to run cheaply. **This milestone spends nothing and does not train** — it proves
the wiring with a mock MCP server, a stub/tiny model, and a tiny data slice. Real
training scales down to the smallest viable model and few steps when the time comes —
enough to **prove the pipeline works**, not to chase a state-of-the-art model. See
[`docs/DECISIONS.md`](docs/DECISIONS.md) for the chosen hardware tier, the pinned
dependency matrix, and cost notes.

## Workflow

This project is developed spec-first via **[OpenSpec](https://github.com/Fission-AI/OpenSpec)**
and the **[Superpowers](https://github.com/obra/superpowers)** skills framework (TDD,
written plans, verification-before-completion). See [`CLAUDE.md`](CLAUDE.md) for the
conventions the agent follows.

## License

TBD (intended: permissive open-source, so the trained model and harness can be freely reused).

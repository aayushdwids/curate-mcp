# CLAUDE.md

Guidance for Claude Code (and any AI agent) working in this repo.

## What this project is

`curate-mcp` trains a small (~3–4B) open-weight model to be reliable at **multi-turn
MCP tool use for data migration** via reinforcement learning (RLVR + GRPO + LoRA), on a
single GPU. Lead use case: **Dynamics 365 (D365) data migration**, with the design kept
general enough to retarget to other clients/scenarios. It is also a **from-scratch
learning project** for an owner with no prior RL/model-training background. Read
[README.md](README.md) for the full overview.

Two goals run in parallel and both matter:
1. **Build & validate the pipeline** end-to-end (see scope constraint below).
2. **Teach** — every concept/acronym gets a beginner explanation in `docs/learn/`
   *before* the code that uses it.

## Current scope — research + environment + scaffolding ONLY (NO training, NO spend)

The current milestone does **not** train and spends **no** money:

- **NO training.** Do not launch training runs. Do not download large model weights
  unless trivially small and needed for a smoke test — otherwise mock/stub.
- **NO money / NO paid API calls.** No teacher-model generation, no hosted inference.
- **Primary deliverable = getting the ENVIRONMENT RIGHT.** The
  vLLM/TRL/Unsloth/PyTorch/CUDA/transformers/peft matrix is fragile — research and pin
  a known-good, mutually-compatible version set, install it, and prove it
  imports/initializes.
- Do heavy **research** (fan out subagents — see workflow), capture it in
  `docs/research/`, scaffold the harness, and **dry-run** the rollout loop against a
  real-or-mock MCP server with a dummy reward and a stub/tiny model.
- **Stop before "actually train."** Design phases 3–4 and hand them off in
  `docs/SUMMARY.md` with exact commands to run later, when GPU + budget exist.

## Operating mode (autonomous)

This repo is worked on in **autonomous mode**:

- **Do not ask for confirmation.** Make decisions yourself with sensible defaults and
  keep going until the work is built *and* verified end-to-end.
- **Log every decision and assumption** in `docs/DECISIONS.md` (what, why, alternatives
  considered). This file is the substitute for asking the user.
- **Auto-detect the environment** (OS, GPU, VRAM, CUDA, Python, RAM, disk) rather than
  asking. Pick a hardware tier and record it. No usable GPU → fall back to a CPU /
  tiny-model smoke-test config so everything still runs.
- **Never stall on a blocker.** Fall back to a smaller smoke-test version and document
  it; that is always preferable to stopping.
- **Prefer the cheapest path that still exercises the full pipeline** — smallest viable
  model, tiny dataset slice, few steps, short context, small group size K. Prove it
  works; don't chase SOTA.

## Workflow conventions

### OpenSpec (spec-first)
- Drive work through OpenSpec. Author specs + a change proposal (proposal, spec deltas,
  tasks) **before** implementing, then implement every task and **archive** the change
  when done.
- Read the OpenSpec-generated instructions/`AGENTS.md` and follow them.
- Don't just write specs and stop — build and run what the specs describe.

### Superpowers skills (use them, autonomously)
- `superpowers:dispatching-parallel-agents` — fan out 10–20+ parallel subagents for the
  research phase (one focused question each), then synthesize into `docs/research/`.
- `superpowers:writing-plans` / `executing-plans` — phase the work.
- `superpowers:test-driven-development` — tests before implementation.
- `superpowers:verification-before-completion` — **no "looks done" claims without real
  command output.** Evidence before assertions, always.
- `superpowers:systematic-debugging` — for any failure, before proposing a fix.
- Where a skill would normally pause to confirm intent (e.g. brainstorming), make the
  call yourself, document it in `docs/DECISIONS.md`, and continue.

## Phases — do 0–2 now; STOP before 3

0. **Research + environment** — detect hardware; fan out research subagents on the
   methodology, the exact compatible dependency matrix, MCP plumbing, base-model
   choice, `verifiers` fit, eval options, and the D365 data-migration domain; pin &
   install the stack; smoke-test imports/init. Write `docs/research/` + `DECISIONS.md`.
1. **Env harness + dummy reward** — multi-turn rollout loop runs end-to-end vs a real
   or mock MCP server, using a stub/tiny model or mocked generation. Prove the wiring.
2. **Real composite reward** — each reward component implemented + unit-tested (no
   training).
3. **Training** *(HANDOFF ONLY — do not run)* — GRPO + LoRA; document exact commands.
4. **Eval** *(HANDOFF ONLY)* — document exact commands.

Verify each in-scope phase with real output before starting the next.

## Tech stack (confirm/swap during research, document the choice + pinned versions in DECISIONS.md)

- Base model: Hugging Face Hub (~3–4B, function-calling capable, e.g. Qwen2.5-3B-Instruct / Qwen3-4B)
- RL trainer *(later)*: TRL `GRPOTrainer` or Unsloth (single-GPU friendly; not VeRL)
- Rollout/inference: vLLM (or SGLang)
- MCP: official MCP Python SDK / FastMCP (client to real MCP servers)
- RL envs: evaluate the `verifiers` library before hand-rolling
- Tracking *(later)*: Weights & Biases · Release: HF Hub
- Eval *(later)*: GSM8K + a tool-use benchmark (BFCL or τ-bench)
- Data: verifiable multi-tool **migration** task prompts (D365-flavored first); synthetic
  generation with a teacher model is **later** (no paid calls now)

## Conventions

- **Language:** Python. Keep modules small and readable; match surrounding style.
- **Source under** `src/curate_mcp/`, **tests under** `tests/`.
- **Secrets** (HF token, W&B key) come from environment variables — never commit them.
  Use a `.env` (gitignored) and document required vars.
- **Reproducibility:** set and record seeds; pin dependency versions.
- **Teaching docs** in `docs/learn/` stay in lock-step with the phase that introduces
  the concept.

## Definition of done (this milestone)

A scaffolded, working repo with: the non-training OpenSpec change implemented and
archived; a pinned, installed, smoke-tested environment; research synthesized in
`docs/research/`; the rollout loop dry-running vs a real-or-mock MCP server with a dummy
reward; reward components unit-tested; teaching docs written; each in-scope phase
verified with real output; and `docs/SUMMARY.md` describing what was researched, the env
chosen and why, what runs today, the decisions/assumptions made, and the exact commands
to run training + eval later (when GPU + budget exist). **No training was run and no
money was spent.**

## Environment notes

- OS: Windows. Two shells available — **PowerShell** (primary) and a **Bash** tool;
  use the right syntax for each. Prefer cross-platform Python over shell-specific
  scripts where practical.
- GPU/CUDA availability is **not** guaranteed — detect it; degrade gracefully to CPU
  smoke tests.

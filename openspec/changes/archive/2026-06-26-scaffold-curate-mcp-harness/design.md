## Context

`curate-mcp` will RL-train a 3-4B open model to be a reliable multi-turn MCP tool-caller
for data migration (RLVR + GRPO + LoRA). This change builds the **non-training** foundation
and dry-run-validates it. Hard constraints this milestone: **no training, no paid calls, no
spend**; the local dev box has **no NVIDIA GPU** and **~6 GB free disk**, and **vLLM is
Linux-only**. Full background and the 16-note research synthesis live in
[`docs/research/`](../../../docs/research/00-overview.md); every decision is logged in
[`docs/DECISIONS.md`](../../../docs/DECISIONS.md).

## Goals / Non-Goals

**Goals:**
- A readable, **teachable** multi-turn rollout loop that runs end-to-end against a mock MCP
  server with a stub model and a dummy reward (Phase 1).
- A verifiable composite reward, each component unit-tested, shaped to TRL's API (Phase 2).
- A rigorously pinned, reproducible dependency story: tiny local harness installed +
  smoke-tested; heavy train matrix pinned for a later GPU box.
- A clean handoff: exact later-run commands, costs, and risks.

**Non-Goals:**
- Any training, fine-tuning, model weight download, GPU use, or spend (Phases 3-4 are
  designed, not executed).
- A production-grade migration tool or a real D365 connector (the env is a deterministic mock).
- Adopting a heavy RL framework now (`verifiers`/TRL `environment_factory` are documented
  bridges for later, not dependencies now).

## Decisions

- **Two-tier dependencies (D4/D11/D13):** local harness = `mcp` + `pytest` only (installs on
  a low-disk no-GPU box; vLLM/torch/TRL can't and shouldn't install here). Train matrix lives
  in `requirements-train.txt` for a Linux+GPU box. Authoritative install order: **vLLM first**
  (it dictates torch) or **Unsloth** (bundles a known-good stack).
- **Hand-roll the harness, bridge later (D10):** define two narrow interfaces —
  `Policy` (observation → action) and `ToolExecutor` (`list_tools`/`call_tool`). The rollout
  loop depends only on these. This keeps the teaching core visible and dependency-free, and
  lets us later swap in a vLLM/HF policy and a `verifiers`/TRL environment without touching
  loop logic.
- **Single source of truth for tool logic:** migration tools are plain Python functions over
  `MigrationEnv`. The **in-process executor** calls them directly (fast, deterministic tests);
  the **FastMCP mock server** registers the *same* functions (real protocol path). No
  duplicated logic. Grading reads the final `MigrationEnv` (oracle) for the in-process path and
  is mirrored by `validate_load`/`get_record_counts` tool results on the MCP path.
- **Stub policy now (D2):** a deterministic policy replays a per-scenario scripted action list
  (correct or intentionally-wrong) so the loop and rewards are exercised with zero model/GPU.
  The interface matches what a real decoded-model policy will implement.
- **Reward shaped to TRL (D14/16):** components are pure functions of a `Trajectory` (+ its
  scenario); a thin adapter exposes `f(prompts, completions, **kwargs) -> list[float]` so the
  identical logic drops into `GRPOTrainer` later. Start outcome+format, enrich to
  selection+length.
- **Safety/determinism:** transforms are a fixed named enum (`identity`, `upper`, `concat_space`,
  `e164_phone`, `iso_date`, …), not arbitrary `eval`, so rewards are deterministic and the mock
  is safe.
- **Async + Windows:** the MCP path is async (anyio); tests of the loop use the in-process
  executor to avoid Windows asyncio-subprocess fragility, while a dedicated dry-run script
  exercises the real stdio MCP path (setting the Proactor event-loop policy if needed).

### Target module layout (`src/curate_mcp/`)
`types.py` (Trajectory/ToolCall/…); `migration_env.py` (env + fixtures + reset);
`migration_tools.py` (tool fns + JSON schemas + named transforms); `tool_executor.py`
(Protocol + in-process impl); `mcp_server.py` (FastMCP wraps the tools);
`mcp_client.py` (MCP-backed executor); `policy.py` (Protocol + stub); `rollout.py` (the loop);
`rewards.py` (components + composite + TRL adapter); `tasks.py` (scenarios + gold + checks);
`config.py` (seed/defaults). Plus `scripts/dry_run_*.py` and `tests/`.

## Risks / Trade-offs

- **Windows MCP stdio subprocess fragility** → keep the in-process executor as the test path;
  isolate the real-MCP path to a dry-run script; set Proactor loop policy.
- **Mock ≠ real D365** → tools/outcomes deliberately mirror DMF concepts (staging → validate →
  target; count/null/unique/FK checks) and stay fixture-retargetable; real connector is future work.
- **Reward hacking even in the mock** → server-side ordering gates + length penalty + edit-distance
  selection reward; KL anchor noted for the training phase.
- **Dependency drift in the pinned matrix** → pins are "verify on box"; the durable guidance is the
  install *procedure* (vLLM-first / Unsloth) and a 5-step smoke check.
- **Cold-start zero reward in later training** → documented mitigations (Easy-tier curriculum, tiny
  SFT warm-start, K≥8) in the handoff.

## Migration Plan

Additive only — a new scaffold in an essentially empty repo. No rollback concerns. The change is
implemented for Phases 0-2 and archived; Phases 3-4 remain documented handoffs to execute later on a
GPU box.

## Open Questions

- Exact later-stage trainer (TRL direct vs Unsloth) — decided at install time on the GPU box.
- Whether to bridge to `verifiers.MCPEnv` or TRL `environment_factory` for the scaled rollout —
  both are kept open by the `ToolExecutor`/`Policy` seam.
- Partial-credit vs strict-binary outcome reward — ablate during training, not now.

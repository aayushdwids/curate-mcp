## Why

Small open-weight LLMs are unreliable at multi-turn MCP tool use, which blocks local /
on-prem agents for sensitive workflows like data migration. To RL-train a 3-4B model to
fix this (RLVR + GRPO + LoRA), we first need the **non-training scaffolding** proven
end-to-end: a multi-turn rollout loop, a mock MCP migration environment, and a verifiable
composite reward — plus a rigorously pinned, reproducible dependency stack for the later
GPU training run. This change builds and *dry-run-validates* that scaffolding now, with
**no training and no spend**, so the expensive GPU phase later is a low-risk "press play".

## What Changes

- **Research + environment (Phase 0):** detect hardware; pin a known-good train matrix
  (`requirements-train.txt`) for a later Linux+GPU box; install a tiny local harness
  (`mcp`, `pytest`) via `uv` and smoke-test it. Research synthesized into `docs/research/`.
- **Rollout harness (Phase 1):** a multi-turn `generate → tool-call → execute → feed-back
  → repeat → score` loop, with pluggable `Policy` (a deterministic **stub** model now;
  vLLM/HF later) and `ToolExecutor` (an **in-process** shim for fast tests + an **MCP
  client** for the real protocol path) interfaces, producing a `Trajectory`.
- **Mock migration MCP tooling (Phase 1):** an in-memory `MigrationEnv` + a FastMCP
  **mock server** exposing data-migration tools (list/schema/profile/map/validate/
  transform/dedupe/load/validate-load/counts), retargetable via fixtures; a verified
  dry-run of the loop against this server.
- **Verifiable composite reward (Phase 2):** `outcome` (binary, RLVR) + `format` +
  `tool-selection` + `length/step penalty`, each unit-tested, composed with weights and
  shaped to TRL's `reward_funcs(...) -> list[float]` signature for later drop-in.
- **Training + eval handoff (Phase 3-4, DESIGNED NOT RUN):** a documented GRPO+LoRA
  training design and eval plan (GSM8K + BFCL + custom MCP set) with exact "when you have
  a GPU + budget, run these" commands. **No training executes this milestone.**
- Teaching docs in `docs/learn/`; decisions logged in `docs/DECISIONS.md`; `SUMMARY.md` handoff.

In-scope NOW (built + verified): everything in Phases 0-2. **Handoff only** (designed,
not executed): all training and eval (Phases 3-4).

## Capabilities

### New Capabilities
- `rollout-harness`: the multi-turn tool-use rollout loop, the `Policy` and `ToolExecutor`
  abstractions, and the `Trajectory` it produces.
- `mcp-tooling`: the MCP client wrapper, the mock migration MCP server, the in-memory
  `MigrationEnv`, and the migration tool set + schemas + task scenarios.
- `verifiable-reward`: the composite verifiable reward (outcome / format / tool-selection /
  length) over a trajectory, scored programmatically with no LLM judge.
- `training-handoff`: the pinned reproducible dependency matrix and the designed (not-run)
  GRPO+LoRA training + evaluation pipeline, with exact run instructions and cost notes.

### Modified Capabilities
<!-- None — this is the first change; no existing specs. -->

## Impact

- **New code:** `src/curate_mcp/` (rollout loop, policy, tool executor, mcp client, mock
  server, migration env + tools, rewards, tasks, config); `tests/`; `scripts/` (dry-run).
- **New deps (local, tiny):** `mcp`, `pytest`, `pytest-asyncio` via `uv` (installed +
  smoke-tested). **Pinned-but-not-installed:** the train matrix in `requirements-train.txt`.
- **Docs:** `docs/research/`, `docs/learn/`, `docs/DECISIONS.md`, `docs/SUMMARY.md`.
- **No impact** on any external system; no network calls beyond local stdio MCP; no secrets
  required for the in-scope work; no GPU; no spend.

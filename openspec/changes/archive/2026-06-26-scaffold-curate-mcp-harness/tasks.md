## 1. Phase 0 — Research + environment (DONE in this milestone)

- [x] 1.1 Detect hardware/OS/GPU/disk; record the tier in `docs/DECISIONS.md`
- [x] 1.2 Run the 16-agent research fan-out; write cited notes to `docs/research/` + synthesis `00-overview.md`
- [x] 1.3 Pin the train matrix in `requirements-train.txt` (vLLM-first / Unsloth procedure + fallback)
- [x] 1.4 Create the local `uv` venv (Python 3.12) with harness deps; export `uv.lock` / `requirements-harness.txt`
- [x] 1.5 Smoke-test harness imports (`mcp`, FastMCP, `ClientSession`, pytest) — real command output

## 2. Phase 1 — Rollout harness + mock MCP env (TDD, non-training)

- [x] 2.1 Define core types (`Trajectory`, `ToolCall`, `ToolResult`, `Action`, `Task`) in `types.py`
- [x] 2.2 Implement `MigrationEnv` + seeded fixtures + `reset()` (tests first)
- [x] 2.3 Implement migration tools + JSON-arg schemas + named transforms + ordering gates (tests first)
- [x] 2.4 Implement `ToolExecutor` Protocol + in-process executor (tests first)
- [x] 2.5 Implement `Policy` Protocol + deterministic stub policy (tests first)
- [x] 2.6 Implement the multi-turn `run_rollout` loop incl. `max_turns` truncation (tests first)
- [x] 2.7 Implement the FastMCP mock server registering the shared tools (`python -m curate_mcp.mcp_server`)
- [x] 2.8 Implement the MCP-backed executor (`mcp_client.py`)
- [x] 2.9 Dry-run script: run the loop with the in-process executor (dummy reward) — real output
- [x] 2.10 Dry-run script: run the loop over the **real MCP** stdio server — real output proving the protocol path

## 3. Phase 2 — Verifiable composite reward (TDD, non-training)

- [x] 3.1 Outcome reward via scenario `check(env)` (tests first)
- [x] 3.2 Format reward = fraction of schema-valid tool calls (tests first)
- [x] 3.3 Tool-selection reward = normalized edit distance vs gold sequence (tests first)
- [x] 3.4 Length/step penalty over a budget (tests first)
- [x] 3.5 Composite reward with weights + per-component breakdown (tests first)
- [x] 3.6 TRL-signature adapter `f(prompts, completions, **kwargs) -> list[float]` (tests first)
- [x] 3.7 Full `pytest` suite green — real command output

## 4. Teaching docs (lock-step with the phases)

- [x] 4.1 `docs/learn/` lessons: MCP, RLVR, GRPO-vs-PPO, multi-turn rollouts, composite reward, LoRA/QLoRA
- [x] 4.2 Cross-link lessons from README and the code modules they explain

## 5. Handoff documentation (Phases 3-4 DESIGNED, NOT RUN)

- [x] 5.1 `docs/SUMMARY.md`: what was researched/built/verified, env chosen, what runs today
- [x] 5.2 HANDOFF — training: exact GRPO+LoRA run commands, cheapest-viable config, expected cost (NOT run)
- [x] 5.3 HANDOFF — eval: GSM8K + BFCL + custom MCP set commands; τ-bench deferred (NOT run)
- [x] 5.4 HANDOFF — write `scripts/train_grpo.py` skeleton (guarded so it cannot run without the GPU stack)

## 6. Close-out

- [x] 6.1 `openspec validate scaffold-curate-mcp-harness --strict` passes
- [x] 6.2 Mark Phase 0-2 + docs tasks complete; archive the change (handoff tasks remain documented)

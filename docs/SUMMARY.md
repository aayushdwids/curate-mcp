# curate-mcp — Milestone Summary & Handoff

**Milestone:** research + environment + scaffolding + dry-run validation. **No training,
no paid API calls, no money spent.** Built and verified Phases 0-2; Phases 3 (training)
and 4 (eval) are *designed and handed off*. Date: 2026-06-26.

---

## 1. What was researched

A 16-agent parallel research fan-out produced cited deep-dives in
[`docs/research/`](research/00-overview.md) (start with the
[synthesis & index](research/00-overview.md)). Topics: GRPO vs PPO, RLVR & reward design,
LoRA/QLoRA, multi-turn rollouts, Osmosis-MCP-4B, the torch/CUDA/vLLM + TRL/transformers
dependency matrix, Unsloth, the `verifiers` library, MCP plumbing, base-model choice, eval
benchmarks, the D365 migration domain, mock-task design, VRAM/cost. Every cross-cutting
conclusion is logged with rationale + rejected alternatives in
[`docs/DECISIONS.md`](DECISIONS.md).

## 2. Environment chosen (and why)

**Detected box:** Windows 11, Intel Core Ultra 7 (no NVIDIA GPU), ~15 GB RAM, **~6 GB free
disk**. `uv`, `git`, `openspec` present. → Tier: **mock/stub everything locally**.

**Two-tier dependency strategy** (D4/D11/D13):
- **Local harness (installed + smoke-tested):** `mcp` 1.28 + `pytest` via `uv`, Python 3.12.
  Reproducible via [`uv.lock`](../uv.lock) / [`requirements-harness.txt`](../requirements-harness.txt).
  This is all the dry-run needs.
- **Training/inference matrix (PINNED, not installed):**
  [`requirements-train.txt`](../requirements-train.txt) — for a later **Linux + NVIDIA** box
  (vLLM is Linux-only). Primary pins: `vllm==0.22.1` (install first; it dictates torch),
  `trl==1.7.0`, `transformers==5.10.4`, `peft==0.19.1`, `accelerate==1.14.0`,
  `datasets==5.0.0`, QLoRA via `bitsandbytes`. Two install paths: **Unsloth** (recommended;
  bundles a known-good stack, ~80% less VRAM) or **TRL-direct** (vLLM→TRL order). Pins are
  "verify on the box".

**Base model:** `Qwen/Qwen3-4B` (Apache-2.0). *Qwen2.5-3B-Instruct rejected — non-commercial
license.* Fallback `Phi-4-mini-instruct` (MIT). **Trainer:** TRL `GRPOTrainer` (or Unsloth).
**Eval:** GSM8K + BFCL + custom MCP set (τ-bench deferred — needs a paid judge).

## 3. What runs today (verified, free, no GPU)

```bash
uv sync --extra dev                         # create venv + install harness deps
uv run pytest                               # 36 passed
uv run python scripts/dry_run_inprocess.py  # rollout loop (in-process) + dummy & composite reward
uv run python scripts/dry_run_mcp.py        # rollout loop over the REAL MCP stdio protocol
uv run python scripts/run_eval.py           # harness self-eval: 3/3 scenarios PASS
uv run python scripts/train_grpo.py         # prints the training PLAN, then exits (does NOT train)
```

Verified output (this milestone):
- **`pytest`: 36 passed** (env+tools, rollout loop, policies, scenarios, all reward
  components, and a **real MCP stdio** integration test — not skipped).
- **MCP dry-run:** client connected, discovered all 10 migration tools, ran the 7-step
  gold rollout over the protocol, `validate_load` passed → **OUTCOME PASS**.
- **Composite reward** on a correct trajectory: `{outcome 1.0, format 1.0, selection 1.0,
  length 0.0, total 1.8}`.

## 4. Architecture (what was built)

`src/curate_mcp/` — small, teachable modules behind two narrow seams (`Policy`,
`ToolExecutor`) so the loop is independent of model/transport:

| Module | Role |
|---|---|
| `types.py` | `Trajectory`, `ToolCall`/`ToolResult`, `Action`, `Task`, `ToolSpec` |
| `migration_env.py` | in-memory `MigrationEnv` + seeded fixtures + `reset()` |
| `migration_tools.py` | the 10 migration tools (single source of truth) + JSON schemas + named transforms + ordering gates |
| `tool_executor.py` | `ToolExecutor` seam + `InProcessToolExecutor` |
| `mcp_server.py` / `mcp_client.py` | FastMCP mock server + MCP-backed executor (real protocol) |
| `policy.py` | `Policy` seam + `ScriptedPolicy` / `CallbackPolicy` (stub/gold; a model plugs in later) |
| `rollout.py` | **the multi-turn rollout loop** (the core engineering) |
| `rewards.py` | composite reward (outcome/format/selection/length) + TRL-shaped adapter |
| `tasks.py` | 3 verifiable scenarios (straight-copy, dedupe, rename/cast) + gold policies |
| `config.py` | seeds + the cheapest-viable (handoff) training hyperparameters |

Spec-first via OpenSpec: change `scaffold-curate-mcp-harness` (proposal/design/specs/tasks,
validated). Teaching lessons in [`docs/learn/`](learn/).

## 5. HANDOFF — when you have a GPU + budget

**Cheapest viable proof-of-pipeline** (~$1.50 on a spot RTX 4090; fits 24 GB via QLoRA):

1. **Provision** a Linux + NVIDIA GPU box (RTX 4090 / A100-40GB; cc ≥ 7.5). Free option:
   Kaggle T4×2 for tiny smoke runs.
2. **Install** the train matrix — *verify versions on the box*:
   ```bash
   # recommended: Unsloth (bundles a tested stack, lowest VRAM)
   pip install "unsloth[cu121]"        # match your CUDA
   # OR TRL-direct (install vLLM FIRST so it dictates torch):
   pip install vllm==0.22.1
   pip install trl==1.7.0 transformers==5.10.4 peft==0.19.1 accelerate==1.14.0 datasets==5.0.0 bitsandbytes
   python -c "import torch,vllm,trl,transformers,peft; print('stack ok')"
   ```
3. **Wire the multi-turn seam** in [`scripts/train_grpo.py`](../scripts/train_grpo.py): connect
   our `run_rollout` + MCP client to TRL's `environment_factory`/`rollout_func` (experimental),
   feeding produced trajectories to `curate_mcp.rewards` (the reward already matches TRL's API).
   See [research 16](research/16-trl-grpo-usage.md) + [04](research/04-multiturn-rollouts.md), or
   adopt [`verifiers.MCPEnv`](research/09-verifiers-library.md).
4. **Tiny run** (proof): `python scripts/train_grpo.py --yes-train-on-gpu` (K=4, ~200 steps,
   `WANDB_MODE=offline` to avoid an account). Calibrate `vllm_gpu_memory_utilization` /
   `max_completion_length` from `nvidia-smi` in the first ~10 steps.
5. **Eval:** `python scripts/run_eval.py` (harness self-eval) +
   `lm_eval --tasks gsm8k_cot` + `bfcl evaluate` + the held-out MCP set.
6. **Scale up** only after green: more scenarios/fixtures + curriculum (Easy→Hard), K≥8,
   longer context, turn on KL `beta` (~0.001-0.04) if reward-hacking appears, then push the
   LoRA adapter to HF Hub.

## 6. Where you will hit cost/memory/risk limits (stay cheap)

- **Multi-turn GRPO is unstable** (open research problem) — start `*-Instruct`, Easy-tier,
  terminal reward, K≥8. **Cold-start zero reward** may need a 1-2 trajectory SFT warm-start.
- **VRAM:** multi-turn trajectories want 1024-2048 tokens → use A100-40GB or a 4090 at reduced
  K; gradient checkpointing mandatory; QLoRA is the lever.
- **Dependency drift:** the pinned matrix is "verify on box"; prefer Unsloth or vLLM-first.
- **Keep spend tiny:** spot GPUs, `WANDB_MODE=offline`, free Kaggle for smoke, the mock env
  (no real D365) until the pipeline is proven. τ-bench stays deferred (paid judge).

## 7. Status

| Phase | State |
|---|---|
| 0 — Research + environment | ✅ done + verified |
| 1 — Rollout harness + mock MCP (dummy reward) | ✅ done + verified (incl. real MCP) |
| 2 — Composite verifiable reward | ✅ done + unit-tested |
| 3 — Training (GRPO + LoRA) | 📝 designed, **not run** (handoff above) |
| 4 — Eval | 📝 designed, **not run** (plan above) |

# Research Synthesis & Index

Synthesis of the 16-agent research fan-out (2026-06-26). Each linked note is a
self-contained, cited deep-dive; this file reconciles the cross-cutting conclusions and
the decisions they drive (logged in [`../DECISIONS.md`](../DECISIONS.md)).

> **Caveat on sources:** the per-topic notes were produced by parallel research
> subagents reading the live web as of June 2026. Version numbers and a few citations
> should be **re-verified at install time** — the ML dependency matrix shifts weekly. We
> flag the load-bearing uncertainties below.

## The big picture (what we're building)

RL-train a small (~3-4B) open-weight LLM to be a reliable **multi-turn MCP tool-caller**
for **data-migration** workflows, using **RLVR + GRPO + LoRA** on a single GPU, then
open-source it. The core engineering is the **multi-turn rollout loop**: the model
generates → emits a tool call → we execute it against an MCP server → feed the result
back → repeat → score the whole trajectory with a **composite verifiable reward**.

## Index of research notes

| # | Note | One-line takeaway |
|---|------|-------------------|
| 01 | [GRPO vs PPO](01-grpo-vs-ppo.md) | GRPO drops PPO's critic; group-normalized advantages; 2 models in VRAM not 4. |
| 02 | [RLVR & reward design](02-rlvr-reward-design.md) | Verifiable checks replace a reward model; compose outcome+format+selection+length; watch reward hacking. |
| 03 | [LoRA / PEFT](03-lora-peft.md) | Low-rank adapters; QLoRA ~4-6 GB for 3-4B; `peft_config` into GRPOTrainer; QLoRA base ≠ vLLM LoRA (merge first). |
| 04 | [Multi-turn rollouts](04-multiturn-rollouts.md) | Loss-mask everything but assistant tokens (TITO); terminal reward more stable than dense. |
| 05 | [Osmosis-MCP-4B](05-osmosis-mcp-4b.md) | Qwen3-4B + (Dr.)GRPO + VeRL/SGLang; reward & data undocumented → we publish ours and simplify. |
| 06 | [torch/CUDA/vLLM](06-deps-torch-vllm.md) | **vLLM is Linux+NVIDIA only**; cc ≥ 7.5; install vLLM first (it dictates torch). |
| 07 | [TRL/transformers/peft](07-deps-trl-transformers.md) | TRL 1.7.0 + transformers 5.10.x + peft 0.19.1 + vllm 0.22.1; colocate mode for 1 GPU. |
| 08 | [Unsloth](08-unsloth.md) | Same reward API as TRL, ~80% less VRAM, bundles a known-good stack → eases the matrix. |
| 09 | [verifiers library](09-verifiers-library.md) | Has native `MCPEnv` (experimental); env layer decoupled from trainer → adopt later, hand-roll now. |
| 10 | [MCP plumbing](10-mcp-plumbing.md) | `mcp` 1.28; FastMCP server via `@mcp.tool`; client via `stdio_client`+`ClientSession`. |
| 11 | [Base model](11-base-model.md) | **Qwen3-4B (Apache-2.0)**; Qwen2.5-3B disqualified (non-commercial license). |
| 12 | [Eval benchmarks](12-eval-benchmarks.md) | GSM8K + **BFCL** (free) + custom MCP set; **skip τ-bench** (needs a paid judge). |
| 13 | [D365 migration domain](13-d365-migration-domain.md) | DMF → data entities → staging → validate → target; outcomes are API-checkable (counts, errors, status). |
| 14 | [Migration task design](14-migration-task-design.md) | 10 mock MCP tools + 5 verifiable scenarios + 3-part reward; the build blueprint. |
| 15 | [VRAM / cost](15-vram-cost-sizing.md) | QLoRA 3-4B GRPO fits a 24 GB 4090; proof run < $1.50 on a spot 4090; Kaggle T4×2 free. |
| 16 | [TRL GRPOTrainer usage](16-trl-grpo-usage.md) | `reward_funcs(prompts, completions, **kwargs)->list[float]`; multi-turn via `environment_factory`. |

## Reconciled methodology (the cheapest pipeline that proves the idea)

1. **RLVR** — only use tasks whose outcome is programmatically checkable. For us: a mock
   migration whose end-state (`target` tables) is compared to a gold check. No reward
   model, no human labels. (01, 02, 13, 14)
2. **GRPO** — sample **K** completions per task, reward each, use the within-group
   z-scored reward as the advantage; KL to a frozen reference; **no critic**. Two models
   in VRAM (policy + reference) instead of PPO's four. Start K≈4-8. (01)
3. **Multi-turn rollout** — interleave generation with tool calls; **only train on
   assistant-generated tokens** (mask prompt + tool-result tokens; preserve token-in =
   token-out). Prefer a **terminal** trajectory reward over dense per-turn shaping (dense
   can hurt — arXiv 2604.02869). (04)
4. **Composite reward** — `outcome` (binary, the RLVR signal) + `format` (valid tool-call
   JSON) + `tool-selection` (sequence vs gold, edit distance) + `length/step penalty`.
   Start with outcome+format, enrich later. Guard against reward hacking with a KL anchor
   and structural gates. (02, 14)
5. **LoRA / QLoRA** — small adapters on attention+MLP; QLoRA (4-bit base) is the key VRAM
   lever that fits a 3-4B GRPO run on a 24 GB GPU. (03, 15)

## The dependency matrix (the crux) — reconciled

**Verified hard facts:** vLLM does **not** run on Windows; it is the most torch-sensitive
package, so **install vLLM first and let it pull torch** (never pin torch first); GRPO
tools/`environment_factory` need **transformers 5.x**, which in turn needs **vLLM ≥ 0.20**.

**Primary starting pins (Linux + NVIDIA, Python 3.11/3.12)** — see
[`../../requirements-train.txt`](../../requirements-train.txt):

| Package | Pin | Why |
|---|---|---|
| vllm | `0.22.1` | install first; ≥0.20 to pair with transformers 5.x |
| torch | *(vLLM-dictated)* | do not pin separately |
| trl | `1.7.0` | GRPOTrainer; multi-turn `environment_factory` |
| transformers | `5.10.4` | 5.x for GRPO tools; **avoid 5.1.0** |
| peft | `0.19.1` | ≥0.18 avoids a TRL compat shim |
| accelerate | `1.14.0` | — |
| datasets | `5.0.0` | — |
| bitsandbytes | latest | QLoRA 4-bit |

**Two ways to install** (both Linux/WSL2 + NVIDIA):
- **Unsloth** (recommended for a solo beginner) — bundles a tested stack, auto-detects
  CUDA, ~80% less VRAM, **identical reward API**. Sidesteps the matrix pain. (08)
- **TRL directly** — `vllm` → `trl/transformers/peft/...` in that order, then verify a
  5-step smoke run. (07, 16)

**Fallback if the cutting-edge stack is unstable:** the older `vllm==0.9.2` +
`torch==2.7.0+cu128` + `transformers<5` trio — but it needs a transformers-4.x-compatible
TRL; verify on the box. (06)

**Load-bearing uncertainties to re-verify:** exact patch versions (`vllm 0.22.1`,
`transformers 5.10.4`, `trl 1.7.0`) came from a subagent reading docs in June 2026 —
confirm against PyPI/GitHub at install time; the *procedure* (vLLM-first, or Unsloth) is
the durable guidance.

## Key build decisions that fell out of the research

- **Base model:** Qwen3-4B (Apache-2.0). Qwen2.5-3B-Instruct **rejected** — non-commercial
  license. Fallback Phi-4-mini (MIT). (11 → DECISIONS D8)
- **Trainer:** TRL `GRPOTrainer` as the documented API; **Unsloth** recommended to ease
  the matrix + fit a small GPU. Not VeRL. (07, 08, 16 → D9)
- **Env/reward layer:** **hand-roll** a tiny teachable rollout loop now (zero heavy deps,
  no GPU); bridge to `verifiers.MCPEnv` / TRL `environment_factory` at scale-up. (04, 09 → D10)
- **Eval:** GSM8K + BFCL + a small custom MCP eval set; **not** τ-bench (paid judge). (12 → D12)
- **Domain:** D365 migration runs through DMF/data-entities/staging/validation; many
  outcomes are API-checkable — a perfect fit for verifiable rewards, and our mock env
  mirrors this shape while staying retargetable. (13, 14 → D8/D14)

## Biggest risks carried forward (for the training phase)

1. **Multi-turn GRPO instability** is explicitly an open research problem (01, 04) —
   start from an `*-Instruct` model, Easy-tier tasks, terminal reward, K≥8.
2. **Cold-start zero reward** — if no rollout ever succeeds, GRPO has no signal; may need
   1-2 gold trajectories (tiny SFT warm-start) or a curriculum. (02, 14)
3. **VRAM calibration** — 3B GRPO peak has thin public benchmarks; calibrate
   `gpu_memory_utilization` / `max_completion_length` via `nvidia-smi` in the first steps. (15)
4. **Dependency drift** — re-verify the matrix on the box; prefer Unsloth or vLLM-first. (06, 07)
5. **MCP async vs trainer sync loop / Windows subprocess** — keep a direct in-process
   tool-executor shim alongside the MCP path (we build both). (04, 10)

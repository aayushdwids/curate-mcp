# Decisions & Assumptions Log

This file is the **substitute for asking the user**. Every autonomous decision, the
reason, and the rejected alternatives are recorded here (see `CLAUDE.md` → "Operating
mode"). Newest decisions are appended at the bottom. Dates are ISO; "today" = 2026-06-26.

Legend: **D#** = decision · **A#** = assumption · each has *What / Why / Alternatives / Status*.

---

## Milestone scope (recap)

This run is **research + environment + scaffolding + dry-run validation ONLY**. No
training, no paid API calls, no money. Stop before "actually train". Phases 0–2 are
built and verified; phases 3 (training) and 4 (eval) are *designed and handed off*.

---

## D1 — Operate fully autonomously; log instead of asking
**What:** Make all decisions with sensible defaults; never block on confirmation; record
each decision here.
**Why:** Explicit instruction in `CLAUDE.md` and the run brief ("autonomous mode").
**Alternatives:** Ask the user (rejected — explicitly disallowed this run).
**Status:** Active.

## D2 — Hardware tier: NO GPU + low disk → "CPU smoke / mock everything" tier
**What:** Detected environment (auto-detect, not asked):
- OS: Windows 11 Enterprise (10.0.26200), 64-bit.
- CPU: Intel Core Ultra 7 165U (12C/14T).
- RAM: ~15.4 GB.
- **GPU: Intel integrated graphics only — NO NVIDIA, NO CUDA.**
- **Disk C:: only ~6.3 GB free** (very constrained).
- Python 3.13.14 (Windows Store build, effectively read-only), **uv 0.11.19**, node 22,
  git 2.52, **openspec 1.4.1** all present. No conda.

Chosen tier: **mock/stub everything locally**; do not install or run the heavy ML
stack here. Prove the wiring with a mock MCP server, a stub model, a dummy reward, and
unit tests.
**Why:** No NVIDIA GPU means no CUDA training/inference locally. vLLM is Linux+CUDA only
(see research). ~6.3 GB free disk cannot hold torch + transformers + vLLM (+ model
weights) anyway. This *matches* the brief's "cheapest path that proves the wiring".
**Alternatives:**
- Install torch-CPU + transformers locally to "prove imports" (rejected: disk risk,
  and it still can't run vLLM/GRPO; low value vs. risk of filling the disk).
- WSL2 + CPU vLLM (rejected: disk + complexity; vLLM CPU build is heavy and Linux-only,
  still no GPU).
**Status:** Active. Heavy stack is *pinned for a later Linux+GPU box*, not installed.

## D3 — Environment manager: `uv`; project Python = 3.12
**What:** Use `uv` for the virtualenv + dependency management; pin the project to Python
3.12 (uv-managed) for the local harness.
**Why:** `uv` is already installed, is fast, manages its own Python (avoids the
read-only Store Python 3.13), and produces a reproducible `uv.lock`. Python 3.12 is
fully supported by the harness deps (mcp, pytest) and by the planned train stack
(torch/vLLM/TRL support 3.12), so the local and train Python versions can match.
**Alternatives:** conda (not installed), venv+pip with system Python 3.13 (3.13 is newer
than parts of the ML matrix prefer; Store Python is awkward to manage), poetry (heavier).
**Status:** Active.

## D4 — Two-tier dependency strategy (local-light vs train-GPU)
**What:**
- **Local "harness" tier (install + smoke-test NOW):** `mcp` (official MCP SDK +
  FastMCP), `pytest`, `pytest-asyncio` — enough to run the mock MCP server, the
  multi-turn rollout loop with a stub model, and the reward unit tests.
- **Train "GPU" tier (PIN now, DO NOT install this run):** torch + CUDA + vLLM + TRL +
  transformers + peft + accelerate + datasets, recorded in `requirements-train.txt`
  with exact, mutually-compatible versions, to be installed on a Linux+NVIDIA box later.
**Why:** Getting the *fragile* train matrix right is the #1 outcome, but it cannot be
installed/run on this box. Separating the tiers lets us install + verify the part that
CAN run, and rigorously pin (with citations) the part that can't.
**Alternatives:** One big requirements file (rejected: would fail to install here and
conflate "verified" with "pinned-for-later").
**Status:** Active. Exact pins finalized after the research synthesis.

## D5 — Research via parallel subagents → `docs/research/`
**What:** Ran 16 focused, parallel research subagents (Sonnet), one question each, each
writing a cited markdown note to `docs/research/NN-*.md`; the main agent reconciles a
synthesis/overview and the dependency matrix.
**Why:** Brief asked for 10–20+ parallel research agents; parallel fan-out is faster and
keeps each agent focused. Sonnet is fast/cheap and capable for web research.
**Alternatives:** One sequential deep-research pass (slower), the `deep-research` skill
(less control over the per-topic file layout).
**Status:** Done dispatching; synthesis in progress.
**Caveat:** Subagent citations are spot-checked during synthesis (LLM agents can
hallucinate references); uncertain claims are flagged in the synthesis.

## D6 — Spec-first via OpenSpec (v1.4.1, `spec-driven` schema)
**What:** Drive the work through OpenSpec: a single change proposal capturing the
architecture + phased plan, with proposal/design/tasks artifacts; implement the
non-training tasks; archive when done. Project context added to `openspec/config.yaml`.
**Why:** Required by `CLAUDE.md`/brief.
**Status:** Initialized; change proposal pending research synthesis.

## D7 — Trainer = TRL `GRPOTrainer` (not VeRL, Unsloth TBD)
**What:** Default to TRL's `GRPOTrainer` for the (later) training phase; evaluate Unsloth
as a possible drop-in that eases the dependency matrix.
**Why:** Brief excludes VeRL; Osmosis-MCP-4B used VeRL+SGLang but its pipeline is
proprietary and VeRL has Windows/portability friction. TRL is the documented,
single-GPU-friendly default.
**Alternatives:** VeRL (excluded by brief), Unsloth (still under evaluation — decision
finalized in synthesis).
**Status:** Provisional; revisited after research synthesis (08-unsloth, 16-trl-grpo).

---

## D8 — Base model: **Qwen3-4B** (primary), Phi-4-mini-instruct (fallback)
**What:** Target base model = `Qwen/Qwen3-4B`. Fallback = `microsoft/Phi-4-mini-instruct`.
**Why:** Qwen3-4B is **Apache-2.0** (fully open/commercial — required since we open-source
the result), top-tier on a Feb-2026 agent tool-calling benchmark (~0.880), Hermes-style
tool-call format natively supported by vLLM + TRL + Unsloth, ~12-14 GB VRAM for FP16
LoRA, and its "thinking mode" can be disabled for clean RL rollouts. See `11-base-model.md`.
**Alternatives REJECTED:**
- **Qwen2.5-3B-Instruct** — *disqualified*: its "Qwen Research" license is **non-commercial**,
  incompatible with open-sourcing a fine-tune. (This overrides the README's earlier suggestion.)
- Llama-3.2-3B — weaker agent score + EU distribution restrictions in its license.
- Phi-4-mini — kept as MIT-licensed fallback, but its custom `<|tool|>` format needs extra glue.
**Status:** Active. (Not downloaded this run — handoff.)
**Risk:** pin a known-good Qwen3 chat-template commit; disable thinking-mode token leakage in rollouts.

## D9 — Trainer: **TRL `GRPOTrainer`** as the documented path; **Unsloth** as the
recommended ease-the-matrix/low-VRAM option for the beginner
**What:** Write the (handoff) training script against TRL `GRPOTrainer` (authoritative API),
but recommend installing via **Unsloth**, which patches `GRPOTrainer` with the same reward
API while bundling a known-good torch+vLLM+TRL stack and cutting VRAM ~80% (QLoRA + colocated vLLM).
**Why:** TRL is the canonical, well-documented single-GPU GRPO trainer; its reward-function
signature is what we target. Unsloth eases the *fragile dependency matrix* (the #1 pain) and
fits a small GPU — both decisive for a solo beginner. The reward API is identical, so choosing
Unsloth later is low-cost. See `08-unsloth.md`, `16-trl-grpo-usage.md`.
**Alternatives:** VeRL (excluded by brief; Osmosis used it but pipeline is proprietary + Windows-hostile).
**Status:** Active. Both require Linux/WSL2 + NVIDIA (vLLM is Linux-only — D11).

## D10 — Env/reward layer: **hand-roll a minimal, teachable rollout harness now**;
adopt `verifiers` (`MCPEnv`) / TRL `environment_factory` at scale-up
**What:** For this milestone, hand-roll a small, readable multi-turn rollout loop + a
`ToolExecutor` interface (in-process + MCP implementations) + composite reward over a
`Trajectory`. Reward functions are shaped to TRL's `reward_funcs(prompts, completions, **kwargs)
-> list[float]` so they drop into `GRPOTrainer` later. Document `verifiers.MCPEnv` (natively
wraps MCP servers; experimental) and TRL `environment_factory` as the two scale-up integration
paths.
**Why:** This is a **teaching** project (the rollout loop + reward is the core lesson — hiding it
in a library defeats the purpose), the dry-run must be **zero-heavy-dep** (low disk, no GPU), and
keeping a clean `ToolExecutor`/reward interface keeps BOTH `verifiers` and TRL paths open later.
We *evaluated* `verifiers` (per brief) and chose to hand-roll the teaching harness, bridge later.
**Alternatives:** Adopt `verifiers` now (rejected: heavier deps, experimental `MCPEnv`, hides the
machinery we're teaching, trainer path is Linux+GPU-only); TRL `environment_factory` now (rejected:
needs the full train stack we can't install this run). See `04-multiturn-rollouts.md`, `09-verifiers-library.md`.
**Status:** Active.

## D11 — vLLM is **Linux + NVIDIA only**; training box is a separate Linux+GPU machine
**What:** All rollout-inference + training happens on a Linux box with one NVIDIA GPU (cc ≥ 7.5),
or WSL2. Never on this Windows/no-GPU dev box.
**Why:** Official docs confirm "vLLM does not support Windows natively" (WSL2 recommended); CPU
backend is Linux-only and too slow for RL throughput. See `06-deps-torch-vllm.md`.
**Status:** Active. Local box does mock/stub dry-runs only.

## D12 — Eval: **BFCL (multi-turn) + GSM8K + a small custom MCP-migration eval set**;
**NOT τ-bench** (costs money)
**What:** Adopt GSM8K (free, local via lm-eval-harness — sanity that RL doesn't wreck reasoning) +
BFCL v3/v4 multi-turn (free, AST/executable scoring, no LLM judge) + a 20–50 episode hand-authored
held-out migration eval set. Defer τ-bench.
**Why:** τ-bench/τ²-bench need a **paid** LLM as user-simulator/judge (~$40–200+/run) — violates the
zero-budget constraint. BFCL is the best free multi-turn tool-use benchmark and structurally matches
MCP calling. See `12-eval-benchmarks.md`.
**Status:** Active (handoff — not run this milestone).

## D13 — Pinned training matrix (HANDOFF — verify on the GPU box, do NOT install here)
**What:** Recorded in `requirements-train.txt`. Primary (modern, matched per TRL 1.7 docs):
`trl==1.7.0`, `transformers==5.10.4` (avoid 5.1.0), `peft==0.19.1`, `accelerate==1.14.0`,
`datasets==5.0.0`, `vllm==0.22.1`, with **torch dictated by vLLM** (install vLLM first). Python
3.11/3.12, Linux+CUDA, vLLM **colocate** mode (`vllm_enable_sleep_mode=True`) for single-GPU.
**Why:** TRL's own pyproject/docs are authoritative for what pairs with what; `transformers 5.x`
needs `vllm>=0.20`. Reconciled from `06-deps-torch-vllm.md` + `07-deps-trl-transformers.md` + `16-trl-grpo-usage.md`.
**Alternatives / fallback:** conservative older set (`vllm==0.9.2` + `torch==2.7.0+cu128` + `transformers<5`)
if the cutting-edge stack is unstable — but that needs an older TRL and is flagged "verify on box".
Or use **Unsloth's** bundled installer to sidestep the matrix entirely (D9).
**Status:** Pins are *starting points to re-verify at install time* — the matrix shifts; the
authoritative procedure (install vLLM→TRL→verify, or use Unsloth) is in `requirements-train.txt`.
**Caveat:** exact patch versions come from a research subagent reading docs as of 2026-06; treat as
"verify", not gospel.

## D14 — Reward shaping order for the curriculum (start simple)
**What:** Implement four reward components (outcome / format / tool-selection / length-penalty) but,
for early GRPO, start with **outcome + format only**, then add tool-selection, then the length
penalty — and start on Easy-tier (single-table identity) tasks to get a non-zero baseline.
**Why:** Small models can entropy-collapse or sit at 0% success; dense per-turn rewards can *hurt*
(advantage misalignment, arXiv 2604.02869); starting sparse-but-achievable then enriching is safer.
See `02-rlvr-reward-design.md`, `04-multiturn-rollouts.md`.
**Status:** Active (informs the handoff training config; all four components are implemented + tested now).

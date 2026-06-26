# training-handoff Specification

## Purpose
TBD - created by archiving change scaffold-curate-mcp-harness. Update Purpose after archive.
## Requirements
### Requirement: Reproducible pinned dependency matrix
The system SHALL record a known-good, mutually-compatible training/inference dependency set
in `requirements-train.txt`, including the authoritative install procedure (install vLLM
first so it dictates torch, or use Unsloth's bundled stack), the primary pins, a conservative
fallback, and the target platform constraints (Linux + NVIDIA, Python 3.11/3.12). The local
harness environment SHALL be separately pinned and reproducible via `uv.lock` /
`requirements-harness.txt`.

#### Scenario: Train matrix is documented but not installed locally
- **WHEN** the repository is inspected on the local (no-GPU) box
- **THEN** `requirements-train.txt` exists with pinned versions and procedure, and none of
  the heavy packages (torch/vLLM/TRL) are installed locally

#### Scenario: Harness environment is reproducible
- **WHEN** the local harness is recreated from the lockfile
- **THEN** the same harness package versions are installed and the import smoke test passes

### Requirement: Designed (not executed) training pipeline
The system SHALL document a GRPO + LoRA training design — base model (Qwen3-4B), trainer
(TRL `GRPOTrainer` / Unsloth), reward wiring, vLLM colocate rollouts, and a cheapest-viable
config (QLoRA, small K, short context, few steps) — with exact commands to run later. The
documentation SHALL make explicit that NO training runs during this milestone.

#### Scenario: Handoff gives runnable instructions without running them
- **WHEN** a reader reaches the training handoff in `docs/SUMMARY.md`
- **THEN** they find the exact "when you have a GPU + budget, run these" commands, the
  expected cost, and a clear statement that this milestone executed none of them

### Requirement: Designed (not executed) evaluation plan
The system SHALL document an evaluation plan using free/zero-budget benchmarks — GSM8K
(reasoning sanity), BFCL multi-turn (tool use), and a small custom held-out MCP migration
eval set — and SHALL exclude benchmarks that require a paid LLM judge (e.g. τ-bench) under
the zero-budget constraint.

#### Scenario: Eval plan respects the zero-budget constraint
- **WHEN** the evaluation plan is reviewed
- **THEN** it specifies only benchmarks runnable without paid API calls and explicitly notes
  why τ-bench is deferred


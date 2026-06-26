# Eval Benchmarks: GSM8K, BFCL, and τ-bench for curate-mcp

**Question:** Compare GSM8K (verifiable-math sanity check) vs BFCL vs τ-bench/τ²-bench (tool-use benchmarks) for evaluating a small RLVR-trained multi-turn MCP tool-calling model on zero budget.

**TL;DR:**
- **GSM8K** is the standard verifiable-math sanity check; run free locally via `lm-eval-harness` with a single CLI command; no external API needed.
- **BFCL v3/v4** is free to run locally (AST/executable scoring, no LLM judge required), covers both single-turn and multi-turn tool calling, and installs with `pip install bfcl-eval`. Best zero-budget option.
- **τ-bench / τ²-bench** are the gold standard for realistic multi-turn agent interaction but require a **paid LLM as a user simulator** (default: GPT-4o, ~$40/full suite run). Not viable at zero budget.
- For curate-mcp: adopt **BFCL (multi-turn subset)** as the primary tool-use benchmark. Add a **small custom held-out MCP migration task set** for domain-specific coverage. Use GSM8K as a sanity check for reward signal quality.
- τ-bench is aspirational — worth running only if/when budget allows, or using a local-LLM user-sim workaround (accuracy may differ from leaderboard scores).
- Uncertainty flag: BFCL v4 Agentic (July 2025) adds web-search/memory categories; verify which multi-turn categories are fully locally runnable before committing.

---

## GSM8K

### What it measures
GSM8K (Grade School Math 8K) is a dataset of 8,500 linguistically diverse grade-school math word problems requiring multi-step arithmetic reasoning. It is the canonical benchmark for verifying that a model can produce **verifiable, chain-of-thought numerical answers** — exactly the property targeted by RLVR reward shaping.

For curate-mcp specifically, GSM8K serves as a **reward sanity check**: if the GRPO + LoRA training is improving tool-use behavior, we expect math reasoning capability to be preserved (or improved). A drop in GSM8K suggests the model is forgetting general reasoning.

### How to run locally (free, no API needed)

```bash
pip install lm-eval
lm_eval \
  --model hf \
  --model_args pretrained=Qwen/Qwen2.5-3B-Instruct \
  --tasks gsm8k_cot \
  --device cuda:0 \
  --batch_size 8
```

- **Variants available:** `gsm8k`, `gsm8k_cot`, `gsm8k_cot_llama` (Meta-style with `--apply_chat_template`), `gsm8k_cot_self_consistency`
- **Cost:** Free — lm-eval-harness is open source (EleutherAI); GSM8K dataset is publicly available
- **Hardware:** Runs on single GPU or CPU (slow on CPU); 3-4B models fit in 8GB VRAM
- **Typical score for 3-4B models (2025-2026):** ~60–80% depending on model family and CoT variant

### Why it's useful as a verifiable-reward sanity check
GSM8K answers are exact integers — no judge needed. This mirrors the RLVR reward signal philosophy: ground truth is deterministic. Tracking GSM8K across training checkpoints confirms the model is learning to reason, not just pattern-match tool signatures.

---

## BFCL vs τ-bench Comparison

| Dimension | BFCL v3/v4 | τ-bench v1 | τ²-bench |
|---|---|---|---|
| **What it measures** | LLM function/tool calling accuracy across categories (simple, parallel, multi-turn, agentic) | Multi-turn customer service agent (retail + airline) following policies + using tools | Dual-control multi-turn (both user and agent can call tools); adds telecom domain |
| **Turn structure** | Both single-turn and multi-turn (v3+) | Multi-turn only (realistic dialogue) | Multi-turn with simultaneous tool access |
| **Scoring method** | AST comparison + executable function-call checking (no LLM judge) | Database final-state comparison + pass^k reliability metric | Similar to τ-bench; pass^k across multiple runs |
| **User/judge LLM required?** | **No** — deterministic AST/executable evaluation | **Yes** — paid LLM (default: GPT-4o) simulates the user | **Yes** — paid LLM user simulator required |
| **Estimated cost to run** | Free (local) | ~$40/full suite (1 trial); ~$200+ for pass^k (k=8) | Similar or higher (larger domain set) |
| **Local model support** | Yes — vLLM or sglang backend; `bfcl-eval` PyPI package | Via LiteLLM + vLLM proxy, but user-sim still needs paid API | Same as τ-bench; strict Python 3.12–3.13 requirement |
| **Install difficulty** | Low — `pip install bfcl-eval` | Medium — `uv sync`, `.env` API keys, voice deps optional | Medium-High — strict Python version, API keys |
| **Multi-turn task count** | 800 multi-turn tasks (v3); v4 adds agentic categories | ~500 tasks (retail + airline) | ~500+ tasks (adds 114 telecom) |
| **Domain match for curate-mcp** | Good — tool-call accuracy on structured schemas | Moderate — customer service not data migration | Moderate — telecom domain somewhat closer to migration |
| **Leaderboard/community** | Active (Berkeley/Gorilla team, frequent updates) | Active (Sierra Research) | Active (Sierra Research / Princeton) |
| **Version as of June 2026** | v4 (July 2025+) | v1 (original) | v2 (2025, arxiv 2506.07982) |

---

## Recommendations for curate-mcp

### Primary tool-use benchmark: BFCL (multi-turn subset)

**Adopt BFCL v3/v4 multi-turn categories** as the zero-budget tool-use benchmark.

Rationale:
1. **No LLM judge cost** — AST/executable scoring is deterministic and free
2. **Multi-turn support** — v3 introduced 800 multi-turn tasks covering omitted-information, compositional, and context-drift patterns; v4 adds agentic categories
3. **pip-installable** — `pip install bfcl-eval` with vLLM backend for local model generation
4. **Active maintenance** — Berkeley Gorilla team updates regularly; community results are comparable
5. **Closest fit** — MCP tool calling is structurally similar to BFCL function calling (JSON schemas, argument passing, parallel calls)

Suggested run command (once model is trained):
```bash
bfcl generate \
  --model Qwen/Qwen2.5-3B-Instruct \
  --test-category multi_turn \
  --backend vllm

bfcl evaluate --model Qwen/Qwen2.5-3B-Instruct --test-category multi_turn
```

### Also build a small custom MCP migration task set

BFCL does not cover MCP-specific patterns (tool discovery, multi-step data migration sequences, error recovery). Recommendation:
- Build 20–50 held-out handwritten MCP tool-use episodes covering: schema inspection, row migration, conflict resolution, rollback
- Use rule-based / exact-match reward (same RLVR philosophy)
- This is the only way to directly measure what the model was trained for
- Cost: free (no LLM judge; human-authored ground truth)

### Aspirational: τ-bench / τ²-bench

Run only if/when budget allows. The pass^k metric is genuinely valuable for measuring reliability under repeated sampling (relevant for RLVR). Workaround option: swap the paid user-sim for a local open-weight model via LiteLLM + vLLM — scores will not be comparable to the leaderboard but will indicate relative progress. Flag results as non-standard.

### GSM8K as checkpoint sanity check

Run GSM8K (`gsm8k_cot`) at each checkpoint (before training, after phase 1, after phase 2). Any drop >5 absolute points is a warning sign of catastrophic forgetting or reward hacking.

---

## Open Questions / Risks

1. **BFCL v4 Agentic categories** (web search, memory): unclear which are fully locally runnable vs. require external endpoints. Verify before including in eval suite — stick to `multi_turn` and `simple_*` categories if agentic requires live web calls.
2. **AST scoring vs. MCP semantics**: BFCL checks argument structure but not MCP protocol compliance (JSON-RPC envelope, capability negotiation). Custom eval set fills this gap.
3. **τ-bench local workaround accuracy**: Using a local open-weight model as user-sim (e.g., Qwen2.5-7B) may produce a score distribution incompatible with leaderboard numbers. Not a risk if used for relative comparison only — just document it.
4. **GSM8K contamination**: Qwen models may have seen GSM8K in pretraining. Use `gsm8k_cot` (chain-of-thought) variant which is harder to game, and track delta from pre-training baseline, not absolute score.
5. **BFCL version pinning**: The leaderboard package version changes frequently (`bfcl-eval==2025.12.17` seen in docs). Pin the version in `requirements-eval.txt` for reproducibility.
6. **τ²-bench paper (arXiv 2506.07982)** is from June 2025 — the benchmark itself may still be evolving. Check GitHub for stability before adopting.

---

## Sources

- [EleutherAI lm-evaluation-harness — GSM8K README](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gsm8k/README.md)
- [LLM Eval Harness: Benchmark Any Model on 200+ Tasks (MorphLLM 2026 Guide)](https://www.morphllm.com/llm-eval-harness)
- [Berkeley Function Calling Leaderboard (BFCL) V4 — Official Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [BFCL GitHub README (gorilla/berkeley-function-call-leaderboard)](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/README.md)
- [The Berkeley Function Calling Leaderboard: From Tool Use to Agentic Evaluation (ICML 2025 proceedings)](https://proceedings.mlr.press/v267/patil25a.html)
- [BFCL on Hugging Face Datasets](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
- [τ-bench paper (arXiv 2406.12045)](https://arxiv.org/pdf/2406.12045)
- [τ²-bench paper (arXiv 2506.07982)](https://arxiv.org/pdf/2506.07982)
- [τ²-bench GitHub (sierra-research)](https://github.com/sierra-research/tau2-bench)
- [τ-bench GitHub (sierra-research, original)](https://github.com/sierra-research/tau-bench)
- [Sierra AI blog — Benchmarking AI agents (τ-bench)](https://sierra.ai/blog/benchmarking-ai-agents)
- [Cleanlab blog — Automated Hallucination Correction on τ²-bench](https://cleanlab.ai/blog/tau-bench/)
- [BFCL v3 EvalScope docs](https://evalscope.readthedocs.io/en/latest/third_party/bfcl_v3.html)
- [τ-bench EvalScope docs](https://evalscope.readthedocs.io/en/latest/third_party/tau_bench.html)

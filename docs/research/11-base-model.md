# Base Model Selection for curate-mcp

**Question:** Which small (~3–4B) function-calling-capable open-weight LLM is best as the
base for RL fine-tuning into a reliable multi-turn MCP tool-caller? Candidates: Qwen2.5-3B-Instruct,
Qwen3-4B, Llama-3.2-3B-Instruct, Phi-4-mini-instruct, Ministral-3B-instruct. Criteria:
strong native tool-calling, permissive license, single-GPU fit for LoRA + vLLM, and
good support from TRL/Unsloth.

**TL;DR:**

- **Qwen3-4B (Apache 2.0)** is the clear primary pick: best-in-class tool-calling among
  sub-5B models (tied top score 0.880 in a 21-model agent benchmark), Apache 2.0
  license (fully commercial + redistribution), native Hermes-style tool-call format
  well-supported by vLLM, TRL, and Unsloth, fits comfortably on a 16 GB GPU for LoRA.
- **Qwen2.5-3B-Instruct uses the non-commercial "Qwen Research" license** — a critical
  disqualifier if we plan to open-source the trained adapter/model. Eliminate unless
  Alibaba explicitly grants a commercial exception.
- **Phi-4-mini-instruct (MIT)** is the best fallback: MIT license, 3.8B params, 128K
  context, strong reasoning + native tool calling, well-supported by Unsloth; slightly
  lower agent scores but documented support for LoRA + GRPO.
- **Llama-3.2-3B-Instruct** has a permissive community license (commercial OK, EU
  restrictions), 128K context, and a solid BFCL V2 score (67.0%), but lagged in
  agent benchmarks (0.660) and tool-call format documentation is sparse.
- **Ministral-3B** showed conservative but reliable behavior in tool-calling benchmarks
  (0.800 agent score) and is Apache 2.0, but has weaker RL/training-stack support and
  limited community resources compared to Qwen3 or Phi-4-mini.
- All listed models fit on a single 16–24 GB GPU for LoRA fine-tuning; INT4 quantization
  gets them down to 8 GB or less for inference.

---

## Candidate Comparison

| Model | Params | License | Tool-call format | Context | VRAM: LoRA (FP16) | VRAM: Inference (INT4) | Agent score (21-model bench) | BFCL V2 |
|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | 4.0 B (3.6 B non-emb) | Apache 2.0 | Hermes-style JSON; `<tool_call>` / `<tool_response>` via Jinja template; OpenAI-compatible vLLM server | 32 K native (131 K via YaRN) | ~12–14 GB | ~2.5 GB | **0.880** (top) | N/A for 4B specifically; 76.6% for Qwen3-Coder-30B reference |
| Qwen2.5-3B-Instruct | 3.09 B (2.77 B non-emb) | **Qwen Research (non-commercial)** | OpenAI-style JSON tool_calls; Hermes-compatible | 32 K | ~9–11 GB | ~1.7 GB | 0.670 | N/A specific |
| Phi-4-mini-instruct | 3.8 B | **MIT** | `<\|tool\|>`/`<\|/tool\|>` delimiters + JSON schema in system prompt; custom chat template | 128 K | ~11–13 GB | ~2.5 GB | **0.880** (tied top) | Internal BFCL tested; exact score not published |
| Llama-3.2-3B-Instruct | 3.21 B | Llama 3.2 Community License (commercial OK; EU restrictions apply to direct distributors) | `<\|python_tag\|>` + JSON; tool_calls in messages | 128 K | ~10–12 GB | ~2.0 GB | 0.660 | **67.0%** |
| Ministral-3B-instruct | 3.4 B | Apache 2.0 | OpenAI-compatible JSON tool_calls | 256 K | ~10–12 GB | ~2.0 GB | 0.800 | N/A specific |

> **Note on VRAM estimates:** FP16 LoRA adds ~50% over inference footprint. INT4 (BitsAndBytes
> or GGUF Q4_K_M) cuts inference to roughly model_params × 0.5–0.6 GB. Numbers above are
> estimates drawn from community benchmarks; actual usage varies with sequence length and
> batch size. A 16 GB GPU (e.g. RTX 4080/4090, A4000) is comfortable for all candidates
> at LoRA + small batch.

---

## Tool-call / Chat-template Format Details

### Qwen3-4B

Qwen3 ships with a Jinja2 chat template in `tokenizer_config.json` that encodes tools and
tool calls as structured JSON. The Qwen team explicitly recommends **Hermes-style tool use**
for Qwen3 to maximise function-calling performance, and this template is already baked in.

A typical exchange looks like:

```
<|im_start|>system
You are a helpful assistant.

# Tools

You may call one or more functions to assist with the user query.

{tool_definitions_JSON}
<|im_end|>
<|im_start|>user
...
<|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "tool_name", "arguments": {"param": "value"}}
</tool_call>
<|im_end|>
<|im_start|>tool
{"result": "..."}
<|im_end|>
<|im_start|>assistant
...
<|im_end|>
```

Key details:
- Arguments serialisation was fixed in Qwen3: type-checks before `tojson` to avoid
  double-escaping (a known Qwen2.5 bug).
- vLLM has a dedicated `qwen3` (and `qwen3_coder`) tool-call parser; OpenAI-compatible
  API served out of the box.
- Chat template has seen active maintenance in 2026 (v20 structural overhaul for deep
  agentic loops, June 2026). Some downstream bugs in Qwen3.5 variants; **Qwen3-4B itself
  is stable**.
- Thinking mode (`<think>...</think>`) can be disabled via `enable_thinking=False` —
  important for RL rollouts where we want deterministic, non-reasoning tool calls.

### Qwen2.5-3B-Instruct

Similar Hermes-style JSON format. The double-serialisation bug that Qwen3 fixed can surface
here. The `qwen2_5` vLLM parser handles it. **License disqualifies this model for
open-source release of fine-tuned artifacts.**

### Phi-4-mini-instruct

Uses a proprietary delimiter syntax:

```
<|system|>
You are a helpful assistant.<|end|>
<|tool|>
[{"name": "fn", "description": "...", "parameters": {...}}]
<|/tool|>
<|user|>...<|end|>
<|assistant|>
<|tool_call|>{"name": "fn", "arguments": {...}}<|/tool_call|>
<|end|>
<|tool_response|>...<|/tool_response|>
<|assistant|>...<|end|>
```

- 128K context is a genuine advantage for long multi-turn MCP sessions.
- vLLM supports Phi-4-mini; Unsloth supports LoRA/GRPO on it.
- Caveat: Microsoft's model card notes "potential hallucinations with function names"
  in function-calling scenarios — worth tracking during eval.
- The custom delimiter scheme means MCP glue code must be template-aware.

### Llama-3.2-3B-Instruct

Uses Meta's built-in tool_calls format via special tokens (`<|python_tag|>` for code
tools; JSON `tool_calls` array in assistant messages). Supports parallel function calls.
Format is well-documented in llama.cpp and vLLM, but less native Hermes-style alignment
compared to Qwen3.

### Ministral-3B-instruct

OpenAI-compatible JSON `tool_calls` in assistant messages; 256K native context is the
headline feature. Mistral's template is generally well-supported in vLLM and llama.cpp,
but Unsloth/TRL GRPO support lags behind Qwen3 and Phi-4-mini in community resources.

---

## Recommendations for curate-mcp

### Primary: **Qwen/Qwen3-4B**

Rationale:
1. **License:** Apache 2.0 — full commercial use, redistribution, and open-sourcing of
   fine-tuned adapters without restrictions. Critical for this project's release goal.
2. **Tool-calling quality:** Tied top score (0.880) in the 21-model local agent benchmark
   (Feb 2026), beating Qwen2.5-3B and Llama-3.2-3B by a significant margin.
3. **Ecosystem fit:** Unsloth has an explicit GRPO notebook for Qwen3-4B, TRL supports
   it, and vLLM has a dedicated parser — exactly the curate-mcp stack.
4. **MCP alignment:** Thinking mode can be disabled for clean RL rollouts; Hermes-style
   tool-call format maps directly to MCP `call_tool` / result patterns.
5. **VRAM:** ~12–14 GB for LoRA at FP16; INT4 inference at ~2.5 GB — fits a 16 GB GPU
   with headroom for the vLLM inference process.

Start with `Qwen/Qwen3-4B` (non-thinking instruct variant). Pin a specific commit hash
from HF Hub once selected to ensure reproducibility.

### Fallback: **microsoft/Phi-4-mini-instruct**

Use if Qwen3-4B proves problematic (chat-template bugs, vLLM compatibility, or VRAM
pressure on a constrained GPU):

1. **License:** MIT — equally permissive.
2. **Tool-calling:** Tied 0.880 agent score; 128K context is beneficial for long
   MCP session traces during training.
3. **Stack support:** Unsloth supports LoRA + GRPO; vLLM supports inference.
4. **Risk:** Custom `<|tool|>` delimiter scheme requires template-aware MCP glue code
   (more upfront work than Qwen3's Hermes format). Also note the hallucination caveat
   on function names.

### Do NOT use (for this project)

- **Qwen2.5-3B-Instruct:** Non-commercial "Qwen Research" license — incompatible with
  open-sourcing fine-tuned artifacts.
- **Llama-3.2-3B-Instruct:** Community license has EU distribution restrictions; lower
  agent benchmark score (0.660); tool-call format less natively MCP-aligned.
- **Ministral-3B:** Apache 2.0 is fine, but weaker RL training ecosystem support and
  lower community resources for the exact curate-mcp stack (Unsloth GRPO, TRL).

---

## Open Questions / Risks

1. **Qwen3-4B chat-template stability:** Active bug fixes in Qwen3/3.5 family through
   June 2026 (v20 overhaul). Pin `Qwen3-4B` at a known-good commit; test the exact
   template in the rollout loop before training.
2. **vLLM version pinning:** vLLM 0.16.x had issues with Qwen3.5 variants; 0.17+ required.
   Verify compatibility with `Qwen3-4B` specifically (not just 3.5).
3. **Thinking mode leakage:** Qwen3's `<think>` tokens can bleed into tool-call outputs
   if not explicitly suppressed. Set `enable_thinking=False` in the chat template call
   for all RL rollouts.
4. **No published BFCL V4 score for Qwen3-4B specifically:** Leaderboard entries exist
   for larger Qwen3 models. Treat agent-benchmark score (0.880) as a proxy; run BFCL
   simple_function eval on the chosen checkpoint once downloaded (Phase 4).
5. **Phi-4-mini function-name hallucination:** Microsoft's own card flags this. If Phi-4-mini
   becomes the primary, budget extra reward signal for correct tool-name fidelity.
6. **RL collapse risk on small models:** 3–4B models can degrade quickly under GRPO if
   KL penalty or group size K is set too aggressively. Start with K=4, small steps, and
   monitor reward variance.

---

## Sources

- [Qwen/Qwen3-4B Model Card — Hugging Face](https://huggingface.co/Qwen/Qwen3-4B)
- [Qwen/Qwen2.5-3B-Instruct LICENSE — Hugging Face](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
- [Qwen Function Calling Docs](https://qwen.readthedocs.io/en/latest/framework/function_call.html)
- [The 4 Things Qwen-3's Chat Template Teaches Us — HF Blog](https://huggingface.co/blog/qwen-3-chat-template-deep-dive)
- [microsoft/Phi-4-mini-instruct Model Card — Hugging Face](https://huggingface.co/microsoft/Phi-4-mini-instruct)
- [Local Agent Bench: 21-Model Tool Calling Benchmark — Mike Veerman (Feb 2026)](https://mikeveerman.be/blog/github-2026-02-06-tool-calling-benchmark/)
- [Best Small Language Models 2026 — Local AI Master](https://localaimaster.com/blog/small-language-models-guide-2026)
- [Qwen3-4B VRAM Requirements — Spheron](https://www.spheron.network/tools/gpu-recommender/Qwen/Qwen3-4B/)
- [Qwen2.5-3B-Instruct VRAM Requirements — Spheron](https://www.spheron.network/tools/gpu-recommender/Qwen/Qwen2.5-3B-Instruct/)
- [Qwen3 How to Run & Fine-tune — Unsloth Docs](https://unsloth.ai/docs/models/qwen3-how-to-run-and-fine-tune)
- [Memory Efficient RL — Unsloth Docs](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl)
- [AI Agent Tool Calling Benchmarks: BFCL v4, tau-Bench — Spheron Blog](https://www.spheron.network/blog/tool-calling-benchmarks-bfcl-tau-bench-latency-optimization/)
- [meta-llama/Llama-3.2-3B-Instruct Model Card — Hugging Face](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
- [Llama 3.2 Community License FAQ — Meta](https://www.llama.com/faq/)
- [vLLM Qwen3/3.5 chat-template fix — GitHub](https://github.com/allanchan339/vLLM-Qwen3-3.5-3.6-chat-template-fix)
- [GPU System Requirements — Qwen Models — apxml.com](https://apxml.com/posts/gpu-system-requirements-qwen-models)

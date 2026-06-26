# Unsloth for Single-GPU GRPO + LoRA Fine-Tuning (mid-2026)

**Question:** What does Unsloth offer for single-GPU GRPO + LoRA fine-tuning of a 3–4B model as of mid-2026? Cover VRAM/speed savings vs vanilla TRL, how its GRPO support works (TRL wrapper? multi-turn/tool-use? vLLM rollouts?), Qwen2.5/Qwen3 model support, dependency/version pinning, OS support (Linux vs Windows/WSL), and licensing. Give a clear TRL vs Unsloth recommendation for curate-mcp.

**TL;DR:**
- Unsloth dynamically patches TRL's `GRPOTrainer` at runtime (via `PatchFastRL()`) rather than reimplementing it — it IS a TRL wrapper with custom kernels on top.
- VRAM savings are substantial: ~80% less than HuggingFace + FlashAttention2 baseline for GRPO; a 3–4B Qwen model can run GRPO on ~7–10 GB VRAM vs far more with vanilla TRL.
- vLLM is co-located during rollout (11–20x generation speedup), but vLLM does NOT run natively on Windows — only via WSL or Linux. This is the primary platform constraint.
- Qwen2.5 and Qwen3 (and Qwen3.5) are explicitly supported, including GRPO fine-tuning notebooks.
- Multi-turn / agentic tool-use rollouts are NOT natively supported by Unsloth's RL stack; it handles single-turn GRPO. Custom multi-turn rollout code must be wired in separately (same limitation applies to vanilla TRL GRPOTrainer).
- Unsloth's dependency management is significantly easier than raw TRL + vLLM: it uses layered requirement files with exact pins (e.g., TRL 0.23.1), automated CUDA detection, and subprocess isolation to sidestep the torch/vLLM/TRL matrix pain.
- License: Apache 2.0 for the core library; AGPL-3.0 for Unsloth Studio UI (the no-code frontend). Core training code is Apache 2.0 — permissive for research use.
- **Recommendation: Use Unsloth.** The dependency-easing alone is worth it for a single-GPU research project; the VRAM headroom is a concrete advantage; and the TRL-wrapping means RL algorithmic changes are still possible. The multi-turn limitation is real but equally present in vanilla TRL.

---

## 1. What Unsloth Is and How GRPO Works

Unsloth is a performance-optimization layer on top of HuggingFace TRL. It does not reimplement GRPO from scratch; instead, `PatchFastRL()` scans TRL trainer classes at import time and generates enhanced in-memory versions using code injection. Key patches include:

- **Custom logit chunking** (`chunked_hidden_states_selective_log_softmax` with `torch.compile`) to reduce the peak VRAM footprint of the log-softmax pass — from ~0.83 GB to ~0.21 GB in benchmark configurations, and up to ~5 GB net reduction in real runs.
- **vLLM co-location** — a vLLM engine is co-located with the training model during rollout. Before generation, `FastLanguageModel.for_inference(model)` is called; training mode is restored afterwards. A "Sampling Params Fix" patches `top_k` default from `0` to `-1` for vLLM compatibility. Generated tensors are cloned to prevent memory aliasing bugs.
- **FP8 GRPO** — supported on Ada/Hopper GPUs for even lower VRAM; Qwen3-1.7B FP8 GRPO runs on ~5 GB VRAM.
- **QLoRA + GRPO** — Unsloth enabled GRPO with 4-bit NF4 QLoRA; vanilla TRL originally only supported full fine-tuning for GRPO.

Because Unsloth wraps TRL's GRPOTrainer, the reward function API is identical to TRL's — custom reward functions written for TRL work without modification.

## 2. VRAM and Speed Numbers vs Vanilla TRL

| Scenario | Vanilla TRL + FA2 | Unsloth |
|---|---|---|
| GRPO VRAM (general) | baseline | ~80% less |
| Qwen2.5-1.5B GRPO min VRAM | ~160 GB (2xA100 original) | 7 GB (single GPU) |
| Qwen3-1.7B GRPO (FP8) | N/A | ~5 GB |
| vLLM generation throughput | 1x | 11–20x |
| Context (7x longer claim) | baseline | ~7x longer context |

*Numbers from Unsloth blog/docs. Treat as upper-bound marketing benchmarks; real headroom depends on batch size, sequence length, and rank.*

For a 3–4B model (e.g., Qwen2.5-3B-Instruct or Qwen3-4B), expect GRPO to fit comfortably in 16–24 GB with Unsloth+QLoRA, and potentially 10–12 GB at small batch sizes. Vanilla TRL without Unsloth's kernels would need 20–40 GB+ for the same configuration.

## 3. Multi-Turn / Tool-Use Rollout Support

**This is a critical gap.** Unsloth's GRPO pipeline handles single-turn rollouts: the model generates a response, a reward function scores it, and the policy is updated. There is no built-in support for:

- Multi-turn conversation rollouts (model calls tool → observes result → continues)
- Async tool execution during rollout
- MCP server integration in the RL loop

This is not unique to Unsloth — vanilla TRL's `GRPOTrainer` has the same limitation. The 2026 agentic RL research literature (M-GRPO, TSR, GiGPO, RAGEN) shows that multi-turn GRPO is an active area with no standard off-the-shelf solution yet in either TRL or Unsloth.

For curate-mcp, this means the multi-turn MCP rollout loop must be implemented as a **custom rollout harness** regardless of whether Unsloth or bare TRL is chosen. Unsloth's patches only affect how gradients and logits are computed, not how the environment interaction is structured. The custom harness feeds trajectories into the trainer as if they were single-turn sequences (one common workaround), or a custom trainer subclass is written.

See also: the `verifiers` library and ProRL Agent ("Rollout-as-a-Service") as candidate multi-turn rollout scaffolds that can be paired with either backend.

## 4. Supported Models

Explicitly confirmed for Unsloth GRPO (from docs and notebooks as of mid-2026):

- **Qwen2.5** family (1.5B, 3B, 7B, 14B, 32B) — confirmed in GRPO notebooks and the original R1-reasoning blog post
- **Qwen3** family (1.7B, 4B, 8B, 14B, 32B) — confirmed in docs; Qwen3-8B GRPO demonstrated at 110K context on H100
- **Qwen3.5** family (0.8B, 2B, 4B, 9B, 27B, 35B-A3B, 122B-A10B) — full support listed in Unsloth docs
- Llama, Gemma, Phi, Mistral — also supported; "all models auto support longer contexts"

The `Qwen2.5-3B-Instruct` and `Qwen3-4B` targets for curate-mcp are both well within the confirmed support matrix.

## 5. Dependency and Version Pinning (the "matrix pain" question)

Unsloth uses a **layered requirement file approach** with exact pins:

- `extras-no-deps.txt`: Pins packages like TRL to exact versions (e.g., `trl==0.23.1`) and installs them with `--no-deps` to avoid transitive dependency explosion.
- `pyproject.toml` constrains TRL to `>=0.18.2, !=0.19.0, <=0.24.0`.
- Automated platform/CUDA detection during install selects the right prebuilt wheel for the GPU.
- Subprocess isolation (`~/.unsloth/studio/` venv, `.venv_t5` for Transformers 4.x vs 5.x models) prevents conflicts at the system level.

In contrast, setting up bare TRL + vLLM + transformers yourself requires manually resolving CUDA version, torch version, vLLM version, and TRL version — a matrix that breaks frequently and is a known pain point in the community.

**The dependency-easing is a concrete, real benefit** for a single-developer research project like curate-mcp, not just a marketing claim.

Caveat: Unsloth's pinned TRL version may lag behind the latest TRL features by 1–3 months. If a specific new TRL GRPOTrainer feature is needed, there may be a version lag.

## 6. OS Support: Windows vs WSL vs Linux

| Setup | Unsloth training (SFT/LoRA) | Unsloth GRPO + vLLM |
|---|---|---|
| Windows native | Supported (via pip/conda) | NOT supported — vLLM requires WSL or Linux |
| Windows + WSL2 | Supported | Supported |
| Linux | Fully supported | Fully supported |
| Docker (on Windows) | Supported (with GPU passthrough) | Supported |

This is a hard constraint for curate-mcp running on Windows 11. **GRPO + vLLM requires WSL2 or a Linux container.** Unsloth's docs explicitly state: "If you're using GRPO or plan to use vLLM, currently vLLM does not support Windows directly but only via WSL or Linux."

Note: Unsloth Studio (no-code UI) does support Windows natively, but the GRPO training backend still routes through WSL/Linux for vLLM. It is also possible to run GRPO without vLLM (using Unsloth's own inference instead), which would restore Windows-native support at the cost of slower rollout speed.

## 7. Licensing

| Component | License |
|---|---|
| `unsloth` core library | Apache 2.0 |
| `unsloth-zoo` (kernel library) | Apache 2.0 |
| Unsloth Studio (web UI) | AGPL-3.0 |

For curate-mcp (a research project, not distributing a product), Apache 2.0 on the core training code is permissive and non-problematic. The AGPL-3.0 Studio UI is irrelevant if using the Python API directly.

## 8. Summary Comparison: TRL vs Unsloth for curate-mcp

| Dimension | Vanilla TRL GRPOTrainer | Unsloth (wraps TRL) |
|---|---|---|
| VRAM for 3–4B GRPO | High (~20–40 GB) | Low (~7–12 GB with QLoRA) |
| Speed (rollout) | 1x | 11–20x (with vLLM) |
| Multi-turn tool-use rollout | Not built-in | Not built-in |
| Qwen2.5/3 support | Yes | Yes, explicitly tested |
| Dependency management | Manual (painful) | Automated + pinned (easier) |
| Windows native GRPO | Partial (no vLLM) | Same (no vLLM natively) |
| WSL2 GRPO | Full support | Full support |
| License | Apache 2.0 | Apache 2.0 (core) |
| Learning curve | Lower (direct HF docs) | Low (same API + install scripts) |
| TRL API compatibility | Native | Yes — same reward function API |

## Recommendations for curate-mcp (TRL vs Unsloth — pick one, with rationale)

**Recommendation: Unsloth.**

Three reasons dominate:

1. **VRAM headroom.** For a single-GPU setup (likely 16–24 GB), the ~80% VRAM reduction with Unsloth+QLoRA is the difference between the experiment running or OOM-crashing. This is not marginal — it's whether curate-mcp can run GRPO at all without cloud spend.

2. **Dependency matrix relief.** The single biggest practical pain in single-GPU RL training is the torch/vLLM/TRL version matrix. Unsloth's pinned, tested stack removes this friction. For a solo project with no prior RL training experience, this saves days of environment debugging.

3. **Same reward API.** Because Unsloth wraps TRL's GRPOTrainer, custom reward functions and any future RL algorithmic work (e.g., multi-turn credit assignment) are portable. There is no lock-in: dropping Unsloth and reverting to bare TRL is a one-line import change.

The multi-turn rollout gap is real, but it is **equally present in vanilla TRL** — both require a custom rollout harness for MCP tool-use. This is not a differentiator.

The one action required: **use WSL2 for all GRPO training.** Since the project is on Windows 11, WSL2 is the correct runtime environment. Document this in DECISIONS.md and standardize on WSL2-based tooling from the start.

If Unsloth's pinned TRL version ever falls behind a needed feature, it is straightforward to swap back to bare TRL while retaining the Unsloth kernel optimizations for the LoRA adapter portions.

## Open Questions / Risks

1. **Multi-turn rollout architecture** — Neither Unsloth nor vanilla TRL provides a native MCP/tool-use rollout harness. This is curate-mcp's primary custom build. The `verifiers` library and ProRL Agent are candidates to evaluate before hand-rolling (see research note for that evaluation).

2. **Unsloth TRL version lag** — Unsloth pins TRL to a tested version (e.g., 0.23.1 as of early 2026). If TRL adds multi-turn support or agentic rollout features, there may be a 1–3 month lag before Unsloth picks them up. Monitor Unsloth changelog.

3. **FP8 availability** — FP8 GRPO requires Ada Lovelace (RTX 40xx) or Hopper (H100) GPUs. Older GPUs (RTX 30xx) fall back to BF16/FP16. Detect at runtime.

4. **Qwen3 "thinking" tokens in GRPO** — Qwen3 models have a thinking mode (chain-of-thought tokens). Unsloth's docs note Qwen3.5 GRPO works but may require disabling fast vLLM inference or specific config for thinking tokens. Verify during Phase 1 smoke test.

5. **WSL2 GPU passthrough on Windows 11** — Requires WSL2 + NVIDIA drivers with WSL CUDA support (CUDA 12.x). Verify `nvidia-smi` is visible from WSL2 before any training runs. Document GPU tier in DECISIONS.md.

6. **Unsloth licensing for distribution** — If curate-mcp outputs are ever packaged and distributed (not just research checkpoints), confirm that Unsloth Studio (AGPL-3.0) is not linked. The core Apache 2.0 library is not a concern.

## Sources

- [Unsloth GRPO Long Context Documentation](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/grpo-long-context)
- [Unsloth FP8 RL Guide](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/fp8-reinforcement-learning)
- [Unsloth Blog: Train R1 Reasoning Model Locally (GRPO)](https://unsloth.ai/blog/r1-reasoning)
- [Unsloth GitHub — unslothai/unsloth](https://github.com/unslothai/unsloth)
- [Unsloth Windows Installation Guide](https://unsloth.ai/docs/get-started/install/windows-installation)
- [Unsloth Notebooks (GRPO notebooks for Qwen, Llama, etc.)](https://unsloth.ai/docs/get-started/unsloth-notebooks)
- [Unsloth Qwen3.5 Fine-Tuning Guide](https://unsloth.ai/docs/get-started/models/qwen3.5/fine-tune)
- [DeepWiki: Unsloth TRL Framework Integration / Reinforcement Learning](https://deepwiki.com/unslothai/unsloth/6.2-reinforcement-learning)
- [DeepWiki: Unsloth Installation and Dependencies](https://deepwiki.com/unslothai/unsloth/2.1-installation-and-dependencies)
- [Unsloth pyproject.toml (TRL version constraint)](https://github.com/unslothai/unsloth/blob/main/pyproject.toml)
- [Zylos Research: RL Post-Training for Tool-Using Agents (TRL recommendation for single-GPU)](https://zylos.ai/research/2026-04-10-rl-posttraining-tool-using-agents-grpo-async-rl)
- [Yotta Labs: Unsloth vs Traditional Fine-Tuning — GRPO](https://www.yottalabs.ai/post/unsloth-vs-traditional-fine-tuning-faster-grpo-training-explained)
- [Unsloth AI Studio Release — 70% VRAM reduction (MarkTechPost)](https://www.marktechpost.com/2026/03/17/unsloth-ai-releases-studio-a-local-no-code-interface-for-high-performance-llm-fine-tuning-with-70-less-vram-usage/)
- [Red Hat Developer: Unsloth and Training Hub](https://developers.redhat.com/articles/2026/04/01/unsloth-and-training-hub-lightning-fast-lora-and-qlora-fine-tuning)
- [TRL GitHub](https://github.com/huggingface/trl)
- [TRL vLLM Integration (HuggingFace Docs)](https://huggingface.co/docs/trl/vllm_integration)

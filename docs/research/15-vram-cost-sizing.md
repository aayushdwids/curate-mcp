# VRAM Budget and Cost Sizing for GRPO + LoRA on a 3–4B Model

**Question:** For GRPO + LoRA fine-tuning of a 3–4B model with vLLM doing K rollouts per
prompt, what VRAM is actually needed and what is the cheapest way to run it? Break down
VRAM by component (base weights, LoRA, optimizer, activations, vLLM KV-cache for K
concurrent generations sharing the GPU). Provide a GPU fit table for 16/24/40/80 GB.
List cheapest cloud options with mid-2026 prices. Give concrete knobs to minimize cost
and a recommended cheapest-viable starting config.

**TL;DR:**
- A Qwen2.5-3B-Instruct with QLoRA (4-bit base) + GRPO at K=4, max_len=512, batch=1
  needs roughly **12–16 GB** peak VRAM on a single GPU; a 24 GB RTX 4090 fits
  comfortably with headroom for vLLM colocated.
- GRPO uses **2–3× more VRAM than SFT** because each step generates K completions;
  those completions (and reference log-probs) must live in memory during the backward
  pass.
- The two viable single-GPU architectures are: **colocated vLLM** (vLLM takes ~30% of
  GPU memory; trainer uses the rest) or **disaggregated** (vLLM on a separate GPU or
  process; trainer sees full VRAM but needs a second GPU).
- **QLoRA (NF4 base) is the single biggest lever**: 4-bit quantization cuts base weight
  storage by ~75% and pushes optimizer states onto LoRA params only (a few hundred MB).
- Cheapest viable cloud option is **Vast.ai/RunPod community RTX 4090 at ~$0.20–0.35/hr
  spot** for a proof-of-pipeline run; Kaggle T4×2 (free, 32 GB combined) is viable for
  smoke tests at K=4, shorter context.
- A proof-of-pipeline run (100 steps, tiny dataset slice) costs under **$1–2** on a
  spot 4090; a 750-step full experiment costs roughly **$5–15** depending on provider
  and context length.

---

## VRAM Budget Breakdown

### Component-by-component (Qwen2.5-3B-Instruct, bf16/fp16 base)

| Component | Full bf16 | QLoRA NF4 base | Notes |
|---|---|---|---|
| Base model weights | ~6 GB | ~2 GB | 3B params × 2 bytes vs × 0.5 bytes (NF4) |
| Reference model (frozen copy) | ~6 GB | ~2 GB | GRPO requires a reference policy for KL. With LoRA you can share base weights + disable adapter for ref pass — saves the full copy. TRL supports `ref_model=None` + `beta=0` or shared-base trick. |
| LoRA adapter weights (r=16, ~10M params) | ~0.04 GB | ~0.04 GB | Tiny; negligible |
| LoRA gradients | ~0.04 GB | ~0.04 GB | Same size as adapter weights |
| LoRA optimizer states (AdamW fp32, 2× per param) | ~0.08 GB | ~0.08 GB | Only LoRA params → tiny. Full-param AdamW on 3B = ~24 GB; LoRA r=16 ≈ 80 MB |
| Activations (with gradient checkpointing) | ~1–3 GB | ~1–2 GB | Recomputed on backward; scales with batch×seq_len. Without grad ckpt, can be 4–8× larger. |
| GRPO rollout buffer (K=4, max_len=512, token IDs + log-probs only) | ~0.1–0.3 GB | ~0.1–0.3 GB | Token IDs = int32; log-probs = fp32. G × T × 4 bytes each. 4 × 512 × 8 bytes ≈ 16 MB. Negligible. |
| vLLM KV cache (colocated, 30% GPU reservation) | 4.8 GB on 16 GB GPU | 7.2 GB on 24 GB GPU | vLLM pre-allocates `gpu_memory_utilization` fraction; default 0.9, set to 0.3–0.5 for colocate. |
| Framework overhead (CUDA contexts, buffers) | ~0.5–1 GB | ~0.5–1 GB | PyTorch + CUDA runtime baseline. |

**KV cache formula (for sizing reference):**

```
KV_bytes_per_token = 2 × num_layers × num_kv_heads × head_dim × bytes_per_element
```

For Qwen2.5-3B (28 layers, 8 GQA KV heads, head_dim=128, bf16=2 bytes):
```
= 2 × 28 × 8 × 128 × 2 = 114,688 bytes ≈ 0.11 MB per token
```

For K=4 rollouts × 512 tokens each = 2048 tokens in flight:
```
KV cache = 2048 × 0.11 MB ≈ 225 MB
```

This is small. vLLM's pre-allocation overhead dominates (it reserves a block pool upfront),
not the per-token math. Tune `gpu_memory_utilization` down to 0.3–0.4 when colocating.

### Consolidated peak VRAM estimates

| Config | Peak VRAM (est.) |
|---|---|
| Full bf16 GRPO, no grad ckpt, K=4, max_len=512, batch=1 | ~22–26 GB |
| Full bf16 GRPO, grad ckpt ON, K=4, max_len=512, batch=1 | ~16–20 GB |
| QLoRA NF4, grad ckpt ON, K=4, max_len=512, batch=1 | ~10–14 GB |
| QLoRA NF4, grad ckpt ON, K=4, max_len=512, batch=1, vLLM colocated (0.35 util) | ~14–18 GB |
| QLoRA NF4, grad ckpt ON, K=8, max_len=1024, batch=1 | ~16–22 GB |

Ranges reflect uncertainty in activation sizes and framework variance. Treat lower bound
as optimistic (Unsloth), upper bound as vanilla TRL.

**Key data point:** Oxen.ai tested 1B Llama 3.2 with GRPO+LoRA at K=4, batch=1 on a
16 GB RTX 3080 and it fit. A 3B model is ~3× the weights, so 24 GB is the comfortable
baseline. Unsloth's "Efficient GRPO" cuts activation memory ~90% vs naive TRL, enabling
significantly longer contexts on the same GPU.

---

## Will It Fit? GPU Fit Table

| GPU | VRAM | Full bf16, K=4, max_len=512 | QLoRA NF4, K=4, max_len=512 | QLoRA NF4, K=4, max_len=1024 | Notes |
|---|---|---|---|---|---|
| **RTX 3080/3090 Ti** | 16 GB | NO (tight/OOM on 3B) | YES (marginal, ~13–15 GB) | RISKY (~14–17 GB) | Works for 1B; 3B needs QLoRA+grad ckpt |
| **RTX 4090 / RTX 3090** | 24 GB | RISKY (may OOM) | YES (comfortable, ~14 GB used) | YES (~18 GB used) | Sweet spot for single-GPU 3–4B GRPO |
| **A10G / L40S** | 24 GB (A10G), 48 GB (L40S) | YES (A10G marginal, L40S comfortable) | YES | YES | Cloud workhorse; A10G at 24 GB same as 4090 |
| **A100 40GB** | 40 GB | YES (comfortable) | YES | YES, up to ~2K tokens | Solid headroom for K=8 or longer context |
| **A100 80GB** | 80 GB | YES (abundant) | YES | YES, up to 4K+ tokens | Can run reference model separately; K=16 viable |
| **H100 / H200** | 80–141 GB | YES | YES | YES, very long context | Not needed for 3–4B |
| **Kaggle T4×2 (free)** | 2×16=32 GB combined | RISKY (tensor parallel needed) | YES (K=4, max_len≤512) | RISKY | Free 30 hr/wk; sessions up to 9 hr; good for smoke tests |
| **Colab T4 (free)** | 16 GB | NO for 3B | MARGINAL for 3B K=2 | NO | Unreliable quota; idle timeouts; not recommended for training |
| **Colab A100 (Pro)** | 40 GB | YES | YES | YES | ~$9.99/100 CU; ~7 hr/100 CU on A100 |

**Verdict for curate-mcp:** A **24 GB RTX 4090 (spot, ~$0.20–0.35/hr)** is the cheapest
reliable single-GPU choice. Kaggle T4×2 is viable for free smoke tests at K=4, max_len≤512.

---

## Cheapest Cloud Options (mid-2026 prices)

Prices are approximate spot/community rates as of June 2026. They fluctuate; always check
live dashboards before booking.

| GPU | VRAM | Provider | Spot/Community $/hr | On-demand $/hr | Notes |
|---|---|---|---|---|---|
| **RTX 4090** | 24 GB | Vast.ai | $0.08–0.35 | $0.35–0.55 | Lowest floor; variable host reliability |
| **RTX 4090** | 24 GB | RunPod community | $0.20–0.34 | $0.34–0.50 | More reliable hosts; per-second billing |
| **RTX 4090** | 24 GB | Salad | $0.18 | $0.18 | Distributed; longest queue times |
| **L40S** | 48 GB | RunPod | $0.60–0.79 | $0.79–0.89 | 2× VRAM of 4090; good for K=8 or 4B |
| **A10G** | 24 GB | AWS spot (g5.xlarge) | ~$0.50–0.70 | ~$1.00–1.20 | NVIDIA data center GPU; enterprise reliability |
| **A100 40GB** | 40 GB | Vast.ai | $0.50–0.80 | $0.80–1.20 | Significantly more headroom for 4B at K=8 |
| **A100 80GB** | 80 GB | Spheron | $0.60 spot | $1.07 | Best $/VRAM for 80 GB; limited availability |
| **A100 80GB** | 80 GB | Vast.ai | $0.67–1.00 | $1.00–1.50 | Wide availability; check reliability tier |
| **T4×2 (Kaggle)** | 32 GB total | Kaggle | **FREE** | N/A | 30 hr/wk quota; 9 hr/session; good for smoke tests |
| **T4 (Colab)** | 16 GB | Google Colab free | **FREE** | N/A | Unreliable; ~15–30 hr/wk; aggressive idle timeout |
| **A100 (Colab Pro)** | 40 GB | Google Colab | ~$1.40/hr equiv | pay-as-you-go | $9.99/100 CU; ~7 hr A100 time |

**Estimated proof-of-pipeline run cost (100 steps, 3B model, spot 4090 at $0.30/hr):**
- At ~750 steps/24 hr training time (from literature), 100 steps ≈ 3.2 hr → **~$1.00**
- Full 750-step run ≈ **~$7.20** on spot 4090

---

## Knobs to Cut Cost

Listed roughly from highest to lowest impact:

1. **QLoRA (NF4 base quantization):** Cuts base weight VRAM ~75%. Enables 3B on 16 GB; enables
   4B comfortably on 24 GB. Use `load_in_4bit=True` with Unsloth or bitsandbytes.

2. **Gradient checkpointing:** Trades 20–30% compute for large activation memory savings.
   Always on for GRPO. `gradient_checkpointing=True` in TrainingArguments.

3. **Reduce K (num_generations):** Each generation multiplies rollout memory. K=4 is the
   minimum for stable GRPO variance estimation. Do not go below 4; above 8 gives
   diminishing returns on 3–4B. Start at K=4.

4. **Reduce max_seq_length:** GRPO activation memory scales with seq_len². Start at 512;
   go to 1024 only after the pipeline is validated. vLLM KV cache also shrinks.

5. **Batch size = 1 + gradient accumulation:** GRPO is inherently slow (generate → score
   → backward). batch=1 with grad_accum=4–8 keeps memory flat while giving effective
   batch diversity.

6. **LoRA rank r:** r=8 vs r=16 barely changes optimizer memory (both tiny vs base weights).
   LoRA is not the bottleneck — base weights and activations are. Use r=16 or r=32 for
   better expressivity without meaningful VRAM cost.

7. **8-bit optimizer (AdamW8bit or paged_adamw_8bit):** Halves optimizer state size.
   Only matters if doing full-param fine-tuning (not LoRA). With LoRA the optimizer is
   already tiny, so this is low priority.

8. **Disaggregated vLLM (separate GPU):** Eliminates vLLM KV cache from trainer GPU.
   Costs a second GPU (~$0.30–0.35/hr extra). Better for K=8 or max_len=1024+. Not needed
   for a proof-of-pipeline run.

9. **Fewer training steps:** A pipeline proof only needs 50–200 steps. Full convergence
   needs 500–2000. Validate the loop first; scale steps only after confirming rewards
   move.

10. **Smaller model (1.5B vs 3B):** Qwen2.5-1.5B-Instruct loads in ~3 GB at NF4 and
    runs GRPO on 8–10 GB. Use this for the initial smoke test; scale up once the loop
    is verified.

---

## Recommendations for curate-mcp (Concrete Cheapest-Viable Config)

### Phase 1: Smoke test (free, no spend)

```
GPU:           Kaggle T4×2 (free, 32 GB combined) or Colab T4 (16 GB)
Model:         Qwen2.5-1.5B-Instruct (NF4 QLoRA)
K:             4
max_seq_len:   256 (prompt) + 256 (completion) = 512
batch:         1, grad_accum=4
LoRA:          r=16, alpha=32, target_modules=all-linear
vLLM:          colocated, gpu_memory_utilization=0.35
steps:         50–100
Goal:          Confirm rollout loop runs; reward function returns non-NaN values
Cost:          $0
```

### Phase 2: Proof of pipeline (minimal spend)

```
GPU:           RTX 4090 24GB, spot on Vast.ai or RunPod (~$0.20–0.34/hr)
Model:         Qwen2.5-3B-Instruct (NF4 QLoRA via Unsloth)
K:             4
max_seq_len:   512 prompt + 512 completion
batch:         1, grad_accum=8
LoRA:          r=16, alpha=32, all-linear targets, gradient_checkpointing=True
vLLM:          colocated on same GPU, gpu_memory_utilization=0.4
optimizer:     paged_adamw_8bit (extra safety margin)
steps:         200–500
W&B:           Log reward/step; confirm reward signal rises
Expected VRAM: ~14–16 GB used of 24 GB
Expected cost: 200 steps ≈ ~$0.50–1.50 depending on throughput
```

### Phase 3: First real training run (still cheap)

```
GPU:           RTX 4090 24GB spot OR A100 40GB spot (~$0.60–0.80/hr)
Model:         Qwen2.5-3B-Instruct or Qwen3-4B (NF4 QLoRA)
K:             4–6
max_seq_len:   512 prompt + 786 completion (matching Oxen.ai baseline)
batch:         1, grad_accum=8
steps:         750 (≈24 hr on 4090; literature baseline)
Cost:          ~$7–20 depending on GPU and spot availability
```

**Key config snippet (TRL + Unsloth):**

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    load_in_4bit=True,
    max_seq_length=1024,
)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=32,
    target_modules="all-linear",
    use_gradient_checkpointing="unsloth",  # Unsloth's efficient implementation
)
# GRPOConfig:
#   num_generations=4, max_completion_length=512,
#   per_device_train_batch_size=1, gradient_accumulation_steps=8,
#   use_vllm=True, vllm_gpu_memory_utilization=0.4,
#   optim="paged_adamw_8bit"
```

---

## Open Questions / Risks

1. **Actual peak VRAM for 3B GRPO is uncertain:** Most published numbers are for 1B, 7B,
   or 8B. The 3B/4B range has limited community benchmarks. Treat 14–18 GB as a working
   estimate; run `nvidia-smi` during first steps to calibrate.

2. **vLLM colocate memory stability:** The `vllm_mode="colocate"` path in TRL is newer
   (added 2024–2025). The 30% GPU memory claim comes from TRL's blog post but exact
   numbers vary by vLLM version and batch size. May need to tune `vllm_gpu_memory_utilization`
   empirically (0.3–0.5 range).

3. **Kaggle T4×2 tensor parallelism complexity:** Running a model across two T4s with
   vLLM requires `tensor_parallel_size=2`. More setup complexity than single-GPU.
   Kaggle is better for 1.5B single-T4 smoke tests.

4. **Spot interruption during training:** Spot instances can be preempted. Use checkpoint
   saving every 25–50 steps (`save_steps=25`) and resume from checkpoint. TRL's
   GRPOTrainer supports this. Trainer GPU cannot be spot in the disaggregated setup
   (only rollout workers can).

5. **Unsloth license (AGPL):** Unsloth's memory savings are significant but its license
   may be a concern for commercial use downstream. For a learning project this is not
   an issue; note it for any productionization.

6. **QLoRA training quality vs full bf16 LoRA:** QLoRA introduces quantization noise in
   the base weights. For a proof-of-pipeline this is irrelevant. For a final model, bf16
   LoRA on a 24 GB GPU (using grad checkpointing) is preferred — but requires ~18–22 GB
   peak, leaving less headroom. Test QLoRA first; upgrade if quality is poor.

7. **vLLM version compatibility with TRL:** TRL's `use_vllm=True` integration requires
   specific vLLM versions. Pin versions in requirements. Check TRL changelog for the
   minimum vLLM version supporting your GRPOTrainer version.

8. **MCP multi-turn rollouts vs GSM8K single-turn:** This project generates multi-turn
   tool-use trajectories, not single responses. Multi-turn rollouts require custom
   `generate_fn` logic in TRL. Sequence lengths will be longer than single-turn
   benchmarks (tool call + result + next turn). Budget 1024–2048 total tokens per
   trajectory when sizing; not 512. This shifts the sweet spot to A100 40GB or 4090
   at reduced K.

---

## Sources

- [GRPO VRAM Requirements For the GPU Poor | Oxen.ai](https://www.oxen.ai/blog/grpo-vram-requirements-for-the-gpu-poor) — experiments on 0.5B–14B models, 16 GB RTX 3080 baseline
- [Memory Efficient RL | Unsloth Documentation](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/memory-efficient-rl) — Unsloth GRPO memory breakdown, 80GB reference config, Qwen3-4B T4 result
- [No GPU left behind: Co-located vLLM in TRL | HuggingFace Blog](https://huggingface.co/blog/vllm-colocate) — vLLM colocate architecture, 30% GPU reservation, 1.26–1.73× throughput gains
- [GRPO Fine-Tuning on GPU Cloud | Spheron Blog](https://www.spheron.network/blog/grpo-fine-tuning-gpu-cloud/) — VRAM formula, 7B/32B/70B fit tables, disaggregated pricing breakdown
- [GRPO Trainer | HuggingFace TRL Docs](https://huggingface.co/docs/trl/grpo_trainer) — official trainer reference, vLLM integration config
- [vLLM Integration | HuggingFace TRL Docs](https://huggingface.co/docs/trl/vllm_integration) — separate server vs colocate modes
- [GPU Cloud Pricing Comparison 2026 | Spheron Blog](https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/) — A100, L40S, 4090 pricing across providers
- [RTX 4090 Cloud Pricing | GetDeploying.com](https://getdeploying.com/gpus/nvidia-rtx-4090) — live aggregated 4090 pricing, $0.07–1.61/hr range, average spot $0.33/hr
- [RunPod GPU Cloud Pricing](https://www.runpod.io/pricing) — community cloud and secure cloud rates
- [Vast.ai Pricing](https://vast.ai/pricing) — marketplace rates (variable, check live)
- [Kaggle Free GPU Weekly Limits](https://www.kaggle.com/general/108481) — 30 hr/wk, T4×2 available, 9 hr sessions
- [Google Colab GPU Guide | Hivenet](https://www.hivenet.com/post/google-colaboratory-gpu-complete-guide-to-free-cloud-gpu-access-and-limitations) — free T4 limits, Pro compute unit pricing
- [KV Cache Memory Calculation for LLMs | Lyceum Technology](https://lyceum.technology/magazine/kv-cache-memory-calculation-llm/) — KV cache per-token formula derivation
- [Inside vLLM KV Cache | Medium / Shankar Ravi](https://medium.com/@shankar_ravi_v/inside-vllm-kv-cache-what-actually-happens-to-gpu-memory-82feea553b10) — vLLM memory allocation mechanics
- [Fine-Tune LLMs with LoRA and QLoRA: 2026 Guide | DEV Community](https://dev.to/jangwook_kim_e31e7291ad98/fine-tune-llms-with-lora-and-qlora-2026-guide-33lf) — QLoRA memory reduction formula
- [Long-context GRPO | Unsloth Blog](https://unsloth.ai/blog/grpo) — 90% activation VRAM reduction claim, H100 benchmarks

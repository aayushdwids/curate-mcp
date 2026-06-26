# LoRA, PEFT, and QLoRA for Beginners

**Question:** Explain LoRA (Low-Rank Adaptation) and PEFT for an ML beginner. Cover the
math, module targeting, typical hyperparameters, QLoRA (4-bit NF4 + LoRA), VRAM
comparisons, HF PEFT/TRL integration, vLLM serving, and gotchas when combining LoRA +
GRPO + vLLM rollouts.

**TL;DR:**

- LoRA freezes the base model and injects small trainable matrices into selected linear
  layers; the math is `W_new = W_frozen + (alpha/r) * B * A`, where `r` is the rank
  (e.g. 16) and only `B` and `A` are trained — typically < 1% of total parameters.
- QLoRA layers on top: the base model is loaded in 4-bit NF4 (quantized, frozen), and
  only the BF16 LoRA adapter matrices are updated, slashing VRAM by ~75% vs BF16 full
  fine-tuning.
- For a 3–4B model: full fine-tuning needs ~24–30 GB VRAM; LoRA (BF16 base) needs
  ~10–14 GB; QLoRA (4-bit base + BF16 adapters) needs ~4–6 GB — feasible on a 12–16 GB
  consumer GPU.
- HF PEFT + TRL's `GRPOTrainer` integrate cleanly via a `peft_config` argument; use
  learning rate ~10x the full fine-tuning baseline (e.g. `1e-5` for GRPO + LoRA).
- vLLM can serve LoRA adapters directly at inference time with `enable_lora=True`; for
  serving a single adapter, merge it first (`merge_and_unload()`) to avoid overhead.
- There is a known open issue (TRL #3108, March 2025): `sync_ref_model=True` is
  incompatible with LoRA in `GRPOTrainer` — use the default (adapter-disable-for-ref)
  strategy or set `sync_ref_model=False`.
- Combining GRPO + vLLM + LoRA + bitsandbytes quantization simultaneously has multiple
  reported instability issues (hangs after a few iterations); prefer LoRA without 4-bit
  if using vLLM colocated rollouts, or use QLoRA only for non-vLLM rollout modes.

---

## 1. What Is PEFT?

**Parameter-Efficient Fine-Tuning (PEFT)** is the umbrella for techniques that adapt a
pre-trained model to a new task by training only a tiny fraction of parameters rather
than all of them. This is crucial when you cannot afford to store or train gigabyte-scale
gradient tensors.

Common PEFT methods:
| Method | Trainable params | Memory cost | Best for |
|---|---|---|---|
| Full fine-tuning | 100% | Very high | Highest quality, unlimited VRAM |
| LoRA | ~0.1–1% | Low | General fine-tuning |
| QLoRA | ~0.1–1% | Very low | Consumer GPU fine-tuning |
| Prompt tuning | ~0.001% | Minimal | Large frozen models, many tasks |

HuggingFace's [`peft`](https://github.com/huggingface/peft) library is the standard
implementation and is fully integrated into TRL.

---

## 2. LoRA Math — How It Works

### The Core Idea

A transformer contains many weight matrices `W` (shape `d × k`). Full fine-tuning
trains every element of every `W`. LoRA instead decomposes the **weight update** into a
product of two small matrices:

```
ΔW = B × A
```

- `A` has shape `r × k` (the "down-projection")
- `B` has shape `d × r` (the "up-projection")
- `r` is the **rank**, e.g. r = 8, 16, 32, 64 — much smaller than d or k

The adapted weight at inference is:
```
W_new = W_frozen + (alpha / r) * B * A
```

During training `W_frozen` stays frozen (requires no gradient); only `A` and `B` are
updated. `A` is initialized from a random Gaussian; `B` is initialized to zero, so at
the start of training `ΔW = 0` and the model behaves identically to the base model.

### Why It Saves Memory

For a linear layer `d=4096, k=4096` (common in a 3B model):
- Full FT stores `4096 × 4096 = 16.7M` parameters (gradients + optimizer states)
- LoRA with `r=16` stores `16 × 4096 + 4096 × 16 = 131K` trainable parameters — a 128x
  reduction in trainable weight count

### The Alpha Scaling Factor

`alpha / r` is a scaling factor that prevents the LoRA update from overwhelming the
frozen weights. Common convention: `alpha = 2 * r` gives a scaling of 2.0. Some
practitioners set `alpha == r` (scaling = 1.0) or use **RSLoRA** (`use_rslora=True`)
which scales by `1/sqrt(r)` instead of `1/r` — more stable at higher ranks.

---

## 3. Which Modules to Target

LoRA can be applied to any linear (`nn.Linear`) layer. In transformers, the most
impactful targets are:

| Target set | Modules | Trade-off |
|---|---|---|
| Minimal | `q_proj`, `v_proj` | Fewest params, most memory efficient |
| Attention-only | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Good balance |
| All linear | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` | Best quality, more VRAM |

For **MCP tool-calling** (the curate-mcp goal), it is common to also include the MLP
feed-forward layers (`gate_proj`, `up_proj`, `down_proj`) because these layers encode
function-call patterns and structured output formats.

---

## 4. Typical LoRA Hyperparameters

| Hyperparameter | Typical range | Notes |
|---|---|---|
| `r` (rank) | 8, 16, 32, 64 | Higher = more capacity + VRAM; r=16 is a safe default |
| `lora_alpha` | 16, 32 (= 2r) | Set alpha = 2r for scaling 2.0; or use RSLoRA |
| `lora_dropout` | 0.05–0.10 | Regularisation on adapter layers |
| `target_modules` | See table above | All-linear is recommended for tool-use tasks |
| `bias` | `"none"` | Rarely train biases; keeps adapter size minimal |
| `task_type` | `"CAUSAL_LM"` | For decoder-only language models |
| Learning rate (GRPO) | `1e-5` | ~10x the full fine-tuning GRPO baseline of `1e-6` |

---

## 5. QLoRA — 4-bit Base + LoRA Adapters

### What It Adds

QLoRA (Dettmers et al., 2023 — arXiv 2305.14314) extends LoRA with three innovations:

1. **NF4 (Normalized Float 4):** A 4-bit data type theoretically optimal for normally
   distributed (pretrained) weights. Better than naive INT4 for model quality.
2. **Double quantization:** Quantizes the quantization constants themselves, saving an
   additional ~0.4 bits per parameter.
3. **Paged optimizers:** Uses `bitsandbytes` to page optimizer state to CPU RAM during
   memory spikes, preventing OOM crashes.

### How the Precision Hierarchy Works

```
Base model weights:    4-bit NF4  (frozen — never trained)
Quantization metadata: 8-bit FP8  (frozen)
LoRA adapter (A, B):   BF16       (trained)
Optimizer states:      BF16/FP32  (paged to CPU if needed)
```

The key insight: compute happens in BF16 even though storage is NF4. The base model is
dequantized on the fly during the forward pass.

### BitsAndBytesConfig for QLoRA

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # Use NF4, not FP4
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,     # Extra ~0.4-bit savings
)

model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B-Instruct",
    quantization_config=bnb_config,
    device_map="auto",
)
```

---

## 6. VRAM Math for a 3–4B Model

Rough estimates (actual numbers vary by batch size, sequence length, gradient
checkpointing):

| Setup | Base weights | Gradients | Optimizer (AdamW) | Approx total |
|---|---|---|---|---|
| Full FT (BF16) | ~6–8 GB | ~6–8 GB | ~12–16 GB (2× weights) | **~24–32 GB** |
| LoRA (BF16 base, r=16, attn only) | ~6–8 GB | ~0.2 GB | ~0.4 GB | **~8–12 GB** |
| LoRA (BF16 base, r=16, all-linear) | ~6–8 GB | ~0.5 GB | ~1 GB | **~10–14 GB** |
| QLoRA (4-bit base, r=16, all-linear) | ~2–3 GB | ~0.5 GB | ~1 GB (paged) | **~4–6 GB** |

**Rule of thumb** (from VRLA Tech, 2026):
- A 3B model needs ~6 GB in BF16 just for weights (`params × 2 bytes`).
- In 4-bit NF4 that drops to ~1.75 GB for weights.
- AdamW adds ~2× the trainable-param count in FP32 optimizer state.
- Add 10–20% for activations + KV cache during rollout.

For GRPO specifically: you also need to store log-probabilities for the old policy and
(if no LoRA) a reference model copy, roughly doubling the model memory. With LoRA, the
reference is obtained by disabling the adapter (free), saving that second copy.

---

## 7. HF PEFT + TRL GRPOTrainer Integration

### The Minimal Integration Pattern

```python
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

training_args = GRPOConfig(
    learning_rate=1e-5,   # 10x the full-FT GRPO default of 1e-6
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    output_dir="./outputs/grpo-lora",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-3B-Instruct",  # model name or loaded model
    args=training_args,
    train_dataset=dataset,
    reward_funcs=reward_functions,
    peft_config=peft_config,            # PEFT is wired here
)
trainer.train()
```

TRL wraps the model in a `PeftModel` automatically when `peft_config` is provided.

### Reference Model With LoRA

When LoRA is active, `GRPOTrainer` sets `self.ref_model = None`. Instead, it temporarily
**disables the LoRA adapters** to get the base (reference) model's log-probabilities
during the KL term computation. This is memory-efficient (no second copy) but means:
- `sync_ref_model=True` is currently broken with LoRA (TRL issue #3108, open as of June
  2026). **Do not set `sync_ref_model=True` when using PEFT.**
- The effective reference is always the original pre-trained base — you cannot start
  from an SFT checkpoint and use that as the reference while LoRA-training on top (at
  least not out of the box with current TRL).

### Adapter Merging

After training, to produce a single merged model (for easier serving):

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = PeftModel.from_pretrained(base, "./outputs/grpo-lora/final")
merged = model.merge_and_unload()          # Returns plain AutoModelForCausalLM
merged.save_pretrained("./outputs/merged")
```

---

## 8. Using LoRA Adapters With vLLM

### Loading Adapters at Inference Time (Without Merging)

vLLM supports loading unmerged LoRA adapters at runtime, which is useful when serving
multiple adapters from a single base:

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

llm = LLM(model="Qwen/Qwen2.5-3B-Instruct", enable_lora=True)

outputs = llm.generate(
    prompts,
    SamplingParams(temperature=0.0, max_tokens=512),
    lora_request=LoRARequest(
        "my_adapter",           # adapter name (str)
        1,                      # unique integer ID
        "./outputs/grpo-lora/final"  # path to adapter dir
    ),
)
```

Required files in the adapter directory: `adapter_config.json` and
`adapter_model.safetensors`.

### Launching a vLLM Server With LoRA

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
    --enable-lora \
    --lora-modules my-adapter=./outputs/grpo-lora/final \
    --max-lora-rank 16
```

### Gotchas With vLLM + LoRA

- `--max-lora-rank` must match (or exceed) the rank used during training.
- All adapters loaded into a single vLLM instance must share the same base model and
  dtype.
- vLLM's LoRA support requires models with standard QKV/MLP naming (Llama, Mistral,
  Qwen, Phi-3, Gemma are supported; non-standard architectures may not be).
- If you trained with QLoRA (4-bit NF4), you **cannot** directly use the adapter in
  standard vLLM LoRA mode — vLLM does not support bitsandbytes-quantized base models
  in its LoRA path. You must first merge and save in BF16 or use a separate inference
  quantization approach (e.g. AWQ/GPTQ).
- For single-adapter serving with no need for dynamic switching: use
  `model.merge_and_unload()` and serve the merged model. Zero overhead, broadest
  compatibility.

---

## 9. Recommendations for curate-mcp (LoRA Config for a 3–4B Model Under GRPO)

### Recommended Starting Config

```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,              # 2x rank — standard starting point
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # Include MLP layers: MCP tool-calling is a function-format task
    # that benefits from MLP adaptation, not just attention
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)
```

**GRPO learning rate:** `1e-5` (10x the full-FT GRPO default of `1e-6`).

### Hardware Tier Decision

| Scenario | Recommendation |
|---|---|
| GPU with >= 16 GB VRAM | LoRA in BF16, r=16, all-linear |
| GPU with 8–12 GB VRAM | QLoRA (4-bit NF4 base + BF16 LoRA), r=16 |
| CPU only / smoke-test | QLoRA (4-bit) or load in 8-bit, tiny batch |

### vLLM Rollout Strategy

- If using vLLM for rollout generation (fastest): use **LoRA only** (no bitsandbytes
  quantization on the base), merge the adapter weights into a BF16 copy that vLLM
  loads, or keep them unmerged if vLLM LoRA is working cleanly on your vLLM version.
- If vLLM + LoRA combination is unstable (see known issues), fall back to HF
  `transformers` generation for rollouts during the smoke-test phase.

### Do NOT Set `sync_ref_model=True` With LoRA

This is currently broken (TRL #3108). Leave it at the default (`False`). The adapter-
disable mechanism gives you a valid reference at zero extra cost for the baseline
experiment.

---

## 10. Open Questions / Risks

1. **QLoRA + vLLM compatibility gap (HIGH):** Training in QLoRA and then serving via
   vLLM requires a merge step to BF16 first. This adds disk I/O and a potential
   quality-check step. Plan for it explicitly in the pipeline.

2. **vLLM colocate + PEFT hangs (HIGH, open):** TRL issues #2698 and #3671 (2025)
   report hangs when combining `GRPOTrainer` with vLLM colocated mode and PEFT. This
   may be resolved in TRL versions released after March 2025 — check the TRL changelog
   before committing to this combo. *Uncertainty: status as of June 2026 is not
   confirmed.*

3. **Rank choice effects on RL stability (MEDIUM):** Higher rank gives more expressive
   power but also more optimizer noise early in training. Start with r=8 or r=16 for
   GRPO; increase only if reward plateau is observed.

4. **Alpha / RSLoRA:** At higher ranks (r >= 64), RSLoRA (`use_rslora=True`) is
   reportedly more stable than the default `alpha/r` scaling. Not critical for r=16.

5. **Adapter merge accuracy:** After `merge_and_unload()`, merged weights may differ
   from expected behavior if the base was loaded in 8-bit during training and merged
   into BF16. Always validate merged model outputs against training-time outputs on a
   sample before serving.

6. **`sync_ref_model` workaround timeline:** TRL issue #3108 was open as of March 2025.
   *Uncertain if fixed by June 2026.* Check `trl.__version__` and the issue tracker
   before use.

---

## Sources

- Hu, E. et al. **"LoRA: Low-Rank Adaptation of Large Language Models"** (2021).
  arXiv:2106.09685. <https://arxiv.org/abs/2106.09685>
- Dettmers, T. et al. **"QLoRA: Efficient Finetuning of Quantized LLMs"** (2023).
  arXiv:2305.14314. <https://arxiv.org/abs/2305.14314>
- HuggingFace TRL **PEFT Integration Docs** (current).
  <https://huggingface.co/docs/trl/en/peft_integration>
- HuggingFace **"Making LLMs even more accessible with bitsandbytes, 4-bit quantization
  and QLoRA"** (blog). <https://huggingface.co/blog/4bit-transformers-bitsandbytes>
- vLLM Docs **"LoRA Adapters"** (current). <https://docs.vllm.ai/en/latest/features/lora/>
- HuggingFace PEFT GitHub. <https://github.com/huggingface/peft>
- TRL GitHub Issue #3108 — *Sync Reference Model is incompatible with LoRA in GRPO*.
  <https://github.com/huggingface/trl/issues/3108>
- TRL GitHub Issue #2698 — *GRPO VLLM does not work with Lora*.
  <https://github.com/huggingface/trl/issues/2698>
- VRLA Tech — *"How Much VRAM Do You Need for LLM Fine-Tuning in 2026?"*
  <https://vrlatech.com/how-much-vram-do-you-need-for-llm-fine-tuning-in-2026/>
- Low-Rank Adaptation for Foundation Models: A Comprehensive Review (2025).
  arXiv:2501.00365. <https://arxiv.org/abs/2501.00365>

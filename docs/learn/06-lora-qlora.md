# Lesson 06 — LoRA and QLoRA: Fine-Tuning a 3B Model on One GPU

> **Prerequisites:** [03-grpo-vs-ppo.md](03-grpo-vs-ppo.md) — you need to know about GPU memory constraints.
> **Phase:** 3 (Training)

---

## The problem: 3B parameters × training costs = a lot of memory

A language model with 3 billion parameters in BF16 (2 bytes per parameter) takes ~6 GB
just to *hold* in GPU memory. But during training you need more:

- **Gradients:** another ~6 GB (same size as the weights)
- **Optimizer states (AdamW):** ~12 GB more (AdamW keeps two momentum terms per parameter)

Total for full fine-tuning: **~24–30 GB** just for a 3B model. That is the full VRAM
of a top-tier consumer GPU (RTX 4090 = 24 GB) before you even add the GRPO rollout
buffer and inference overhead.

**LoRA** solves this by making fine-tuning cheap. **QLoRA** makes it even cheaper.

---

## Fine-tuning vs LoRA: the adapter idea

Full fine-tuning modifies every single weight in the model. Imagine a 3B-parameter
model as a city of 3 billion light switches — full fine-tuning flips every switch.

LoRA says: **freeze the city; install a tiny panel of new switches on the side.**

Technically: instead of updating the large weight matrix `W` directly, LoRA adds a
small **update** to it:

```
W_effective = W_frozen + (alpha / r) × B × A
```

Where:
- `W_frozen` is the original weight, **never changed**
- `A` is a small matrix (shape: `rank × input_size`)
- `B` is another small matrix (shape: `output_size × rank`)
- `r` (rank) is tiny — e.g. 16, versus 4096 for the full layer dimension
- `alpha` is a scaling factor (usually `alpha = 2 × r`)

Only `A` and `B` are trained. At the start of training, `B` is zero, so the model
starts exactly where it was before any fine-tuning.

### The memory saving

For a layer where the weight matrix is 4096 × 4096:

| Approach | Trainable params | Memory for gradients + optimizer |
|---|---|---|
| Full fine-tuning | 16.8 million | ~135 MB for this layer |
| LoRA (r=16) | 0.13 million | ~1 MB for this layer (a 128× reduction) |

Across a whole 3B model, LoRA with rank 16 reduces trainable parameters to roughly
10–15 million — well under 1% of the total. Optimizer states shrink from ~24 GB to
~0.5 GB.

---

## Which layers get LoRA adapters?

LoRA can be attached to any linear layer. In a transformer the key ones are:

```
Attention layers:  q_proj, k_proj, v_proj, o_proj
MLP/feed-forward:  gate_proj, up_proj, down_proj
```

For **tool-calling** tasks (our goal), including the MLP layers matters — they encode
structured output patterns like JSON. The research note recommends targeting all linear
layers:

```python
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj"]
```

---

## QLoRA: the further step (4-bit base model)

LoRA still stores the frozen base model in BF16, which is ~6 GB for a 3B model.
**QLoRA** (Quantized LoRA) compresses the base weights to 4-bit using a format called
**NF4** (Normalized Float 4):

```
Full BF16 weights:  3B × 2 bytes   = ~6 GB
NF4 4-bit weights:  3B × 0.5 bytes = ~1.5 GB
```

That is a 75% reduction in base model storage.

The key trick: the base model is only stored in 4-bit. When a layer needs to compute
a forward or backward pass, it is **dequantized on the fly** to BF16. The LoRA adapter
layers are always stored and trained in BF16.

### The precision hierarchy in QLoRA

```
Layer type            │ Storage precision │ Compute precision
──────────────────────┼───────────────────┼──────────────────
Base model weights    │  4-bit NF4        │  BF16 (dequant on use)
LoRA adapter (A, B)   │  BF16             │  BF16
Optimizer states      │  BF16/FP32        │  (paged to CPU if needed)
```

### Memory comparison for a 3B model

| Setup | Approx peak VRAM |
|---|---|
| Full fine-tuning BF16 (no LoRA) | ~24–30 GB |
| LoRA (BF16 base, r=16, all-linear) | ~10–14 GB |
| QLoRA (NF4 base, r=16, all-linear) | ~4–6 GB |
| QLoRA + GRPO (K=4, max_len=512) | ~12–16 GB |

GRPO adds overhead because you are generating K rollouts and holding their
log-probabilities during the backward pass. Even so, **a 24 GB RTX 4090 fits the full
GRPO + QLoRA training loop** with comfortable headroom.

---

## How LoRA helps GRPO specifically

GRPO needs two "models" in memory: the policy being trained and the frozen reference
for the KL penalty. With full weights, that doubles the VRAM.

With LoRA, the reference model is free: TRL's `GRPOTrainer` just **disables the LoRA
adapters** to get the base model's predictions, then re-enables them for training. The
base weights are already in memory. No second copy needed.

---

## Wiring it up in TRL

```python
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,       # 2 × r — standard scaling
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)

training_args = GRPOConfig(
    learning_rate=1e-5,  # 10× the full-FT default; LoRA needs a higher LR
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    output_dir="./outputs/grpo-lora",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-3B-Instruct",
    args=training_args,
    train_dataset=dataset,
    reward_funcs=reward_functions,
    peft_config=peft_config,   # ← LoRA wired here
)
trainer.train()
```

TRL wraps the model in a `PeftModel` automatically and handles all the
adapter-enable/disable logic for the KL computation.

One known gotcha: **do not set `sync_ref_model=True`** when using LoRA — it is
incompatible with the adapter-disable mechanism (TRL issue #3108, open as of June 2026).

---

## After training — merging the adapter

A trained LoRA checkpoint stores only the small `A` and `B` matrices alongside a
pointer to the base model. To produce a single merged model for serving:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
model = PeftModel.from_pretrained(base, "./outputs/grpo-lora/final")
merged = model.merge_and_unload()   # folds A and B into W in place
merged.save_pretrained("./outputs/merged")
```

The merged model is a plain transformer with no PEFT dependency — you can load it in
vLLM, HuggingFace Transformers, or any other inference engine.

---

## Our recommended starting config (smoke test)

Based on `docs/research/15-vram-cost-sizing.md`:

```
Model:      Qwen2.5-3B-Instruct
Quantize:   QLoRA (NF4 base, 4-bit)
LoRA rank:  r=16, alpha=32, all-linear targets
K:          4 completions per prompt
max_len:    512 tokens total
Batch:      1 + gradient_accumulation=8
GPU:        Kaggle T4×2 (free) for smoke test; RTX 4090 24GB for real run
vLLM:       colocated, gpu_memory_utilization=0.35
Est. VRAM:  ~14–16 GB used of 24 GB on 4090
```

---

## Key terms

| Term | Definition |
|---|---|
| PEFT | Parameter-Efficient Fine-Tuning — umbrella term for techniques that train a tiny fraction of parameters |
| LoRA | Low-Rank Adaptation — adds small trainable A, B matrices; freezes the base model |
| Rank (r) | The inner dimension of the LoRA matrices; controls how many parameters are trained |
| Alpha (α) | Scaling factor for the LoRA update: `alpha/r` multiplied against `B×A` |
| QLoRA | LoRA with the base model compressed to 4-bit NF4; reduces base weight storage ~75% |
| NF4 | Normalized Float 4 — a 4-bit data type optimised for normally distributed weights |
| Adapter | The small LoRA `A` and `B` matrices; stored separately from base weights |
| `merge_and_unload()` | PEFT method to fold LoRA adapters into the base weights for serving |
| Gradient checkpointing | Trade compute for memory: recompute activations on backward instead of storing them |
| `peft_config` | The argument in `GRPOTrainer` that enables LoRA |

---

## See also

- Research deep dive: [`../research/03-lora-peft.md`](../research/03-lora-peft.md)
- VRAM sizing: [`../research/15-vram-cost-sizing.md`](../research/15-vram-cost-sizing.md)
- Previous lesson: [05-composite-reward.md](05-composite-reward.md)

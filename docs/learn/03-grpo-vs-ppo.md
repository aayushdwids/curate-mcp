# Lesson 03 — GRPO vs PPO: Why We Use Group Relative Policy Optimization

> **Prerequisites:** [02-rlvr.md](02-rlvr.md) — you need to know what a reward is.
> **Phase:** 3 (Training)

---

## The problem: how do you teach a language model from rewards?

After RLVR gives us a reward number, we need an **RL algorithm** to update the model's
weights so it is more likely to generate high-reward outputs in the future.

The traditional choice is **PPO** (Proximal Policy Optimization). The problem: PPO
requires keeping four large models in GPU memory simultaneously. For a 3–4B parameter
model, that can mean 80+ GB of VRAM — multiple high-end GPUs.

**GRPO** (Group Relative Policy Optimization) solves this by being cleverer about how
it computes which actions were "better than average."

---

## PPO: the baseline (what GRPO is simplifying)

PPO learns from rewards by comparing each action to a *baseline*: "was this action
better or worse than I typically do?" That comparison is called an **advantage**.

To compute advantages at every token, PPO trains a separate **critic** (also called a
value model) — a second full-size neural network that estimates "how good is my
situation right now?" alongside the main model.

Result: PPO needs **four models in GPU memory at once**:

| Model | Role |
|---|---|
| Policy (πθ) | The model being trained |
| Reference (πref) | A frozen copy of the starting model |
| Reward model | A trained network that scores outputs |
| Critic / value model | A network estimating how good each state is |

For a 3B parameter model in BF16 (2 bytes per parameter), that is ~6 GB per model ×
4 = ~24 GB just for weights, before gradients or activations. On a single consumer GPU
this is painful or impossible.

---

## GRPO: the key insight

> You do not need a critic if you have multiple attempts at the same question.

Here is the analogy: imagine you are a teacher grading 8 students' answers to the same
question. Instead of knowing the "perfect score" for every word they wrote, you just
compare them to *each other*. The student who did better than average gets a thumbs up;
the one who did worse gets a thumbs down.

That is exactly what GRPO does:

### Step-by-step

1. **Sample K completions** from the current model for the same prompt.
   (e.g. K = 8 different attempts at the same migration task)

2. **Score each** using the reward function:
   `rewards = [r1, r2, r3, r4, r5, r6, r7, r8]`

3. **Compute advantages** — how much better/worse each attempt was, relative to the
   group average:
   ```
   advantage_i = (reward_i - mean(rewards)) / std(rewards)
   ```
   This is a z-score. Attempts above average get a positive advantage; below average
   get a negative advantage. The model will increase probability of positive-advantage
   attempts and decrease probability of negative ones.

4. **Update the model** using the clipped policy gradient (same formula as PPO), but
   using these group-relative advantages instead of the critic's estimates.

No critic model. No learned value function. Just statistics across K attempts.

---

## GRPO removes two of PPO's four models

| What PPO needs | What GRPO needs |
|---|---|
| Policy model | Policy model |
| Reference model | Reference model |
| Reward model | (not needed — we use RLVR's verifier instead) |
| Critic model | **(eliminated — replaced by group statistics)** |

Down from four to **two models**. Memory roughly halved. A 3–4B model with GRPO + LoRA
fits on a single 24 GB GPU.

---

## The KL penalty: keeping the model grounded

Without any constraint, RL training can push the model far from its starting point and
make it generate gibberish. GRPO adds a **KL divergence** penalty to prevent this.

**KL divergence** (KL = Kullback-Leibler) measures how far the current model has
drifted from the original (frozen reference model):

```
KL(current || reference) = how different the two distributions are
```

The penalty adds a small cost proportional to this drift. Default coefficient: `beta =
0.04`. This keeps the model grammatical and coherent even as it learns to call tools.

---

## Why this fits one GPU for curate-mcp

For our project (Qwen2.5-3B-Instruct, GRPO, LoRA):

| Component | Memory |
|---|---|
| Policy model (BF16 or 4-bit) | ~6 GB (BF16) or ~2 GB (NF4) |
| Reference = same weights, adapter disabled | 0 extra (LoRA trick) |
| LoRA adapter + optimizer states | ~0.5 GB |
| Activations + rollout buffer (K=4) | ~2–4 GB |
| **Total** | **~10–14 GB** |

An RTX 4090 (24 GB) handles this comfortably with room for the vLLM inference engine
running on the same card.

---

## Failure modes to know about

| Problem | What happens | Fix |
|---|---|---|
| Entropy collapse | Model gets stuck generating the same answer every time → K completions all identical → group advantage = 0 → no learning | Monitor entropy in W&B; use DAPO's clip-higher trick |
| Zero-gradient groups | All K attempts get reward 0.0 (or all 1.0) → std = 0 → advantage undefined | Start with easier tasks; use curriculum |
| Length bias | Standard GRPO divides loss by sequence length, penalising longer (more thoughtful) answers | Dr.GRPO or DAPO's token-level normalisation fixes this |

---

## The GRPO configuration we plan to use

```python
# GRPOConfig (TRL) — starting point for curate-mcp smoke test
num_generations = 4        # K: sample 4 completions per prompt
beta = 0.04                # KL coefficient (keep the model grounded)
learning_rate = 1e-5       # 10x the full-fine-tune default (adapter-only training)
per_device_train_batch_size = 1
gradient_accumulation_steps = 8
max_completion_length = 512  # total tokens across all turns
```

The `peft_config` (LoRA) is passed alongside — more on that in lesson 06.

---

## Key terms

| Term | Definition |
|---|---|
| RL algorithm | The update rule that changes model weights based on rewards |
| PPO | Proximal Policy Optimization — dominant RL algorithm before GRPO; needs 4 models |
| GRPO | Group Relative Policy Optimization — eliminates the critic; needs 2 models |
| Policy (πθ) | The model being trained; θ = its weights |
| Reference policy (πref) | Frozen copy of the start checkpoint; used for KL penalty |
| Advantage | How much better (or worse) an action was compared to a baseline |
| Critic / value model | In PPO: a network estimating future reward; eliminated in GRPO |
| K / num_generations | Number of completions sampled per prompt for group statistics |
| KL divergence | A measure of how different two probability distributions are |
| Entropy collapse | When the model becomes overconfident and stops exploring |
| DAPO | ByteDance's improved variant of GRPO with asymmetric clipping and dynamic sampling |
| z-score | (value - mean) / std — how many standard deviations above or below average |

---

## See also

- Research deep dive: [`../research/01-grpo-vs-ppo.md`](../research/01-grpo-vs-ppo.md)
- Next lesson: [04-multi-turn-rollouts.md](04-multi-turn-rollouts.md) — how the model and tools actually take turns

# GRPO vs PPO: Group Relative Policy Optimization for LLM RL

**Question:** Explain GRPO rigorously but accessibly for an RL beginner — covering the
objective, group-relative advantage computation, KL regularization, differences from PPO,
typical hyperparameters, known failure modes and variants (Dr.GRPO, DAPO), and its
connection to RLVR.

**TL;DR:**
- GRPO replaces PPO's learned critic/value network with a statistical baseline computed
  from a *group* of K completions sampled for the same prompt — advantages are just
  z-scores of the reward within that group.
- No critic model means ~half the GPU memory vs PPO; all four models (policy, reference,
  value, reward) in PPO shrink to two (policy + reference) in GRPO.
- A KL-divergence penalty keeps the trained policy close to a frozen reference model
  (the pre-trained base), replacing PPO's per-token reward-shaping approach.
- Invented in DeepSeekMath (arXiv 2402.03300, Feb 2024), scaled to DeepSeek-R1
  (arXiv 2501.12948, Jan 2025) as the backbone of RLVR on reasoning tasks.
- RLVR = the reward signal is *verifiable* (e.g., correctness check, format check, tool
  success) rather than a trained neural reward model — GRPO makes this viable at low
  memory cost.
- Key failure modes: entropy collapse (model becomes overconfident/repetitive), length
  bias from per-sequence normalization, zero-gradient samples when all K completions
  have identical reward; addressed by Dr.GRPO and DAPO.

---

## 1. Background: Why RL for LLMs?

After supervised fine-tuning (SFT), a language model learns to imitate examples but has
no feedback on *correctness*. Reinforcement learning (RL) lets the model improve by
trial-and-error: generate an answer, check it against a reward signal, update parameters
to make higher-reward answers more likely.

**RLVR (RL with Verifiable Rewards)** is a specific flavour where rewards come from a
deterministic verifier (math solver, code compiler, MCP tool response) rather than
another neural network. This removes the "reward model" from the loop and is central to
how DeepSeek-R1 and curate-mcp approach training.

---

## 2. PPO Recap (What GRPO Is Simplifying)

PPO (Proximal Policy Optimization, Schulman et al. 2017) is the dominant RL algorithm
for LLMs before GRPO. It requires:

| Component | Role | Cost |
|-----------|------|------|
| Policy model (πθ) | The model being trained | 1× model in memory |
| Reference model (πref) | Frozen copy of the start checkpoint | 1× model in memory |
| Reward model | Trained NN scoring outputs | 1× model in memory |
| Value/critic model | Estimates expected future reward per token | 1× model in memory |

Total: **4 models in GPU memory simultaneously**, often 4× the size of the base model.

### PPO Advantage Estimation (GAE)

PPO computes a per-token advantage using *Generalized Advantage Estimation (GAE)*:

```
A_t^GAE = sum_{l=0}^{inf} (gamma * lambda)^l * delta_{t+l}
where delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
```

This requires the critic `V` to produce a per-token value estimate, which must be
accurate or the advantage signal is noisy. Training the critic adds complexity and
memory.

### PPO Clipped Surrogate Objective

```
J_PPO(theta) = E[ min( r_t(theta) * A_t, clip(r_t(theta), 1-eps, 1+eps) * A_t ) ]
```

where `r_t(theta) = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t)` is the probability
ratio. The clip prevents updates that move the policy too far from `pi_theta_old`.

---

## 3. GRPO: The Core Idea

### Origin

GRPO was introduced in **DeepSeekMath** (Shao et al., Feb 2024, arXiv 2402.03300) to
make RL for mathematical reasoning feasible on less hardware. It was the engine behind
DeepSeek-R1-Zero achieving "aha moment" reasoning with pure RL (DeepSeek-R1,
arXiv 2501.12948, Jan 2025).

### Key Insight

The PPO value/critic model is just a *baseline* for advantage estimation — it helps
reduce variance. GRPO replaces the learned critic with a Monte Carlo baseline: **sample
K completions for the same prompt, then use the mean reward of that group as the
baseline**.

No separate critic model. No GAE. Just statistics.

### Step-by-Step: How GRPO Computes Advantages

1. **Sample the group.** For a prompt `q`, draw `G` (often called K) completions
   from the *old* policy: `{o_1, o_2, ..., o_G} ~ pi_theta_old(·|q)`

2. **Score each completion.** Run the reward function (or verifier) to get rewards
   `{r_1, r_2, ..., r_G}`.

3. **Normalize within the group** to get advantages:
   ```
   A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)
   ```
   This is a z-score. Completions above average get positive advantage; below-average
   get negative advantage. All tokens in completion `i` share the same advantage `A_i`.

4. **Update the policy** to increase probability of high-advantage completions, clipped
   to prevent large jumps.

### The GRPO Objective (Full Formula)

```
J_GRPO(theta) = E_{q~D, {o_i}~pi_theta_old} [
  (1/G) * sum_{i=1}^G (1/|o_i|) * sum_{t=1}^{|o_i|} (
    min(r_t * A_i, clip(r_t, 1-eps, 1+eps) * A_i)
    - beta * D_KL^(t)
  )
]
```

Where:
- `r_t = pi_theta(o_{i,t}|q, o_{i,<t}) / pi_theta_old(o_{i,t}|q, o_{i,<t})` — the
  probability ratio at token t (same clipped surrogate as PPO)
- `A_i` — the group-relative advantage (same scalar for every token in completion i)
- `beta * D_KL^(t)` — a per-token KL penalty (see Section 4)
- `(1/|o_i|)` — normalization by sequence length (source of length bias; see Section 6)

---

## 4. KL Divergence Regularization

### Purpose

Without a constraint, RL can push the policy far from the pre-trained distribution,
causing reward hacking, incoherent text, or mode collapse. The KL penalty keeps the
trained policy `pi_theta` close to the frozen reference `pi_ref`.

### The Estimator GRPO Uses

GRPO applies Schulman's unbiased, non-negative KL approximation per token:

```
D_KL^(t) = (pi_ref(o_{i,t}|...) / pi_theta(o_{i,t}|...))
            - log(pi_ref(o_{i,t}|...) / pi_theta(o_{i,t}|...))
            - 1
```

This is always >= 0 (from the inequality `x - log(x) - 1 >= 0`), so it acts as a
pure penalty rather than possibly rewarding divergence.

### Location of KL in PPO vs GRPO

- **PPO**: KL is usually subtracted from the reward *before* computing advantage
  (`r_effective = r - beta * KL`), folding it into `A_t` via GAE.
- **GRPO**: KL is added directly to the loss as a separate term, *after* the advantage
  computation. The advantage stays purely reward-driven.

### The `beta` Hyperparameter

`beta` weights the KL penalty. DeepSeekMath reports `beta = 0.04` as a typical value.
TRL `GRPOTrainer` defaults to `beta = 0.04`. Setting `beta = 0` removes the constraint
entirely (DAPO does this intentionally, relying on clipping alone).

---

## 5. PPO vs GRPO: Comparison Table

| Aspect | PPO | GRPO |
|--------|-----|------|
| Advantage estimation | GAE with per-token value predictions from critic | z-score within group of G sampled completions |
| Critic/value model | Required (full LLM-size model) | **Eliminated** |
| Reward model | Required | Optional (can use verifiable reward fn) |
| Models in memory | 4 (policy, ref, critic, reward) | **2** (policy + reference) |
| Clipped surrogate | Yes | Yes (inherited) |
| KL regularization | In reward signal before advantage | Separate loss term |
| Gradient per prompt | 1 completion | G completions averaged |
| Baseline for variance | Learned critic `V(s)` | Monte Carlo mean of G rewards |
| Single-GPU feasibility | Difficult for 3B+ models | Feasible |

---

## 6. Typical Hyperparameters

| Parameter | Typical Value | Notes |
|-----------|--------------|-------|
| `num_generations` / G | 8 (range: 4–16) | More = better baseline, more VRAM + generation time |
| `beta` (KL coefficient) | 0.04 (range: 0–0.1) | 0 = no KL constraint (DAPO style) |
| `learning_rate` | 1e-6 to 5e-6 | Conservative; pre-trained weights are fragile |
| `per_device_train_batch_size` | 1–2 | GRPO is memory-heavy even without critic |
| `gradient_accumulation_steps` | 8–16 | Compensates for tiny batch size |
| `epsilon` (clip range) | 0.2 | Standard PPO value; DAPO uses asymmetric (0.2/0.28) |
| `temperature` | 0.9–1.0 | Keep diversity in sampled group |
| `max_completion_length` | 256–4096 | Task-dependent; long-CoT needs larger |
| `warmup_ratio` | 0.1 | Gradual LR ramp over first 10% of steps |

Source: TRL `GRPOTrainer` defaults (HF docs, 2025); DeepSeekMath paper values.

---

## 7. Connection to RLVR

**RLVR = RL with Verifiable Rewards.** Instead of training a neural reward model
(which can itself make mistakes and must be trained on human preference data), RLVR uses
deterministic correctness checks:

- Math: does the final answer match the ground truth?
- Code: does the program pass unit tests?
- Tool use: did the tool call succeed? Did the response parse correctly?

GRPO is ideal for RLVR because:
1. With no trained reward model, you already dropped one of PPO's four models.
2. GRPO then drops the critic, reaching just 2 models — feasible on a single GPU.
3. The verifiable signal gives clean 0/1 or graded rewards that group normalization
   handles well.

This combination (GRPO + RLVR) is what powered DeepSeek-R1-Zero's "zero" training
(no SFT, pure RL from a base model) and is the intended approach for curate-mcp.

---

## 8. Known Failure Modes and Criticisms

### 8.1 Entropy Collapse

During training, the policy can become overconfident: it concentrates probability mass
on a narrow set of outputs, reducing exploration. When entropy approaches zero, gradient
magnitudes shrink and learning stalls. The model may collapse to generating a single
repetitive chain of thought.

**Observed in:** Multi-turn tool-integrated reasoning tasks (GRPO is particularly
unstable here). Documented in DAPO paper (arXiv 2503.14476) and entropy-focused
analyses from 2025.

### 8.2 Length Bias (the `1/|o_i|` problem)

Standard GRPO divides the loss for completion `i` by its token length `|o_i|`. This
means:
- Shorter completions get *larger* per-token gradients.
- Longer completions (e.g., detailed chain-of-thought) have their signal diluted.
- Models are incentivized to give brief, possibly less accurate answers.

### 8.3 Zero-Gradient Samples

If all G completions for a prompt receive the same reward (all correct = reward 1, or
all wrong = reward 0), the z-score normalization produces `A_i = 0` for all completions.
No gradient flows. As training progresses and the model improves, increasingly many
prompts become "all correct," wasting generation time with zero gradient signal.

### 8.4 Reward Hacking

Without careful reward design, models find shortcuts: repeating the answer, exploiting
format checks, or generating verbose text to trigger length-based rewards.

### 8.5 Multi-Turn Instability

GRPO was designed for single-turn generation. Extending it to multi-turn tool-use
trajectories is non-trivial and "remains highly unstable" per the literature (as of
2025). Credit assignment across multiple turns is unclear with group-level advantages.

---

## 9. Variants and Fixes

### Dr.GRPO (2025)

Identifies three sources of bias in standard GRPO and removes them:
1. **Length normalization** (`1/|o_i|`): replaced by constant group-level scaling,
   making gradient magnitude length-independent.
2. **Advantage normalization**: removes the std division in group advantage (controversial;
   eliminates signal scaling).
3. **KL divergence**: removed entirely.

The result is simpler and less biased, but discards regularization — requires careful
tuning. Referenced in λ-GRPO paper (arXiv 2510.06870).

### DAPO — Dynamic Sampling Policy Optimization (ByteDance, arXiv 2503.14476, Mar 2025)

Adds four improvements over GRPO:

1. **Clip-Higher**: Asymmetric clipping — `eps_low = 0.2, eps_high = 0.28`. The higher
   upper bound allows underexplored tokens to gain more probability, fighting entropy
   collapse.

2. **Dynamic Sampling**: Filter out prompts where all G completions are correct or all
   wrong (zero-gradient groups). Only train on prompts with effective gradients.

3. **Token-Level Policy Gradient Loss**: Replace sample-level averaging `(1/G)` with
   direct token-level aggregation (sum over all tokens across all completions, then
   divide by total tokens). Long chains of thought contribute fairly.

4. **Overlong Reward Shaping**: Soft length penalties for truncated outputs instead of
   a harsh -1, reducing noise.

DAPO removed the KL penalty (`beta = 0`), relying on clipping for constraint.
On AIME 2024: DAPO (50 pts) > GRPO (30 pts) using 50% fewer training steps.

### λ-GRPO (arXiv 2510.06870, Oct 2025)

Unifies GRPO, Dr.GRPO, and DAPO under a single framework with a *learnable* per-token
weight function, letting the model learn how to weight each token's contribution.
Treats the weighting as a meta-learning problem.

---

## 10. Recommendations for curate-mcp

1. **Start with TRL `GRPOTrainer`** — it implements GRPO with RLVR rewards out of the
   box, integrates with vLLM for generation, and has sensible defaults. Use
   `beta=0.04`, `num_generations=8` to start.

2. **Use verifiable rewards for MCP tool use.** Good reward signals: tool call parses
   correctly (+0.2), correct tool is selected (+0.3), tool returns non-error (+0.3),
   task completed correctly (+1.0). Binary components work well with group normalization.

3. **Watch for entropy collapse early.** Log policy entropy per step in W&B. If entropy
   drops sharply in first few hundred steps, increase `epsilon_high` (DAPO-style) or
   add entropy bonus to the reward.

4. **Smoke-test with G=4** on a tiny dataset slice (50–100 prompts). Verify gradients
   are non-zero, rewards improve, and entropy stays stable before scaling up.

5. **Multi-turn credit assignment is unsolved.** For the first working prototype, start
   with single-turn tool call tasks (one turn, one tool call, binary reward) before
   attempting multi-turn MCP conversations. Document this limitation.

6. **Consider DAPO's dynamic sampling** once the basic loop works — it is easy to add
   (filter batches where all rewards are identical) and meaningfully improves GPU
   utilization in later training.

7. **Hardware note:** On a single consumer GPU (e.g., RTX 3090 24 GB), a 3B model with
   G=8 and max_completion_length=512 should fit. Use LoRA (rank 8–16) on the policy;
   the reference model can be loaded in 8-bit.

---

## 11. Open Questions / Risks

- **Multi-turn GRPO stability**: The literature (as of mid-2026) notes that GRPO is
  "highly unstable" for multi-turn tool-integrated tasks. Credit assignment across turns
  is an open research problem. curate-mcp's core goal (multi-turn MCP) sits in this
  danger zone.

- **Reward sparsity**: If multi-turn MCP tasks only reward success at the final step,
  the signal is sparse. Process-level rewards (reward each correct tool call) are better
  but require more careful design.

- **Length vs. quality trade-off**: Without Dr.GRPO or DAPO's length fixes, the model
  may learn to give short but incomplete tool calls. Monitoring response length
  distribution throughout training is important.

- **Group size vs. diversity**: G=8 works well if the model generates diverse outputs.
  If temperature is too low or the model collapses, all G completions may be identical
  (zero gradient). Track unique completion counts per group.

- **KL penalty calibration**: With `beta=0.04`, the KL term may dominate early in
  training if rewards are sparse. Consider starting with `beta=0` and adding it once
  rewards start improving, or use DAPO's approach of removing it.

- **TRL vs. Unsloth**: TRL `GRPOTrainer` is more standard and well-documented; Unsloth
  has faster LoRA kernels but less documentation for custom reward functions. The choice
  matters for maintainability. Evaluate based on measured throughput.

---

## Sources

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
  (Shao et al., DeepSeek AI, Feb 2024) — GRPO original paper
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/pdf/2501.12948)
  (DeepSeek AI, Jan 2025) — GRPO + RLVR at scale, R1-Zero
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/html/2503.14476v1)
  (ByteDance Labs, Mar 2025) — Four improvements over GRPO; documents failure modes
- [λ-GRPO: Unifying the GRPO Frameworks with Learnable Token Preferences](https://arxiv.org/html/2510.06870v2)
  (Wang et al., Oct 2025) — Unified framework; Dr.GRPO as fixed variant
- [Understanding GRPO: PPO without the critic](https://huggingface.co/blog/garg-aayush/derive-grpo-loss)
  (HF Blog, 2025) — Full formula derivation; KL estimator details
- [Advanced Understanding of GRPO in DeepSeekMath](https://huggingface.co/learn/llm-course/chapter12/3b)
  (HF LLM Course, Chapter 12) — Beginner-accessible walkthrough
- [Training with GRPOTrainer](https://www.stephendiehl.com/posts/grpotrainer/)
  (Stephen Diehl, 2025) — Practical TRL hyperparameter guide
- [From PPO to GRPO to DAPO](https://softmaxdata.com/blog/from-ppo-to-grpo-to-dapo-understanding-rl-for-llms-and-every-training-parameter-explained/)
  (SoftmaxData blog, 2025) — Accessible PPO/GRPO/DAPO comparison
- [GRPO Reinforcement Learning Explained (DeepSeekMath Paper)](https://aipapersacademy.com/deepseekmath-grpo/)
  (AI Papers Academy, 2024) — Paper walkthrough for beginners
- [Dr. GRPO: Correcting Token Aggregation Bias](https://www.emergentmind.com/topics/dr-grpo)
  (EmergentMind, 2025) — Overview of Dr.GRPO bias corrections
- [Balanced Aggregation: Understanding and Fixing Aggregation Bias in GRPO](https://arxiv.org/abs/2605.04077)
  (arXiv, May 2025) — Formal analysis of length-normalization bias

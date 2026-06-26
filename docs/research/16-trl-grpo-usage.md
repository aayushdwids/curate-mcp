# TRL GRPOTrainer: API Reference and Usage Guide

**Question:** How do you configure and use TRL's `GRPOTrainer` as of mid-2026 — including
key `GRPOConfig` parameters, the exact reward-function signature, multiple reward functions
with weights, vLLM modes, and the current status of multi-turn / tool-calling rollout support?

**TL;DR:**
- `GRPOTrainer` (TRL v1.7.0, docs version as of June 2026) expects reward functions to
  accept `prompts`, `completions`, `completion_ids`, `trainer_state`, and `**kwargs`; they
  return `list[float | None]`.
- Multiple reward functions are passed as a list to `reward_funcs`; summed (or weighted via
  `reward_weights` in `GRPOConfig`).
- vLLM is enabled with `use_vllm=True`; default mode is `"colocate"` (same GPU) — switch
  to `"server"` for dedicated inference GPUs.
- `beta=0.0` by default (KL term off); `num_generations=8` (group size K); `lr=1e-6`.
- **Multi-turn / tool use is natively supported** via the `tools=` argument or
  `environment_factory=` for custom env rollouts (experimental as of v1.7.0).
- Return `None` from a reward function for samples it doesn't apply to (useful for
  multi-task datasets).

---

## GRPOConfig Key Args

> Source: TRL docs v1.7.0 (`trl.GRPOConfig`) — applies to TRL ~1.7.x, June 2026.
> Some defaults differ from `transformers.TrainingArguments` as noted.

| Parameter | Type | Default | Notes |
|---|---|---|---|
| `num_generations` | `int` | `8` | Group size K — how many completions per prompt. Effective batch size must be divisible by this. |
| `beta` | `float` | `0.0` | KL coefficient. `0.0` disables KL term and skips loading the reference model (saves VRAM). Use `0.01`–`0.1` to re-enable. |
| `learning_rate` | `float` | `1e-6` | Overrides transformers default of `5e-5`. |
| `max_completion_length` | `int` | `256` | Token budget for generated completions. Increase for chain-of-thought. |
| `max_prompt_length` | `int` | *(not in GRPOConfig)* | Not a direct GRPOConfig field — control via `vllm_max_model_len` or tokenizer truncation in the dataset. |
| `temperature` | `float` | `1.0` | Sampling temperature for generation. |
| `use_vllm` | `bool` | `False` | Enable vLLM for faster generation. |
| `vllm_mode` | `str` | `"colocate"` | `"colocate"` = vLLM shares GPU with trainer. `"server"` = separate process/GPU, needs `trl vllm-serve` running first. |
| `vllm_gpu_memory_utilization` | `float` | *(auto)* | Tune to avoid OOM. HF provides a recommender Space. |
| `vllm_importance_sampling_correction` | `bool` | `True` | Truncated IS correction for train/inference mismatch. Disable with `False`. |
| `scale_rewards` | `str` | `"group"` | Reward normalization. `"group"` = std within group; `"batch"` = global std; `"none"` / `False` = raw rewards. |
| `reward_weights` | `list[float]` | `None` | Per-function weights. Length must equal `len(reward_funcs)`. `None` = uniform. |
| `loss_type` | `str` | `"grpo"` | `"grpo"` (sample-level), `"dapo"` (token-level), `"dr_grpo"` (divide by max_len), `"sapo"` (soft trust region). |
| `num_iterations` | `int` | `1` | Number of gradient updates per generation (μ). `1` = standard GRPO without clipped surrogate. |
| `epsilon` | `float` | `0.2` | Clip ratio bounds for PPO-style clipping when `num_iterations > 1`. |
| `per_device_train_batch_size` | `int` | `8` | From `TrainingArguments`. Effective batch = `n_gpus × this × grad_accum`. |
| `gradient_accumulation_steps` | `int` | `1` | From `TrainingArguments`. |
| `gradient_checkpointing` | `bool` | `True` | Default changed from transformers (saves VRAM). |
| `bf16` | `bool` | `True` | Default changed from transformers. |
| `logging_steps` | `int` | `10` | Default changed from transformers (was 500). |

**Sane single-GPU smoke-test defaults for curate-mcp:**
```python
GRPOConfig(
    num_generations=4,          # small group
    max_completion_length=512,
    beta=0.0,                   # skip KL ref model to save VRAM
    learning_rate=1e-6,
    scale_rewards="group",
    loss_type="dr_grpo",        # removes length bias
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    use_vllm=False,             # colocate vllm requires extra VRAM
    logging_steps=1,
    output_dir="outputs/grpo-smoke",
)
```

---

## Reward Function Interface

### Exact Signature

```python
def reward_func(
    prompts,           # list[str] (standard) or list[list[dict]] (conversational)
    completions,       # list[str] (standard) or list[list[dict]] (conversational)
    completion_ids,    # list[list[int]] — tokenized completions
    trainer_state,     # transformers.TrainerState — current training state
    log_extra=None,    # callable(column: str, values: list) — log to completions table
    log_metric=None,   # callable(name: str, value: float) — log scalar metric
    environments=None, # list[env_instance] — only present with environment_factory
    **kwargs,          # ALL other dataset columns (e.g. ground_truth, task, solution)
) -> list[float | None]:
    ...
```

### Rules:
- **Must accept `**kwargs`** — TRL passes all dataset columns as keyword args; functions
  that don't declare them explicitly must absorb them via `**kwargs`.
- **Return `list[float]`** — one float per completion. Length must equal `len(completions)`.
- **Return `None` for inapplicable samples** — when a sample doesn't belong to this
  reward function (multi-task training), return `None` for that index. TRL skips those
  samples when computing this function's reward.
- Can be `async def` — async functions are awaited concurrently via `asyncio.gather`.

### Minimal examples:

```python
# Simplest valid signature
def length_reward(completion_ids, **kwargs):
    return [float(len(ids)) for ids in completion_ids]

# With dataset column access (column 'ground_truth' comes via kwargs)
def accuracy_reward(completions, ground_truth, **kwargs):
    return [1.0 if c.strip() == gt.strip() else 0.0
            for c, gt in zip(completions, ground_truth)]

# Multi-task: return None for irrelevant samples
def math_reward(prompts, completions, task, **kwargs):
    rewards = []
    for completion, t in zip(completions, task):
        if t == "math":
            rewards.append(check_math(completion))
        else:
            rewards.append(None)   # ignored by trainer
    return rewards

# Async (useful for MCP calls, HTTP requests)
async def mcp_reward(completions, **kwargs):
    results = await asyncio.gather(*[call_mcp_eval(c) for c in completions])
    return list(results)
```

---

## Multiple Reward Functions with Weights

Pass as a list to `reward_funcs`; configure weights in `GRPOConfig`:

```python
from trl import GRPOTrainer, GRPOConfig

config = GRPOConfig(
    reward_weights=[0.7, 0.3],   # must match len(reward_funcs)
    # reward is: 0.7 * r1 + 0.3 * r2 per sample
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-3B-Instruct",
    args=config,
    reward_funcs=[accuracy_reward, format_reward],
    train_dataset=dataset,
)
```

- Without `reward_weights`, rewards are summed with equal weight 1.0 each.
- `None` returns from any function are excluded from that function's contribution.
- Metrics are logged as `reward/{func_name}/mean` and `reward/{func_name}/std` per function.

---

## Minimal GRPOTrainer Training Script Skeleton

> Applies to TRL v1.7.x (verified against docs as of June 2026).

```python
# train_grpo_skeleton.py
import re
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from peft import LoraConfig

# 1. Dataset — must have a "prompt" column (standard or conversational format)
dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

# 2. Reward function(s)
def format_reward(completions, **kwargs):
    """Reward well-formatted <think>...</think><answer>...</answer> responses."""
    pattern = r"^<think>.*?</think><answer>.*?</answer>$"
    return [1.0 if re.match(pattern, c, re.DOTALL) else 0.0 for c in completions]

def accuracy_reward(completions, solution, **kwargs):
    """Reward correct answers (dataset must have a 'solution' column)."""
    return [1.0 if re.search(r"\\boxed\{(.*?)\}", c) and
            re.search(r"\\boxed\{(.*?)\}", c).group(1) == sol else 0.0
            for c, sol in zip(completions, solution)]

# 3. LoRA config (optional but recommended for VRAM)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    task_type="CAUSAL_LM",
)

# 4. Training config
training_args = GRPOConfig(
    output_dir="outputs/grpo-qwen",
    num_generations=8,              # group size K
    max_completion_length=512,
    beta=0.0,                       # no KL (reference model not loaded)
    learning_rate=1e-6,
    loss_type="dr_grpo",
    scale_rewards="group",
    reward_weights=[0.5, 0.5],      # equal weight on format + accuracy
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    logging_steps=10,
    save_steps=100,
    bf16=True,
    gradient_checkpointing=True,
    # vLLM (optional, comment out for CPU/small GPU):
    # use_vllm=True,
    # vllm_mode="colocate",
)

# 5. Trainer
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-3B-Instruct",
    args=training_args,
    reward_funcs=[format_reward, accuracy_reward],
    train_dataset=dataset,
    peft_config=lora_config,        # LoRA on top
)

# 6. Train
trainer.train()
trainer.save_model()
```

Launch:
```bash
# Single GPU
python train_grpo_skeleton.py

# Multi-GPU
accelerate launch train_grpo_skeleton.py
```

---

## Multi-Turn / Tool-Calling Rollout Support in TRL

### Current Status (TRL v1.7.x, June 2026): **Native support exists.**

TRL's `GRPOTrainer` has first-class multi-turn + tool-use support via two mechanisms:

#### Option A: `tools=` argument (simplest)

Pass Python functions as tools directly. The trainer runs an agentic rollout loop:

```python
def search_web(query: str) -> str:
    """Search the web for a query. Args: query: The search string. Returns: Results."""
    return fake_search(query)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-4B",
    tools=[search_web],             # type hints + Google-style docstring required
    reward_funcs=my_reward_func,
    train_dataset=dataset,
)
```

- Requires a chat template that is *prefix-preserving* (appending a tool message must
  not alter earlier message rendering).
- For Qwen3 and DeepSeek-V3, TRL auto-patches the chat template for training.
- The reward function receives the final conversation state.

#### Option B: `environment_factory=` (custom envs, experimental)

For stateful environments (e.g., a real MCP server session), implement a class:

```python
class MCPEnv:
    def reset(self, **kwargs) -> str | None:
        # Called before each rollout. Returns optional system message suffix.
        self.session = create_mcp_session()
        return None

    def call_tool(self, tool_name: str, args: str) -> str:
        """
        Call an MCP tool by name.
        Args:
            tool_name: The name of the MCP tool to call.
            args: JSON-encoded arguments.
        Returns:
            The tool result as a string.
        """
        return self.session.call(tool_name, json.loads(args))

# reward_func receives environments= kwarg
def reward_func(completions, environments, **kwargs):
    return [float(env.session.get_final_reward()) for env in environments]

trainer = GRPOTrainer(
    model="Qwen/Qwen3-4B",
    environment_factory=MCPEnv,     # one instance per rollout
    reward_funcs=reward_func,
    train_dataset=dataset,
)
```

> **Warning:** `environment_factory` is **experimental** in v1.7.0 and may change
> without notice. Requires `transformers>=5.2.0`.

#### Option C: `rollout_func=` (fully custom, experimental)

For cases where you need full control over rollout (e.g., multi-turn MCP exchanges with
complex state), provide a custom rollout function:

```python
def my_rollout(prompts, trainer) -> dict:
    # Must return: {"prompt_ids", "completion_ids", "logprobs"}
    # Can also return extra keys forwarded to reward functions
    ...

trainer = GRPOTrainer(
    rollout_func=my_rollout,
    ...
)
```

This is the escape hatch for truly custom multi-turn loops (e.g., vLLM + MCP client
interleaved). Also experimental.

### GRPO multi-turn instability warning

Research (2025) shows GRPO can exhibit severe instability in multi-turn tool-integrated
settings, especially when training from base models with only verifiable rewards. Training
from instruction-tuned checkpoints (like `*-Instruct` variants) is strongly recommended.

---

## Recommendations for curate-mcp

1. **Reward function shape:** Define one Python function per reward signal (e.g.,
   `tool_call_correctness_reward`, `format_reward`, `task_completion_reward`). Each
   should accept `prompts, completions, **kwargs` and return `list[float | None]`. Pass
   them as `reward_funcs=[f1, f2, f3]` with matching `reward_weights=[w1, w2, w3]`.

2. **MCP tool integration:** Use `environment_factory=` to wrap an MCP client session.
   Each env instance holds one session; `reset()` creates a fresh session; public methods
   become tools. This maps cleanly to multi-turn MCP tool use.

3. **Start without vLLM:** For smoke tests / single-GPU, skip `use_vllm`. Only enable
   it when hitting generation throughput bottlenecks; colocate mode is easiest to set up.

4. **LoRA is essential** on a single consumer GPU. Use `r=8`–`r=16`, target all
   attention projection matrices. Combine with `gradient_checkpointing=True` and `beta=0.0`
   (no ref model in VRAM).

5. **Use `loss_type="dr_grpo"`** to avoid response-length bias, which is especially
   problematic for multi-turn tool use where trajectory lengths vary widely.

6. **Dataset format:** Each sample needs a `"prompt"` column in conversational format
   (`list[dict]` with `role`/`content`). Include a `"task_id"` or `"ground_truth"` column
   that your reward functions access via `**kwargs`.

7. **Async reward functions** for MCP calls — each call to an MCP server is I/O-bound;
   using `async def reward_func(...)` allows TRL to run multiple evaluations concurrently.

---

## Open Questions / Risks

- **`environment_factory` stability:** Marked experimental in v1.7.0. The API contract
  (especially `reset()` return type and when it's called) may change. Pin TRL version.
- **`max_prompt_length`:** Not a direct `GRPOConfig` field — unclear how TRL truncates
  long prompt histories from multi-turn conversations. May need manual truncation before
  passing to the dataset, or use `vllm_max_model_len` as the ceiling.
- **Multi-turn GRPO collapse:** Known stability issue when training from scratch on
  agentic tasks. Likely mitigated by starting from `*-Instruct` models and warming up
  with format rewards before adding correctness rewards.
- **TRL API churn:** TRL releases very frequently. Features like `rollout_func`,
  `environment_factory`, and `vllm_importance_sampling_correction` were added in the
  v1.x cycle. Always check `trl.__version__` against pinned docs version.
- **MCP Python SDK + async:** The `fastmcp` / official MCP SDK is asyncio-based, which
  aligns well with TRL's async reward support — but session lifecycle in `environment_factory`
  needs careful testing.
- **`reward_weights` vs `multi_objective_aggregation`:** The `multi_objective_aggregation`
  parameter was referenced in earlier TRL versions; the current API uses `reward_weights`
  in `GRPOConfig`. Verify the exact parameter name against your installed version.

---

## Sources

- [TRL GRPOTrainer docs (v1.7.0)](https://huggingface.co/docs/trl/en/grpo_trainer) — primary reference
- [TRL Reward Functions docs (v1.7.0)](https://huggingface.co/docs/trl/en/rewards) — reward function signatures and examples
- [TRL GRPOTrainer source (main)](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) — implementation
- [TRL GRPOConfig source (main)](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_config.py) — config parameters
- [TRL GRPO docs on GitHub (main)](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md) — markdown source
- [Efficient Online Training with GRPO and vLLM (HF Cookbook)](https://huggingface.co/learn/cookbook/en/grpo_vllm_online_training) — vLLM integration guide
- [Implementing GRPO in TRL (HF LLM Course, Chapter 12)](https://huggingface.co/learn/llm-course/en/chapter12/4) — conceptual overview

> **Version note:** All parameter names, defaults, and behaviors above were verified
> against TRL v1.7.0 documentation as of June 2026. TRL changes frequently — always
> cross-check `trl.__version__` with the versioned docs at
> `https://huggingface.co/docs/trl/v<X.Y.Z>/en/grpo_trainer`.

"""HANDOFF (Phase 3) — GRPO + (Q)LoRA training skeleton. *** DESIGNED, NOT RUN. ***

This milestone runs NO training and spends NO money. This file documents — in runnable
form — how the later GPU run wires up, using our reward + tasks. It is TRIPLE-GUARDED so it
cannot train by accident:
  1) the heavy deps (torch/trl/transformers/peft) must import,
  2) a CUDA GPU must be present, and
  3) you must pass --yes-train-on-gpu.
Run it WITHOUT the flag to print the plan and exit. See requirements-train.txt + docs/SUMMARY.md.

When you have a Linux+NVIDIA box:
    pip install vllm==0.22.1            # installs the matching torch first
    pip install trl==1.7.0 transformers==5.10.4 peft==0.19.1 accelerate==1.14.0 datasets==5.0.0 bitsandbytes
    python scripts/train_grpo.py            # dry plan
    python scripts/train_grpo.py --yes-train-on-gpu     # the tiny proof run (~200 steps)
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from curate_mcp.config import BASE_MODEL, TrainConfig, set_seed  # noqa: E402
from curate_mcp.tasks import SCENARIOS                            # noqa: E402


def _deps_available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import trl  # noqa: F401
        import transformers  # noqa: F401
        import peft  # noqa: F401
        return True, ""
    except ImportError as e:
        return False, str(e)


def _print_plan(cfg: TrainConfig) -> None:
    print("=" * 72)
    print("curate-mcp GRPO+LoRA training PLAN (handoff — not executing)")
    print("=" * 72)
    print(f"base model            : {cfg.base_model}")
    print(f"trainer               : TRL GRPOTrainer (or Unsloth-patched, identical reward API)")
    print(f"K (num_generations)   : {cfg.num_generations}")
    print(f"max_completion_length : {cfg.max_completion_length} (total across turns)")
    print(f"LoRA r/alpha/dropout  : {cfg.lora_r}/{cfg.lora_alpha}/{cfg.lora_dropout}  qlora={cfg.use_qlora}")
    print(f"vLLM                  : use_vllm={cfg.use_vllm} mode={cfg.vllm_mode} "
          f"gpu_mem={cfg.vllm_gpu_memory_utilization}")
    print(f"steps / lr / beta     : {cfg.max_steps} / {cfg.learning_rate} / {cfg.beta}")
    print(f"scenarios available   : {', '.join(SCENARIOS)}")
    print("reward                 : curate_mcp.rewards.composite_reward via trl_reward_adapter")
    print("-" * 72)
    print("This is the cheapest-viable proof-of-pipeline config (fits ~24 GB; ~$1.50 on a spot 4090).")
    print("Multi-turn note: TRL exposes `environment_factory` / `rollout_func` (experimental) to run")
    print("our MCP rollout loop inside the trainer; see the marked seam below. Verify the dep matrix")
    print("on the box first (install vLLM, then TRL; or use Unsloth).")


def build_trainer(cfg: TrainConfig):  # pragma: no cover - requires the GPU stack
    """Construct the GRPOTrainer. Imports are INSIDE the function so the module imports
    cleanly on a CPU/no-GPU box. This is the documented wiring for TRL ~1.7."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from curate_mcp.rewards import RewardWeights, composite_reward

    set_seed()

    # 1) Dataset of prompts. For single-turn-style GRPO each row is a chat prompt; for the
    #    multi-turn MCP path the environment_factory drives tools and the dataset just seeds tasks.
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    rows = [{"task_id": tid, "prompt": t.prompt} for tid, t in SCENARIOS.items()]
    dataset = Dataset.from_list(rows * 64)  # repeat tiny task set for a smoke run

    # 2) (Q)LoRA adapter config.
    peft_config = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules), task_type="CAUSAL_LM")

    # 3) Reward function(s), shaped to TRL's signature. In the multi-turn path TRL passes the
    #    produced trajectory + final env through kwargs; here we adapt composite_reward.
    def reward_fn(prompts, completions, **kwargs):  # -> list[float]
        # TODO(handoff): map each (prompt, completion) -> (Trajectory, Task, MigrationEnv)
        #   produced by the environment_factory/rollout_func below, then:
        #     return [composite_reward(traj, task, env, weights=RewardWeights()).total for ...]
        raise NotImplementedError("wire to environment_factory output on the GPU box")

    # 4) GRPO config.
    grpo_config = GRPOConfig(
        output_dir=cfg.output_dir,
        num_generations=cfg.num_generations,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        learning_rate=cfg.learning_rate,
        beta=cfg.beta,
        loss_type=cfg.loss_type,
        scale_rewards=cfg.scale_rewards,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        gradient_checkpointing=cfg.gradient_checkpointing,
        max_steps=cfg.max_steps,
        use_vllm=cfg.use_vllm,
        vllm_mode=cfg.vllm_mode,
        vllm_gpu_memory_utilization=cfg.vllm_gpu_memory_utilization,
        bf16=True,
        logging_steps=1,
        report_to=["wandb"],  # or set WANDB_MODE=offline
    )

    # 5) ===== MULTI-TURN SEAM (experimental in TRL ~1.7) =====================================
    #    Wrap curate_mcp.rollout.run_rollout + an MCP client (curate_mcp.mcp_client) in a TRL
    #    `environment_factory` (stateful per-episode) or `rollout_func` so the trainer generates
    #    multi-turn tool-use trajectories with vLLM and feeds them to reward_fn. This is the one
    #    genuinely custom piece — see docs/research/04-multiturn-rollouts.md and 16-trl-grpo-usage.md.
    #    Alternatively, adopt verifiers.MCPEnv (docs/research/09-verifiers-library.md).
    # ========================================================================================

    trainer = GRPOTrainer(
        model=cfg.base_model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=[reward_fn],
        peft_config=peft_config,
        # environment_factory=MigrationEnvFactory(...),  # <-- wire the multi-turn seam here
    )
    return trainer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes-train-on-gpu", action="store_true",
                        help="Actually start the GPU training run (requires deps + CUDA).")
    args = parser.parse_args()

    cfg = TrainConfig()
    _print_plan(cfg)

    if not args.yes_train_on_gpu:
        print("\n[dry plan] Re-run with --yes-train-on-gpu on a Linux+NVIDIA box to train.")
        return 0

    ok, err = _deps_available()
    if not ok:
        print(f"\nERROR: training deps not installed ({err}).\n"
              "Install per requirements-train.txt (vLLM first, then TRL) — NOT on this box.")
        return 2

    import torch
    if not torch.cuda.is_available():
        print("\nERROR: no CUDA GPU detected. GRPO + vLLM needs a Linux NVIDIA GPU.")
        return 3

    trainer = build_trainer(cfg)  # pragma: no cover
    trainer.train()               # pragma: no cover
    trainer.save_model(cfg.output_dir)  # pragma: no cover
    print(f"done — adapter saved to {cfg.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Central configuration: seeds and the cheapest-viable (handoff) training hyperparameters.

The training values here are the *designed* config for the later GPU run — they are read
by `scripts/train_grpo.py`, which does NOT run this milestone. Sources:
docs/research/15-vram-cost-sizing.md, 16-trl-grpo-usage.md, 11-base-model.md.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

SEED = int(os.environ.get("CURATE_SEED", "0"))

# Base model (Apache-2.0; tool-calling capable). Fallback is MIT-licensed. See D8.
BASE_MODEL = "Qwen/Qwen3-4B"
FALLBACK_MODEL = "microsoft/Phi-4-mini-instruct"


def set_seed(seed: int = SEED) -> None:
    """Seed Python's RNG (and torch/numpy if present) for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # optional — only on the GPU box
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@dataclass(frozen=True)
class TrainConfig:
    """Cheapest-viable GRPO + (Q)LoRA proof-of-pipeline config (fits a 24 GB GPU).

    Scale UP (more steps, larger K/context, beta on) only after a tiny run is green.
    """

    base_model: str = BASE_MODEL
    # GRPO
    num_generations: int = 4            # K rollouts per prompt (group size). >=8 once stable.
    beta: float = 0.0                   # KL coeff: 0 saves VRAM; raise to ~0.001-0.04 if reward-hacking.
    learning_rate: float = 1e-6
    max_prompt_length: int = 1024
    max_completion_length: int = 1024   # total budget across all turns of an episode
    max_steps: int = 200                # proof-of-pipeline (~$1.50 on a spot 4090)
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    scale_rewards: str = "group"
    loss_type: str = "dr_grpo"          # avoids GRPO length bias (research note 16)
    # LoRA / QLoRA
    use_qlora: bool = True              # 4-bit NF4 base — the key VRAM lever
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    # vLLM rollouts (single GPU)
    use_vllm: bool = True
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.4
    # rollout
    max_turns: int = 12
    # output
    output_dir: str = "outputs/grpo-qwen3-4b"

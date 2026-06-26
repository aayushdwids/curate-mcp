"""Evaluation harness.

Two parts:
  1) HARNESS SELF-EVAL (runnable NOW, free, no model/GPU): run every scenario with its gold
     policy and report the composite-reward + outcome pass-rate. This proves the eval loop
     shape and that every scenario is solvable + verifiable.
  2) MODEL EVAL PLAN (HANDOFF — printed, NOT run): the zero-budget benchmark commands for the
     trained model — GSM8K + BFCL (free) + a custom held-out MCP set. τ-bench is deferred
     (needs a paid LLM judge). See docs/research/12-eval-benchmarks.md.

Run:  uv run python scripts/run_eval.py
"""

from __future__ import annotations

import asyncio
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from curate_mcp.migration_env import make_default_env       # noqa: E402
from curate_mcp.rewards import composite_reward             # noqa: E402
from curate_mcp.rollout import run_rollout                  # noqa: E402
from curate_mcp.tasks import SCENARIOS, gold_policy         # noqa: E402
from curate_mcp.tool_executor import InProcessToolExecutor  # noqa: E402


async def harness_self_eval() -> float:
    print("=== harness self-eval (gold policy on every scenario) ===")
    passed = 0
    for sid, task in SCENARIOS.items():
        env = make_default_env()
        ex = InProcessToolExecutor(env)
        traj = await run_rollout(task, gold_policy(sid), ex, max_turns=task.step_budget + 5)
        b = composite_reward(traj, task, env, budget=task.step_budget)
        ok = b.outcome == 1.0
        passed += ok
        print(f"  {sid:14s} outcome={b.outcome}  total={b.total:.2f}  {'PASS' if ok else 'FAIL'}")
    rate = passed / len(SCENARIOS)
    print(f"outcome pass-rate: {passed}/{len(SCENARIOS)} = {rate:.0%}")
    return rate


def print_model_eval_plan() -> None:
    print("\n=== MODEL EVAL PLAN (handoff — run later on the GPU box) ===")
    print("GSM8K (reasoning sanity, free, local):")
    print("    lm_eval --model hf --model_args pretrained=<ckpt> --tasks gsm8k_cot --batch_size auto")
    print("BFCL multi-turn (tool use, free, AST/executable scoring):")
    print("    pip install bfcl-eval && bfcl generate --model <ckpt> --backend vllm && bfcl evaluate")
    print("Custom held-out MCP migration set (this harness, held-out scenarios + fixtures):")
    print("    plug the trained model in as a Policy and run run_rollout over held-out tasks;")
    print("    report outcome pass-rate + mean composite reward.")
    print("tau-bench: DEFERRED - needs a paid LLM user-simulator/judge (zero-budget constraint).")


async def main() -> int:
    rate = await harness_self_eval()
    print_model_eval_plan()
    return 0 if rate == 1.0 else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

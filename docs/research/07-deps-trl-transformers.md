# TRL + Transformers + PEFT + Accelerate + vLLM: Compatible Version Matrix (mid-2026)

**Question:** What exact, mutually-compatible versions of TRL, transformers, peft, accelerate,
datasets, and TRL's vLLM integration work together for GRPOTrainer as of mid-2026? What are
TRL's two vLLM integration modes and their per-mode requirements? What concrete pinned set
pairs cleanly with a vLLM+torch+CUDA stack?

**TL;DR:**
- TRL 1.7.0 (released June 25, 2026) is the latest stable release; its `pyproject.toml` pins
  `transformers>=4.56.2`, `accelerate>=1.4.0`, `peft>=0.8.0`, `datasets>=4.7.0`.
- Transformers has reached **5.12.1** (June 15, 2026) and vLLM 0.19.x pinned `transformers<5`
  but vLLM 0.20.0+ dropped that constraint and supports transformers v5; colocate mode on a
  single GPU is the practical path for curate-mcp (no multi-GPU server split needed).
- TRL docs currently declare vLLM **0.13.0–0.23.0** as the supported range (June 2026 docs);
  vLLM 0.23.0 is the latest (June 13, 2026).
- **Critical reconciliation point:** vLLM 0.19.x pins `transformers<5`, so pairing vLLM
  <=0.19 with transformers 5.x breaks pip resolution. Use **vLLM >=0.20.0** to get
  transformers 5.x support.
- `transformers 5.1.0` is explicitly excluded by TRL's pyproject.toml (known bug); use
  5.0.x, 5.2+, or latest stable (5.12.1).
- Recommended single-GPU pin set for curate-mcp: **TRL 1.7.0 + transformers 5.10.4 +
  peft 0.19.1 + accelerate 1.14.0 + datasets 5.0.0 + vLLM 0.22.1**.

---

## 1. TRL Release History (recent, v1.x series)

TRL crossed the 1.0 milestone in 2025. Relevant recent releases:

| TRL Version | Release Date   | Notable for GRPO                             |
|-------------|---------------|----------------------------------------------|
| v1.2.0      | Apr 17, 2025  | SSDTrainer; GRPO stable                      |
| v1.3.0      | Apr 26, 2025  | Qwen 3.6 integration; TPO trainer            |
| v1.4.0      | May  9, 2025  | Chunked cross-entropy loss (lower VRAM)      |
| v1.5.0      | May 25, 2025  | GRPO + vLLM colocate mode improvements       |
| v1.5.1      | May 27, 2025  | Bugfix release                               |
| v1.6.0      | Jun 11, 2025  | AsyncGRPO rollout worker → separate process  |
| **v1.7.0**  | **Jun 25, 2026** | **Latest; chunked_nll default; GMPO experimental** |

(Source: github.com/huggingface/trl/releases)

---

## 2. TRL Core Dependency Constraints (v1.7.0 `pyproject.toml`)

| Package        | TRL Minimum Constraint | Latest Stable (Jun 2026) | Notes                                               |
|----------------|------------------------|--------------------------|-----------------------------------------------------|
| `transformers` | `>=4.56.2`             | `5.12.1`                 | `5.1.0` excluded by TRL (bug); `5.0.0` OK          |
| `accelerate`   | `>=1.4.0`              | `1.14.0`                 | No upper bound; 1.14 released Jun 11, 2026          |
| `peft`         | `>=0.8.0`              | `0.19.1`                 | `>=0.18.0` needed for transformers 5 HybridCache compat |
| `datasets`     | `>=4.7.0`              | `5.0.0`                  | 5.0.0 released Jun 5, 2026; 4.8.x also fine        |
| Python         | `>=3.10`               | 3.13                     | Tested through 3.14                                 |

> **PEFT + transformers 5 caveat:** For `transformers>=5.0.0` with `peft<0.18.0`, TRL
> patches in a removed `HybridCache` class. Use `peft>=0.18.0` to avoid this workaround.

> **deepspeed extra:** TRL's deepspeed optional dependency excludes `transformers==5.1.0`
> explicitly. All other 5.x versions are fine with core TRL.

---

## 3. vLLM Supported Range for TRL

From TRL's official vLLM integration docs (as of June 2026):

> **"TRL currently only supports vLLM versions from `0.13.0` to `0.23.0`."**

| vLLM Version   | Released       | Status w/ TRL 1.7.0   | transformers constraint       |
|----------------|---------------|----------------------|-------------------------------|
| 0.13.0         | ~Dec 2024      | Supported (lower bound) | pins `transformers<5`       |
| 0.14.0         | ~Jan 2025      | Supported; DP for dense models removed | pins `transformers<5` |
| 0.19.x         | ~Mar 2025      | Supported             | `transformers>=4.56.0,<5`    |
| **0.20.0**     | **Apr 27, 2026** | **Supported; transformers v4 deprecated** | `transformers>=5.x` |
| 0.21.0         | May 15, 2026   | Supported             | transformers 5.x              |
| 0.22.1         | Jun  5, 2026   | Supported             | transformers 5.x              |
| **0.23.0**     | **Jun 13, 2026** | **Supported (upper bound in docs)** | transformers 5.x |

> **Key insight:** vLLM 0.14.0 removed offline data-parallel scaling for dense (non-MoE)
> models (PR #30739). Do not set `--data-parallel-size > 1` for dense models with vLLM 0.14+.

> **transformers 5.x gate:** vLLM <=0.19.x pins `transformers<5`. Using transformers 5.x
> therefore requires **vLLM >=0.20.0**. The vLLM issue tracker (#38379, #39216) confirms
> 0.20.0 is where the v4→v5 transition landed.

---

## 4. TRL's Two vLLM Integration Modes

### Mode A: Server Mode (`vllm_mode="server"`)

**How it works:** vLLM runs as a separate HTTP process on *dedicated* GPUs. The TRL trainer
communicates with it via HTTP. Launch with:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 trl vllm-serve --model <model_name> --tensor-parallel-size 4
CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch train.py  # use_vllm=True, vllm_mode="server"
```

**Requirements:**
- At least 2 separate CUDA devices (trainer and server must be on **different** GPUs; TRL
  detects and errors on same-device usage post v1.5).
- Any vLLM version in 0.13.0–0.23.0.
- Trainer and server model weights are synced after each backward pass via
  `vllm_client.update_named_param()`.

**When to use:** Multi-GPU setups with GPUs to spare for generation. Allows overlap of
training and inference when scaled correctly. **Not viable for single-GPU curate-mcp target.**

### Mode B: Colocate Mode (`vllm_mode="colocate"`, default)

**How it works:** vLLM runs *inside* the trainer process, sharing GPU memory. No separate
server needed. vLLM uses a `sleep()` API to free VRAM between training and generation steps:
Level 2 sleep unloads both weights and KV cache, Level 1 keeps KV cache.

```python
training_args = GRPOConfig(
    use_vllm=True,
    # vllm_mode="colocate"  # this is the default
    vllm_enable_sleep_mode=True,      # critical for single-GPU: frees VRAM during training
    vllm_gpu_memory_utilization=0.4,  # tune for your model size
    vllm_lora_sync=True,              # essential when training with LoRA
)
```

**Requirements:**
- vLLM >=0.13.0 (sleep API available from early 0.8.x; colocate mode formalized in TRL ~v0.18.0 / v1.x).
- Single GPU is supported; TRL docs confirm 3B models fit on 24 GB GPU in colocate mode.
- `vllm_enable_sleep_mode=True` is essential for single-GPU to prevent OOM (Level 2 sleep
  completely offloads vLLM weights during the training step).
- `vllm_lora_sync=True` required when using LoRA (GRPO + LoRA = curate-mcp's plan); omitting
  this causes NCCL contention as training progresses, with large performance penalties.

**When to use:** Single-GPU or setups where you cannot dedicate separate GPUs to inference.
Generation and training *do not overlap* (sequential), so it is slower than server mode but
works on a single GPU.

---

## 5. GRPOTrainer Minimum transformers Version

- Base minimum (all features): **transformers>=4.56.2** (TRL pyproject.toml).
- `use_tools` with GRPOTrainer: requires **transformers>=5.0.0**.
- `environment_factory` parameter: requires **transformers>=5.2.0**.
- For curate-mcp (basic MCP tool-use GRPO, no built-in tools API): 4.56.2 is technically
  sufficient, but using transformers 5.x is cleaner and avoids vLLM pin conflicts.

---

## 6. Full Compatible Version Matrix

| Package        | TRL Constraint | Recommended Pin | Rationale                                             |
|----------------|---------------|-----------------|-------------------------------------------------------|
| `trl`          | —             | **1.7.0**       | Latest stable; June 25, 2026                          |
| `transformers` | `>=4.56.2`    | **5.10.4**      | Latest stable non-yanked; avoids 5.0.0rc/5.1.0 bugs  |
| `peft`         | `>=0.8.0`     | **0.19.1**      | Latest stable Apr 2026; >=0.18 for transformers 5 compat |
| `accelerate`   | `>=1.4.0`     | **1.14.0**      | Latest stable Jun 11, 2026                            |
| `datasets`     | `>=4.7.0`     | **5.0.0**       | Latest stable Jun 5, 2026                             |
| `vllm`         | 0.13.0–0.23.0 | **0.22.1**      | Last release before 0.23.0; supports transformers 5.x; stable |

> **Why vLLM 0.22.1 not 0.23.0?** 0.22.1 (Jun 5) is slightly more conservative than the
> very-latest 0.23.0 (Jun 13) while still clearing the transformers 5.x compatibility gate
> (0.20.0+). Either should work; 0.23.0 is also fine if the sibling torch/CUDA note clears it.

---

## 7. Reconciliation with torch/CUDA Stack

The sibling note (`06-deps-torch-vllm.md`) covers torch and CUDA version requirements. Key
reconciliation points:

- vLLM 0.22.1 requires `torch>=2.x` (check sibling note for exact pin). transformers 5.10.4
  also requires `torch>=2.4` (per PyPI metadata: "Requires: PyTorch 2.4+").
- accelerate 1.14.0 works with PyTorch 2.x without additional constraints.
- If the sibling note pins **torch 2.6.x or 2.7.x**, all packages above are compatible.
- If using CUDA, ensure vLLM's wheel is built for your CUDA version (separate note covers
  this); the Python packages themselves do not encode CUDA version constraints.

---

## 8. Recommendations for curate-mcp (One Concrete Pinned Set)

```
# curate-mcp Phase 1 dependency pins (single GPU, GRPO + LoRA via vLLM colocate mode)
trl==1.7.0
transformers==5.10.4
peft==0.19.1
accelerate==1.14.0
datasets==5.0.0
vllm==0.22.1

# Install vLLM support for TRL
# pip install "trl[vllm]==1.7.0"
# pip install vllm==0.22.1
```

**Colocate mode config for single-GPU GRPO+LoRA:**

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    use_vllm=True,
    vllm_mode="colocate",           # default; single GPU compatible
    vllm_enable_sleep_mode=True,    # frees VRAM during training steps
    vllm_gpu_memory_utilization=0.4,  # tune; lower for smaller VRAM headroom
    vllm_lora_sync=True,            # required for LoRA; avoids NCCL contention
)
```

---

## 9. Open Questions / Risks

1. **vLLM 0.23.0 stability with TRL 1.7.0:** 0.23.0 was released just 12 days before TRL
   1.7.0's drop date; integration testing coverage is uncertain. If issues appear, fall back
   to 0.22.1.

2. **transformers 5.x vs vLLM internal model implementations:** vLLM's own model registry
   (its "vllm" backend) and the "transformers backend" mode (`vllm_model_impl="transformers"`)
   may have per-model quirks with newer transformers. Qwen3.5 text-only has a known weight
   naming conflict with vLLM colocate mode (force `vllm_model_impl="transformers"` as a
   workaround).

3. **datasets 5.0.0 breakage:** TRL sets `datasets>=4.7.0`; the jump to 5.x is major and
   may introduce API changes. If data loading fails, pin `datasets==4.8.5` as a safe fallback.

4. **peft + transformers 5 HybridCache:** Using `peft<0.18.0` with `transformers>=5.0.0`
   triggers TRL's compatibility shim. The recommended `peft==0.19.1` avoids this entirely.

5. **No GPU / CPU smoke-test path:** On CPU or non-CUDA hardware, set `use_vllm=False` in
   GRPOConfig. vLLM requires CUDA and will fail to import on CPU-only hosts. TRL's GRPOTrainer
   falls back to `model.generate()` without `use_vllm`.

6. **TRL docs vLLM range lag:** The stated range "0.13.0–0.23.0" in current TRL docs was
   accurate as of June 2026, but this range is updated with each TRL release. Always verify
   against the installed TRL version's docs or source.

---

## Sources

- [TRL vLLM Integration Docs (HF, current)](https://huggingface.co/docs/trl/vllm_integration)
- [TRL Releases — GitHub](https://github.com/huggingface/trl/releases)
- [TRL PyPI (v1.7.0, June 25, 2026)](https://pypi.org/project/trl/)
- [TRL GRPOTrainer Docs](https://huggingface.co/docs/trl/grpo_trainer)
- [vLLM TRL Integration Docs (latest)](https://docs.vllm.ai/en/latest/training/trl/)
- [vLLM PyPI (v0.23.0)](https://pypi.org/project/vllm/)
- [vLLM Issue #39216 — transformers<5 constraint in vLLM 0.19](https://github.com/vllm-project/vllm/issues/39216)
- [vLLM Issue #38379 — Upgrade to Transformers v5 tracker](https://github.com/vllm-project/vllm/issues/38379)
- [HF Blog: Co-located vLLM in TRL](https://huggingface.co/blog/vllm-colocate)
- [transformers PyPI (v5.12.1)](https://pypi.org/project/transformers/)
- [peft PyPI (v0.19.1)](https://pypi.org/project/peft/)
- [accelerate PyPI (v1.14.0)](https://pypi.org/project/accelerate/)
- [datasets PyPI (v5.0.0)](https://pypi.org/project/datasets/)
- [DeepWiki: TRL Dependencies and Compatibility](https://deepwiki.com/huggingface/trl/12-testing-and-evaluation)
- [rllm Issue #388 — transformers 5.0 compat conflicts](https://github.com/rllm-org/rllm/issues/388)

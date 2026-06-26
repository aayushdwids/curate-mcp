# PyTorch + CUDA + vLLM Compatibility Matrix (mid-2026)

**Question:** What exact, mutually-compatible versions of PyTorch (torch), CUDA toolkit/driver,
and vLLM are known to work together on Linux + NVIDIA as of mid-2026? What are the GPU
compute-capability requirements? Does vLLM support Windows natively? Does it run on CPU?
Recommend one concrete starting pin.

**TL;DR:**

- vLLM's versioning accelerated rapidly through 2025–2026; as of June 2026, the latest is
  **v0.23.0** (PyPI), with the default CUDA wheel now targeting **CUDA 13.0 + PyTorch 2.11**.
- vLLM **does NOT support Windows natively** — the official docs state this explicitly; use WSL2.
- Minimum GPU compute capability is **7.5** (Turing+: T4, RTX 2080, A100, H100, etc.).
  Ampere (cc 8.0+) is the practical sweet spot for recent kernels.
- Volta (cc 7.0, e.g., V100) was dropped from CUDA 12.8/12.9 builds starting ~PyTorch 2.11.
- **Safest single-GPU starting pin (conservative/broad driver support):**
  `vLLM 0.9.x + torch 2.7.0+cu128 + CUDA 12.8 + Python 3.11 or 3.12`
- vLLM's CPU backend exists on Linux (x86 with AVX512) but is not available on Windows and
  is intended for testing/smoke-runs, not production throughput.

---

## 1. Background: vLLM Versioning Pace

vLLM moved from a semantic-versioning model (0.x) to a calver-adjacent cadence in late 2025,
releasing roughly every two weeks. The community version numbering jumped:

| Period           | vLLM versions                  | Notes                                     |
|------------------|--------------------------------|-------------------------------------------|
| Early 2025       | 0.7.x – 0.8.x                 | torch 2.5.1 → 2.6.0, CUDA 12.4 / 12.6   |
| Q2 2025          | 0.9.x                         | torch 2.7.0, CUDA 12.8 (CUDA 12.4 dropped) |
| Q3 2025          | 0.10.x                        | torch 2.8.0, CUDA 12.9, aarch64 native   |
| Q4 2025          | 0.11.x                        | torch 2.9.0, CUDA 12.9–13.0 transition   |
| Q4 2025          | 0.12.x                        | torch 2.9.0, CUDA 12.9 recommended       |
| 2026 (NVIDIA container releases) | 25.09–26.05     | torch 2.10+ → 2.11, CUDA 13.0 → 13.1    |
| June 2026 (PyPI) | 0.23.0                        | torch ~2.11, CUDA 13.0 default            |

NVIDIA ships separate "NVIDIA vLLM" container releases (calver: 25.09, 25.11, 25.12, 26.xx)
on top of the community vLLM. These use pre-release/dev PyTorch builds and CUDA 13.x; they
are for data-center deployments and not the right baseline for a single-GPU training rig.

---

## 2. Compatibility Table: Community vLLM Releases

> Sourced from vLLM GitHub releases, PRs, docs, and PyPI. "Bundled CUDA" = the CUDA version
> the official PyPI wheel is compiled against. A ± means the version was confirmed from PR
> merge metadata or issue reports rather than official release notes.

| vLLM version | Release date (approx.) | PyTorch (bundled) | Default/primary CUDA | CUDA alt wheels | Python    | Min driver (Linux) | Notes |
|--------------|------------------------|-------------------|----------------------|-----------------|-----------|--------------------|-------|
| 0.8.x        | Jan–Mar 2025           | 2.6.0             | 12.6 (cu126)         | 12.4 (cu124)    | 3.9–3.12  | ~525+ (CUDA 12.x)  | Last series with CUDA 12.4 alt wheel |
| 0.9.x        | Apr–May 2025           | 2.7.0             | 12.8 (cu128)         | 12.9 (cu129)    | 3.10–3.12 | ~560+ (CUDA 12.8)  | CUDA 12.4 dropped; 12.8 is the primary |
| 0.10.x       | Jul–Aug 2025           | 2.8.0             | 12.9 (cu129)         | 12.8            | 3.10–3.12 | ~570+ (CUDA 12.9)  | Blackwell (cc 9.0) support added      |
| 0.11.x       | Sep–Oct 2025           | 2.9.0             | 12.9 / 13.0          | 12.8            | 3.10–3.12 | ~575+ (CUDA 12.9)  | CUDA 13.0 transition begins           |
| 0.12.x       | Oct 2025               | 2.9.0             | 12.9 (recommended)   | 13.0            | 3.10–3.12 | ~575+              | vLLM recommends PyTorch 2.9 + CUDA 12.9 |
| 0.20.x       | ~Feb 2026              | 2.11.0            | 13.0 (cu130)         | 12.9 (cu129)    | 3.10–3.13 | ~580+ (CUDA 13.0)  | Default PyPI wheel switched to CUDA 13.0 |
| 0.23.0       | Jun 2026 (latest)      | ~2.11.x           | 13.0 (cu130)         | 12.9 (cu129)    | 3.10–3.14 | ~580+              | C++20 required; Python 3.14 added     |

**Uncertainty note:** The jump from 0.12 to 0.20+ is confirmed directionally (vLLM team
announcements, PyPI), but the exact intermediate patch versions and their precise torch pins
between 0.12 and 0.20 are not well-documented in public release notes as of the research date.
For those versions, trust `pip show vllm` or the wheel filename after install.

---

## 3. GPU Compute Capability Requirements

| Compute Capability | Example GPUs                            | Status with vLLM (mid-2026)                                    |
|--------------------|-----------------------------------------|----------------------------------------------------------------|
| 7.0 (Volta)        | V100, Titan V                           | **Dropped** from CUDA 12.8/12.9 builds (~PyTorch 2.11+). Use CUDA 12.6 builds. |
| 7.5 (Turing)       | T4, RTX 2080/2070/2060                  | **Minimum supported** in official wheels (cc ≥ 7.5 required)  |
| 8.0 (Ampere A100)  | A100, A10G                              | Full support; FlashAttention 2 + FP8 available                 |
| 8.6 (Ampere RTX)   | RTX 3090, RTX 3080, A40                 | Full support; practical consumer GPU target                    |
| 8.9 (Ada Lovelace) | RTX 4090, RTX 4080, L4, L40            | Full support; best single-GPU for throughput                   |
| 9.0 (Hopper)       | H100, H200                              | Full support; Hopper-specific kernels active                   |
| 10.0 (Blackwell)   | B200, GB200, RTX 5090                   | Requires CUDA ≥ 12.8; NVFP4 kernel support added ~0.10+       |

**Key rule:** vLLM requires cc ≥ 7.5. For CUDA 13.0 builds (vLLM ≥ 0.20), Maxwell (cc 5.x)
and Pascal (cc 6.x) are gone; Volta (cc 7.0) is also gone from 12.8+ builds.

---

## 4. PyTorch CUDA Version Bundles (Reference)

| PyTorch version | Release date   | CUDA versions available | Python support | Notes                              |
|-----------------|----------------|-------------------------|----------------|------------------------------------|
| 2.6.0           | Jan 2025       | 12.4, 12.6              | 3.9–3.12       | Last to offer CUDA 12.4 via PyPI   |
| 2.7.0           | Apr 2025       | 12.6, 12.8              | 3.9–3.12       | CUDA 12.4 dropped; 12.8 primary    |
| 2.8.0           | Jul 2025       | 12.8, 12.9              | 3.9–3.12       | Maxwell/Pascal/Volta deprecation announced |
| 2.9.0           | Aug/Sep 2025   | 12.9, 13.0              | 3.9–3.12       | Volta fully dropped from 12.8+ builds |
| 2.10.0          | late 2025      | 12.9, 13.0, 13.1        | 3.9–3.13       | Pre-release builds used by NVIDIA containers |
| 2.11.0          | early 2026     | 13.0, 13.1              | 3.10–3.14      | Default PyPI wheel; C++20 requirement |

---

## 5. Windows Support: Confirmed NOT Supported

From the **official vLLM GPU installation documentation** (docs.vllm.ai, accessed June 2026):

> "vLLM does not support Windows natively. To run vLLM on Windows, you can use the Windows
> Subsystem for Linux (WSL) with a compatible Linux distribution, or use some
> community-maintained forks."

- The CPU backend page (stable docs) does not list Windows as a supported OS for any backend.
- A community fork (`SystemPanic/vllm-windows`) shipped native Windows builds starting ~v0.20
  as of April 2026, but this is unofficial and unsupported by the vLLM team.
- **For `curate-mcp`:** development is on Windows; the target deploy box is Linux. This is
  fine — do development logic/scripting on Windows, run vLLM only on the Linux deploy box or
  inside WSL2. vLLM itself never needs to run on the Windows host.

---

## 6. CPU Backend (Linux Only)

vLLM has an official CPU backend for Linux (x86 with AVX512, ARM AArch64, IBM Z):

- Requires building from source or using nightly CPU wheels:
  `uv pip install vllm --extra-index-url https://wheels.vllm.ai/nightly/cpu`
- Python 3.10–3.13; OpenMP for parallelism; TCMalloc recommended.
- AVX512 instruction set strongly recommended (AMD Zen 4+, Intel Skylake-SP+).
- Supports FP32 and BF16; no CUDA kernels.
- **Intended use for this project:** smoke-tests / CI without GPU. For actual RL training and
  rollout inference, GPU is required.

---

## 7. NVIDIA Driver Version Requirements

| CUDA Toolkit    | Min Linux driver (new install) | Note                            |
|-----------------|--------------------------------|---------------------------------|
| CUDA 12.4       | ≥ 525.xx                       | Driver 525+ widely available    |
| CUDA 12.6       | ≥ 535.xx                       |                                 |
| CUDA 12.8       | ≥ 560.xx                       |                                 |
| CUDA 12.9       | ≥ 575.xx                       |                                 |
| CUDA 13.0       | ≥ 580.126.20                   | Confirmed from CUDA 13.0.3 release notes |
| CUDA 13.1       | ≥ 580.xx (minor compat)        | Same CUDA 13.x driver family   |

CUDA forward compatibility lets you run a higher CUDA toolkit version than your installed
driver supports in some cases, but for vLLM the safest path is matching driver to toolkit.

---

## 8. Recommendations for curate-mcp

### One Concrete Starting Pin

```
vLLM         : 0.9.x  (e.g., pip install vllm==0.9.2)
PyTorch      : 2.7.0+cu128  (bundled by vLLM wheel)
CUDA toolkit : 12.8  (driver ≥ 560 on Linux target)
Python       : 3.11  (in-range for all components; 3.12 also fine)
Compute cap  : ≥ 7.5 required; target Ampere (8.0/8.6/8.9) for best perf
OS           : Linux (Ubuntu 22.04 LTS)
```

**Install command (on Linux deploy box):**
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install vllm==0.9.2 --extra-index-url https://download.pytorch.org/whl/cu128
```

**Why this pin?**

1. vLLM 0.9.x is well-documented, has a stable release (0.9.2), and the torch 2.7.0 / CUDA
   12.8 pairing is confirmed by both the vLLM team's PR #16859 and PyPI.
2. CUDA 12.8 has broad driver support (≥ 560) — most recent cloud instances and consumer GPUs
   with drivers from late 2024+ will satisfy this.
3. Python 3.11 is stable and compatible with every component in the TRL/transformers/vLLM
   stack; 3.12 is also fine but has slightly fewer pre-built wheels for older transitive deps.
4. This pin does NOT require CUDA 13.x or driver ≥ 580, giving flexibility with older cloud
   instances.

### Alternative: Latest Stable (higher risk)

If the deploy box has a driver ≥ 580 and you want the current PyPI release:
```bash
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu130
# → installs vLLM 0.23.0, torch ~2.11, CUDA 13.0
```

This is less tested in a single-consumer-GPU RL training context as of June 2026. Upgrade
only after verifying the full pipeline at the conservative pin.

---

## 9. Open Questions / Risks

1. **vLLM + TRL (GRPOTrainer) torch version conflict.** TRL and vLLM must agree on the same
   torch version. Verify `pip show trl` after install; if TRL requires a different torch,
   build from source or pin explicitly. As of mid-2025, TRL tracked PyTorch 2.7+, consistent
   with vLLM 0.9.x.

2. **LoRA adapter re-loading during GRPO rollout.** vLLM supports LoRA via `--enable-lora`,
   but GRPO workflows that swap weights between training steps may need the `vllm` engine to
   reload adapters — verify this does not cause CUDA OOM on a single GPU.

3. **FlashAttention-2 availability.** vLLM bundles or pulls FlashInfer; ensure the installed
   version matches the CUDA/PyTorch combo. The 0.9.x series worked with flashinfer ≥ 0.2.x.

4. **Volta (cc 7.0) exclusion.** If the deploy box has a V100, you cannot use vLLM ≥ 0.9.x
   with CUDA 12.8 wheels. Workaround: custom-build with CUDA 12.6 or use vLLM ≤ 0.8.x.

5. **Windows dev vs. Linux deploy mismatch.** No vLLM code will run on the Windows host —
   tests referencing vLLM must be mocked or skipped in the Windows dev environment. Plan CI
   against a Linux runner.

6. **CUDA 13.0 / PyTorch 2.11 churn.** The jump to vLLM 0.20+ with CUDA 13.0 was rapid and
   involved breaking changes (C++20, default wheel swap). This pin range is still settling;
   community issue reports from 2026-Q1 show some ARM64 CUDA 13.x library mismatches
   (vllm#28669). Conservatively avoid the 0.20+ frontier until it stabilizes further.

---

## Sources

- [vLLM GPU Installation Docs (stable)](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/)
- [vLLM CPU Installation Docs (stable)](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/)
- [vLLM Releases · GitHub](https://github.com/vllm-project/vllm/releases)
- [vLLM PR #16859: Update PyTorch to 2.7.0 (confirms 0.9.0 pin)](https://github.com/vllm-project/vllm/pull/16859)
- [vLLM RFC #27767: Coordinating vLLM and PyTorch release timelines](https://github.com/vllm-project/vllm/issues/27767)
- [vLLM on PyPI (v0.23.0, Jun 2026)](https://pypi.org/project/vllm/)
- [vllm-project/vllm CI Update PyTorch Version docs](https://docs.vllm.ai/en/stable/contributing/ci/update_pytorch_version/)
- [PyTorch 2.7 Release Blog (CUDA 12.8 primary)](https://pytorch.org/blog/pytorch-2-7/)
- [PyTorch Issue #157517: Drop Maxwell/Pascal/Volta for CUDA 12.8+ in 2.8/2.9](https://github.com/pytorch/pytorch/issues/157517)
- [NVIDIA CUDA 13.0.3 Release Notes (driver ≥ 580.126.20)](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-toolkit-release-notes/index.html)
- [NVIDIA vLLM Release 25.12 (CUDA 13.1.0, torch 2.10 dev, vLLM 0.11.1)](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-25-12.html)
- [NVIDIA vLLM Release 25.09 (CUDA 13.0)](https://docs.nvidia.com/deeplearning/frameworks/vllm-release-notes/rel-25-09.html)
- [vLLM on Windows 2026 — fazm.ai community article](https://fazm.ai/t/vllm-windows-support-2026)
- [Getting vLLM v0.9.2 working on CUDA 12.4 (workaround article)](https://medium.com/@voycey/getting-vllm-v0-9-2-working-on-cuda-12-4-on-qnap-driver-550-76-37cdf3f04942)
- [vLLM X/Twitter announcement: v0.12.0 + PyTorch 2.9 + CUDA 12.9](https://x.com/vllm_project/status/1996947375827701892)

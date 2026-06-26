# The `verifiers` Library: Architecture, MCP Fit, and Recommendation for curate-mcp

**Question:** What is the `verifiers` library and does it fit a multi-turn MCP tool-use RL environment? Cover its architecture, rollout and reward mechanics, trainer integration, MCP/Python tool wrapping, install footprint, OS support, maturity, and licensing. Recommend: adopt verifiers or hand-roll?

**TL;DR:**
- `verifiers` (PrimeIntellect-ai, MIT, v0.1.14, May 2026) is a batteries-included framework for building multi-turn RL environments around LLMs; it natively includes `MCPEnv` that wraps MCP servers and exposes their tools to the model automatically.
- The rollout loop, reward (Rubric) system, parser layer, and dataset handling are all production-ready and well-abstracted; the API is beginner-friendly and extensively documented.
- Its primary trainer path (`prime-rl`) requires NVIDIA GPU + Linux + vLLM and does NOT support Windows or CPU-only runs; the built-in `GRPOTrainer`/`vf.RLTrainer` also requires GPU.
- For the **current curate-mcp milestone** (mock-MCP + stub-model dry run, no training), `verifiers` can be adopted for the environment/rollout/reward layer WITHOUT invoking the trainer — the environment classes work standalone against any OpenAI-compatible API endpoint.
- **Recommendation: ADOPT `verifiers` for the environment layer, deferred-connect for training.** Avoids reinventing rollout/reward/tool-dispatch; the `MCPEnv` class is a direct fit; the training integration question is deferred until a GPU is available.
- The key risk is library churn (Beta, 50 releases since 2024) and Windows friction for dev; mitigate by pinning version and running envs against a local OpenAI-compatible stub.

---

## 1. What Is `verifiers`?

`verifiers` is a Python library (originally by Will Brown / `willccbb`, now maintained under `PrimeIntellect-ai`) for building **RL training environments and evaluation harnesses for LLMs**. Every environment bundles three things:

- **Dataset** — prompts + expected answers (or structured task data)
- **Harness** — tools, sandboxes, or context managers the model interacts with
- **Rubric** — one or more reward functions that score completed rollouts

Environments are self-contained, composable, and serve triple duty: RL training, capability evaluation, and synthetic data generation.

**Version / maturity:** v0.1.14 (May 7, 2026), 50+ releases, "Beta" (PyPI classifier). Actively maintained by Prime Intellect team. MIT license. Python >=3.10, <3.14.

---

## 2. Architecture: Class Hierarchy

```
Environment (abstract base)
├── SingleTurnEnv          # Q&A; max_turns=1 special case
└── MultiTurnEnv           # core rollout loop (abstract)
    ├── ToolEnv            # Python function tools; auto-extracts schemas
    │   ├── StatefulToolEnv    # per-rollout session/state injection
    │   └── MCPEnv             # wraps MCP servers; exposes tools automatically
    ├── SandboxEnv / PythonEnv # containerised code execution
    ├── GymEnv             # OpenAI Gym-compatible
    ├── BrowserEnv         # Browserbase browser automation
    ├── CliAgentEnv        # remote sandbox with API interception
    └── OpenCodeEnv / OpenCodeRLMEnv  # benchmark agent execution
```

`EnvGroup` supports multi-task routing across environments.

Supporting classes:
- **Rubric** — aggregates weighted reward functions; variants: `JudgeRubric` (LLM judge), `ToolRubric` (tool-call tracking), `RubricGroup`
- **Parser** — extracts structured outputs: `Parser` (base), `ThinkParser` (reasoning vs answer), `XMLParser` (tagged fields)
- **Taskset / Harness / Env** (v0.1.14 "v1 API") — config-driven pattern that avoids subclassing for most use-cases

---

## 3. Multi-Turn Rollout Mechanics

Each call to `env.rollout()` follows this sequence:

1. `setup_state(state)` — initialise per-rollout resources (sessions, counters, MCP connections)
2. **Loop until stop condition:**
   - Assemble prompt messages via `get_prompt_messages(state)`
   - Call model (via vLLM or any OpenAI-compatible endpoint)
   - Evaluate `@vf.stop`-decorated conditions (error, max_turns, token limit, custom)
   - Call `env_response(messages, state)` — subclass fills this in (tool dispatch, game feedback, etc.)
3. `render_completion(state)` — assemble final conversation
4. `@vf.cleanup` methods — release resources (close MCP connections, etc.)

`add_trajectory_step(state, step)` allows **per-turn intermediate rewards**, not just terminal rewards — important for turn-level credit assignment in multi-turn RL.

Rollouts run concurrently on a single asyncio event loop. Tools must be `async` to avoid serialising all concurrent rollouts. `set_concurrency(n)` scales thread/process pools.

---

## 4. Reward / Rubric System

```python
async def correct_answer(completion, answer) -> float:
    # named parameters auto-injected from rollout state
    ...

rubric = vf.Rubric(funcs=[correct_answer], weights=[1.0])
```

- **Named-parameter injection:** functions declare which rollout fields they need (`completion`, `prompt`, `answer`, `info`, `state`); framework injects them.
- **Group functions:** plural names (`completions`, `answers`) signal group-level scoring — receives all K rollouts in a GRPO group, returns list of floats.
- **Weights:** sum to final scalar reward; `weight=0` functions are observability-only metrics.
- **State sharing:** earlier reward functions can write to `state`; later ones can read it.
- **`JudgeRubric`:** uses a separate LLM as judge — useful when correctness is hard to check programmatically.

---

## 5. MCPEnv: Native MCP Support

`MCPEnv` extends `ToolEnv` and is the direct answer to curate-mcp's use-case:

```python
mcp_servers = [
    {
        "name": "my-server",
        "command": "python",
        "args": ["-m", "my_mcp_server"],
    },
]

env = vf.MCPEnv(
    mcp_servers=mcp_servers,
    dataset=dataset,
    rubric=rubric,
    max_turns=10,
)
```

- Automatically connects to MCP servers via subprocess (stdio transport)
- Discovers and exposes all server tools to the model using OpenAI function-calling schema
- Manages connection lifecycle (`setup_state` / `@vf.cleanup`)
- Currently in `verifiers.envs.experimental`; requires `pip install verifiers[all]` or explicit import

**ToolEnv** (parent) handles arbitrary Python async functions as tools — useful for wrapping a mock MCP server without the full MCP protocol during early smoke-tests.

---

## 6. Trainer Integration

| Trainer | Status | GPU Required? | Windows? |
|---|---|---|---|
| `vf.RLTrainer` (built-in, replaces `vf.GRPOTrainer` since v0.1.7) | Included | Yes (2–16 GPU, Accelerate/DeepSpeed) | No |
| `prime-rl` (PrimeIntellect) | Separate repo | Yes (NVIDIA mandatory, FSDP2 + vLLM, 1–1000+ GPU) | No |
| TRL `GRPOTrainer` | NOT officially integrated | Separate | Partial |

**vLLM** is used for inference during training (GPU-to-GPU NCCL weight transfer). For the **environment/rollout layer only**, any OpenAI-compatible API server works — including a local `transformers`-based server, `llama-cpp-python`, or even the Anthropic API via an adapter. The trainer is a separate concern.

Key point: you can instantiate `vf.MCPEnv`, run `env.rollout()` in a loop, collect completions and rewards, and compute GRPO advantages **without** the built-in trainer — the env layer is decoupled.

---

## 7. Install Footprint and OS Support

```
pip install verifiers          # core only
pip install "verifiers[all]"   # includes MCPEnv (experimental) and extras
```

- **Core footprint:** lightweight — no PyTorch/vLLM pulled in by default; those come in via `[rl]` or `[all]` extras.
- **Python:** 3.10–3.13
- **OS:** No explicit Windows restriction in PyPI metadata (platform-independent wheel). However:
  - `prime-rl` trainer: Linux only, NVIDIA GPU mandatory
  - `vLLM`: Linux/macOS preferred; Windows support is experimental and limited (no CUDA on Windows WSL caveats)
  - The env/rollout layer itself (no trainer, no vLLM) **should work on Windows** — it's pure Python asyncio + subprocess MCP transport
- **uv** is recommended (not required) for workspace management in the Prime Intellect docs

---

## 8. Maturity, Stability, Risks

- **Active development:** 50 releases, latest v0.1.14 (May 2026). API has been refactored multiple times (GRPOTrainer → RLTrainer → v1 Taskset/Harness/Env API).
- **Documented churn:** context-dropping bugs, transport hardening, sandbox lifecycle fixes noted in changelogs through v0.1.12–v0.1.14.
- **MCPEnv is experimental:** in `verifiers.envs.experimental`; API may change.
- **Beta classifier:** not production-stable by their own labelling.
- **Mitigation:** pin version (`verifiers==0.1.14`), write thin adapter wrappers around the env classes so curate-mcp is insulated from upstream API changes.

---

## 9. Licensing

**MIT License.** No restrictions on commercial use, modification, or redistribution. Compatible with all dependencies curate-mcp uses.

---

## 10. Recommendations for curate-mcp

### Decision: ADOPT `verifiers` for the environment layer

**Rationale:**

The current milestone is: mock-MCP server + stub-model dry run, no training, no spend. The deliverable is a rollout loop that exercises multi-turn MCP tool-calling and computes verifiable rewards — exactly what `verifiers.MCPEnv` does out of the box.

| Concern | verifiers | Hand-roll |
|---|---|---|
| Multi-turn rollout loop | Built-in (`MultiTurnEnv`) | Must write from scratch |
| MCP server wrapping | `MCPEnv` (experimental but functional) | Write MCP client + tool dispatch |
| Reward aggregation | `Rubric` system, flexible | Simple dict; grows messy |
| Parser / structured output | `ThinkParser`, `XMLParser` | Regex ad-hoc |
| GRPO group scoring | Group rubric functions | Implement manually |
| Windows dev compatibility (env only) | Yes (no trainer needed) | Yes |
| Future trainer integration | `vf.RLTrainer` or `prime-rl` native | Must write glue code |
| Learning curve | Medium (docs good, API stable enough) | Low short-term, high long-term |

**What "adopt" means for the milestone:**
1. `pip install "verifiers[all]"` — no GPU needed for env layer
2. Stand up a mock MCP server (Python + FastMCP or raw `mcp` SDK)
3. Wrap it in `vf.MCPEnv` with a toy dataset (3–5 tool-use prompts)
4. Define a `Rubric` with a stub reward function (e.g. tool-call count check)
5. Run `env.rollout()` against a stub model (random or tiny transformers model via OpenAI-compat adapter)
6. Verify multi-turn trajectory is logged; reward is computed

**What "adopt" implies later (training phase):**
- Switch inference endpoint to vLLM (Linux, GPU)
- Wire `vf.RLTrainer` or `prime-rl` for GRPO
- MCPEnv and Rubric carry forward unchanged — zero rework on the env side

**If hand-rolling instead:**
- Faster to a first smoke-test (less to read)
- But reproduces rollout/reward/tool-dispatch machinery already in verifiers
- Significant glue code needed when adding training — reconnect to GRPO manually
- Harder to benchmark or share with community

**Verdict: adopt verifiers.** The env-layer is usable now on Windows without GPU; it directly models the curate-mcp problem shape; and it plugs into the training phase without architectural change.

---

## 11. Open Questions / Risks

1. **MCPEnv Windows subprocess transport** — MCP stdio transport uses subprocess; should work on Windows but untested in CI. Risk: low; mitigation: test early with a minimal FastMCP server.
2. **MCPEnv API stability** — it's in `experimental`; a v0.2 rename is plausible. Mitigation: thin adapter wrapper in `src/curate_mcp/env/`.
3. **Stub-model compatibility** — need an OpenAI-compatible server that works CPU-only on Windows. Options: `llama-cpp-python` server (supports tool-calling), `text-generation-inference` CPU mode, or a purpose-built stub that returns valid JSON tool calls. Must be verified.
4. **prime-rl vs TRL GRPO** — curate-mcp's CLAUDE.md lists TRL `GRPOTrainer` as the preferred trainer; `verifiers` does not officially integrate TRL. The env layer is decoupled from the trainer, so both paths remain open — but integration code will need to be written. Flag this for Phase 3.
5. **Version pinning** — given 50 releases in ~18 months, pin `verifiers==0.1.14` in `pyproject.toml` from day one.

---

## Sources

- [GitHub: PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers)
- [Prime Intellect Docs: Environments](https://docs.primeintellect.ai/verifiers/environments)
- [verifiers on PyPI (v0.1.14)](https://pypi.org/project/verifiers/)
- [Verifiers ReadTheDocs (stable)](https://verifiers.readthedocs.io/en/stable/)
- [verifiers/docs/environments.md (GitHub)](https://github.com/PrimeIntellect-ai/verifiers/blob/main/docs/environments.md)
- [GitHub: PrimeIntellect-ai/prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)
- [DeepWiki: willccbb/verifiers architecture](https://deepwiki.com/willccbb/verifiers)
- [Latent Space Podcast: Multi-Turn RL for Multi-Hour Agents with Will Brown](https://www.latent.space/p/willccbb)
- [PrimeIntellect-ai/verifiers v0.1.9 release notes](https://newreleases.io/project/github/PrimeIntellect-ai/verifiers/release/v0.1.9)
- [arXiv: Reinforcing Multi-Turn Reasoning via Turn-Level Credit Assignment](https://arxiv.org/html/2505.11821v1)

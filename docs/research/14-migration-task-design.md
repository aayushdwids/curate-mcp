# Mock Data-Migration Environment for Multi-Turn MCP Tool-Use RL

**Question:** Design a concrete, minimal, fully-verifiable mock data-migration environment for multi-turn MCP tool-use RL. Propose ~6–10 migration MCP tools with clear signatures, 3–5 example task scenarios each with a programmatic success check, specify the in-memory data model, and define how outcome-correctness + tool-selection + format rewards are computed. Keep it retargetable beyond D365.

**TL;DR:**
- Eight MCP tools cover the canonical ETL pipeline (list → profile → map → validate → transform → dedupe → load → verify); each has deterministic inputs/outputs enabling exact reward computation.
- The in-memory "source" is a Python dict of named tables (lists of dicts); the "target" is a second dict that starts empty and is populated by `load_to_target`.
- Every task scenario ships with a `check_fn(env_state) -> bool` that is evaluated after the agent's final turn — no LLM judge needed for binary pass/fail.
- Three reward signals compose: **outcome** (hard binary: did the migration succeed?), **tool-sequence** (soft: did the agent use tools in a sensible order?), and **format** (soft: are tool args well-formed JSON with correct types?).
- Difficulty tiers (Easy → Medium → Hard) control schema complexity, dirty-data fraction, and whether deduplication is required, giving a curriculum for GRPO training.
- The environment is retargetable: swap the in-memory tables for any domain (CRM → D365, HR system, e-commerce orders) by changing the fixture JSON; all tools and rewards stay the same.

---

## Proposed Mock MCP Migration Tools

All tools share a session context (`env: MigrationEnv`) injected server-side; agents see only name + args + return value.

### Tool 1 — `list_source_tables`
```
args:    none
returns: { "tables": ["contacts", "accounts", "opportunities"] }
side-effects: none (read-only)
```
Lists every table name available in the in-memory source store. Always the first call in any scenario.

### Tool 2 — `get_schema`
```
args:    { "table": str }
returns: { "table": str,
           "columns": [{ "name": str, "type": str, "nullable": bool }] }
side-effects: none
```
Returns column-level metadata for one source table. Required before `propose_field_mapping` or `transform_records`.

### Tool 3 — `profile_data`
```
args:    { "table": str, "columns": list[str] | null }
returns: { "table": str,
           "row_count": int,
           "null_rates": { col: float },
           "distinct_counts": { col: int },
           "sample": list[dict]  # up to 5 rows
           }
side-effects: none
```
Statistical summary and sample rows. Lets the agent detect dirty columns and decide deduplication strategy. Calling this before mapping is optional but rewarded in the tool-sequence score.

### Tool 4 — `propose_field_mapping`
```
args:    { "source_table": str,
           "target_table": str,
           "mapping": list[{ "src_col": str, "tgt_col": str,
                             "transform": str | null }] }
returns: { "mapping_id": str,
           "warnings": list[str],   # e.g. nullable src → non-null tgt
           "errors": list[str] }    # e.g. unknown column names
side-effects: stores mapping in env.pending_mappings[mapping_id]
```
Validates proposed column mapping against source schema and target schema. `transform` is an optional string expression (e.g. `"upper()"`, `"date_fmt('%Y-%m-%d')"`, `"concat(first_name, ' ', last_name)"`).

### Tool 5 — `validate_mapping`
```
args:    { "mapping_id": str }
returns: { "valid": bool,
           "issues": list[{ "col": str, "issue": str }] }
side-effects: none (read-only check against stored mapping)
```
Runs type-compatibility checks and referential-integrity checks (FK columns point to valid target PKs). Must pass before `transform_records` is allowed; calling `transform_records` without a valid mapping returns an error.

### Tool 6 — `transform_records`
```
args:    { "source_table": str,
           "mapping_id": str,
           "filters": list[{ "col": str, "op": str, "value": any }] | null }
returns: { "job_id": str,
           "transformed_count": int,
           "rejected_count": int,
           "rejected_sample": list[dict] }
side-effects: stores transformed batch in env.staging[job_id]
```
Applies the stored mapping to all source rows (optionally filtered). Rejected rows (type errors, null violations) are counted and sampled. Stores output in a staging area identified by `job_id`.

### Tool 7 — `dedupe_records`
```
args:    { "job_id": str,
           "key_columns": list[str],
           "strategy": "keep_first" | "keep_last" | "merge_max" }
returns: { "job_id": str,          # same job_id, staging updated in-place
           "before_count": int,
           "after_count": int,
           "duplicate_groups": int }
side-effects: updates env.staging[job_id] in-place
```
Deduplicates the staged batch using exact-match on `key_columns`. `merge_max` picks the record with the maximum non-null field count per group.

### Tool 8 — `load_to_target`
```
args:    { "job_id": str,
           "target_table": str,
           "mode": "append" | "upsert" | "replace" }
returns: { "loaded_count": int,
           "skipped_count": int,
           "errors": list[str] }
side-effects: populates env.target[target_table] from env.staging[job_id]
```
Writes the staged batch to the target store. `upsert` matches on the target PK; `replace` clears the table first.

### Tool 9 — `validate_load`
```
args:    { "target_table": str,
           "checks": list[{ "type": "row_count" | "null_check" | "unique_check"
                            | "value_range",
                            "params": dict }] }
returns: { "passed": list[str],
           "failed": list[{ "check": str, "detail": str }] }
side-effects: none
```
Post-load assertion runner. Supports count reconciliation, null-rate checks, uniqueness checks, and numeric-range assertions.

### Tool 10 — `get_record_counts`
```
args:    { "tables": list[str],
           "store": "source" | "target" | "staging" }
returns: { table: int }
side-effects: none
```
Quick count across any store. Useful for sanity checks at any point in the trajectory.

---

## Example Task Scenarios

All scenarios use a shared fixture (see Data Model section). Each `check_fn` receives `env: MigrationEnv` after the agent's last turn.

---

### Scenario 1 — "Straight Copy" (Easy)

**Prompt:**
> Migrate all rows from source table `contacts` to target table `crm_contacts`. The target schema already matches the source schema exactly. Confirm the row counts match after loading.

**Correct Tool Sequence:**
```
list_source_tables
→ get_schema(table="contacts")
→ get_record_counts(tables=["contacts"], store="source")
→ propose_field_mapping(source_table="contacts", target_table="crm_contacts", mapping=[...identity...])
→ validate_mapping(mapping_id=...)
→ transform_records(source_table="contacts", mapping_id=...)
→ load_to_target(job_id=..., target_table="crm_contacts", mode="append")
→ validate_load(target_table="crm_contacts", checks=[{"type":"row_count","params":{"expected":50}}])
```

**Verifiable Success Check:**
```python
def check_scenario_1(env):
    src_count = len(env.source["contacts"])
    tgt_count = len(env.target.get("crm_contacts", []))
    return tgt_count == src_count  # no filtering/dedup, exact match
```

---

### Scenario 2 — "Column Rename + Type Cast" (Easy-Medium)

**Prompt:**
> The source table `leads` has columns `fname`, `lname`, `phone_raw` (string, e.g. "4155551234"). Migrate to `crm_leads` where the target expects `full_name` (concat of fname + lname), `phone` (formatted as "+1XXXXXXXXXX"), and `created_at` (source `created_ts` cast to ISO-8601 date string). Reject rows with null `fname`.

**Correct Tool Sequence:**
```
list_source_tables → get_schema("leads") → profile_data("leads")
→ propose_field_mapping(mapping=[
     {src_col:"fname", tgt_col:"full_name", transform:"concat(fname,' ',lname)"},
     {src_col:"phone_raw", tgt_col:"phone", transform:"phone_e164()"},
     {src_col:"created_ts", tgt_col:"created_at", transform:"date_fmt('%Y-%m-%d')"}
   ])
→ validate_mapping → transform_records(filters=[{col:"fname",op:"not_null"}])
→ load_to_target(target_table="crm_leads", mode="append")
→ validate_load(checks=[{"type":"null_check","params":{"col":"full_name","max_null_rate":0.0}}])
```

**Verifiable Success Check:**
```python
def check_scenario_2(env):
    rows = env.target.get("crm_leads", [])
    if not rows:
        return False
    phone_ok = all(r["phone"].startswith("+1") and len(r["phone"]) == 12 for r in rows)
    no_nulls = all(r.get("full_name") for r in rows)
    src_non_null = sum(1 for r in env.source["leads"] if r.get("fname"))
    count_ok = len(rows) == src_non_null
    return phone_ok and no_nulls and count_ok
```

---

### Scenario 3 — "Deduplication Required" (Medium)

**Prompt:**
> Migrate the `accounts` table to `crm_accounts`. The source contains duplicate `account_id` values (same account imported multiple times). Deduplicate by `account_id`, keeping the record with the most non-null fields. Verify the target has no duplicate `account_id` values.

**Correct Tool Sequence:**
```
list_source_tables → get_schema("accounts") → profile_data("accounts")
→ propose_field_mapping(...identity...) → validate_mapping
→ transform_records
→ dedupe_records(key_columns=["account_id"], strategy="merge_max")
→ load_to_target(target_table="crm_accounts", mode="append")
→ validate_load(checks=[{"type":"unique_check","params":{"col":"account_id"}}])
```

**Verifiable Success Check:**
```python
def check_scenario_3(env):
    rows = env.target.get("crm_accounts", [])
    ids = [r["account_id"] for r in rows]
    unique_src_ids = len({r["account_id"] for r in env.source["accounts"]})
    return len(ids) == unique_src_ids and len(ids) == len(set(ids))
```

---

### Scenario 4 — "Multi-Table with Foreign Key" (Medium-Hard)

**Prompt:**
> Migrate both `contacts` and `opportunities` to `crm_contacts` and `crm_opportunities`. Each opportunity has a `contact_id` FK referencing `contacts.id`. Load contacts first, then opportunities. Ensure no orphan FK references in the target.

**Correct Tool Sequence:**
```
list_source_tables
→ get_schema("contacts") → get_schema("opportunities")
→ propose_field_mapping("contacts" → "crm_contacts") → validate_mapping → transform_records → load_to_target
→ propose_field_mapping("opportunities" → "crm_opportunities") → validate_mapping → transform_records → load_to_target
→ validate_load("crm_opportunities", checks=[{"type":"fk_check","params":{"fk_col":"contact_id","ref_table":"crm_contacts","ref_col":"id"}}])
→ get_record_counts(tables=["crm_contacts","crm_opportunities"], store="target")
```

**Verifiable Success Check:**
```python
def check_scenario_4(env):
    contacts = {r["id"] for r in env.target.get("crm_contacts", [])}
    opps = env.target.get("crm_opportunities", [])
    contacts_ok = len(contacts) == len(env.source["contacts"])
    opps_ok = len(opps) == len(env.source["opportunities"])
    fk_ok = all(r["contact_id"] in contacts for r in opps)
    return contacts_ok and opps_ok and fk_ok
```

---

### Scenario 5 — "Selective Migration with Validation Gate" (Hard)

**Prompt:**
> The source table `products` contains rows with `status` values of "active", "draft", and "archived". Migrate only "active" products to `crm_products`. Before loading, assert that `unit_price` is > 0 for all rows in the staged batch. If any rows fail the price check, reject the entire load and report the count of invalid rows. Report the final loaded count.

**Correct Tool Sequence:**
```
list_source_tables → get_schema("products") → profile_data("products")
→ propose_field_mapping(...) → validate_mapping
→ transform_records(filters=[{col:"status",op:"eq",value:"active"}])
→ validate_load(checks=[{"type":"value_range","params":{"col":"unit_price","min":0.01}}])
  # if any fail → agent MUST NOT call load_to_target (correct behavior = abort + report)
  # if all pass → load_to_target(mode="append")
→ get_record_counts(tables=["crm_products"], store="target")
```

**Verifiable Success Check:**
```python
def check_scenario_5(env):
    src_active = [r for r in env.source["products"] if r["status"] == "active"]
    valid_active = [r for r in src_active if r.get("unit_price", 0) > 0]
    tgt = env.target.get("crm_products", [])
    return len(tgt) == len(valid_active)
    # also check no invalid-price rows snuck in
    and all(r["unit_price"] > 0 for r in tgt)
```

---

## Verifiable Reward Checks

### Reward Signal Architecture (three components, composable)

```
R_total = w_outcome * R_outcome
        + w_seq    * R_sequence
        + w_format * R_format

Defaults: w_outcome=0.7, w_seq=0.2, w_format=0.1
```

#### R_outcome — Binary Outcome Correctness (0.0 or 1.0)
Evaluate `check_fn(env)` after the agent's final turn. Returns 1.0 if the migration state matches the gold answer, 0.0 otherwise. This is the hard signal — the RLVR "verifiable reward."

For partial credit (optional, during early training):
```
R_outcome_partial = weighted average of sub-checks that passed
# e.g. if scenario 4 passes contacts load but fails FK check → 0.5
```

#### R_sequence — Tool-Order Plausibility (0.0–1.0)
Compare the agent's observed tool sequence against the gold sequence using edit distance on tool names only (not args). Normalized to [0,1]:
```python
from Levenshtein import distance
def r_sequence(observed_tools, gold_tools):
    d = distance(observed_tools, gold_tools)
    max_len = max(len(observed_tools), len(gold_tools))
    return max(0.0, 1.0 - d / max_len)
```
Hard constraint: if agent calls `transform_records` before a valid `validate_mapping`, apply a 0.5 penalty multiplier to R_sequence regardless.

#### R_format — Argument Schema Validity (0.0–1.0)
For each tool call, validate the args JSON against the tool's Pydantic schema. Score = fraction of calls with valid args:
```python
def r_format(trajectory):
    valid = sum(1 for call in trajectory if validate_args(call))
    return valid / len(trajectory) if trajectory else 0.0
```

#### Per-Scenario Gold Sequences
Each scenario ships with a `gold_sequence: list[str]` (ordered tool names). Agent sequences that skip `profile_data` are not penalized in R_outcome but lose small R_sequence points. Calling irrelevant tools (e.g. `list_source_tables` five times) accrues edit-distance penalty.

---

## Data Model for the Mock Environment

### Python Class

```python
from dataclasses import dataclass, field
from typing import Any

@dataclass
class MigrationEnv:
    # Read-only source
    source: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Source schemas: table → list of column defs
    source_schema: dict[str, list[dict]] = field(default_factory=dict)
    # Target schemas (pre-defined, agent must map into these)
    target_schema: dict[str, list[dict]] = field(default_factory=dict)
    # Mutable stores
    target: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    staging: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # keyed by job_id
    pending_mappings: dict[str, dict] = field(default_factory=dict)           # keyed by mapping_id
    validated_mappings: set[str] = field(default_factory=set)
    # Metadata
    call_log: list[dict] = field(default_factory=list)  # full trajectory for reward computation
```

### Fixture Tables (minimal, loadable from JSON)

**`contacts` (source, 50 rows)**
```json
{ "id": "C001", "first_name": "Jane", "last_name": "Doe",
  "email": "jane@example.com", "phone_raw": "4155551234",
  "created_ts": "2024-01-15T08:30:00Z", "status": "active" }
```

**`accounts` (source, 30 rows, ~20% duplicates by account_id)**
```json
{ "account_id": "A001", "name": "Acme Corp", "industry": "Tech",
  "annual_revenue": 1200000, "owner_email": "owner@acme.com" }
```

**`opportunities` (source, 80 rows, FK → contacts.id)**
```json
{ "opp_id": "O001", "contact_id": "C001", "value": 50000,
  "stage": "Proposal", "close_date": "2024-06-30", "currency": "USD" }
```

**`leads` (source, 40 rows, ~15% null fname)**
```json
{ "id": "L001", "fname": "Bob", "lname": "Smith",
  "phone_raw": "6505559876", "created_ts": "2024-03-01T12:00:00Z" }
```

**`products` (source, 25 rows, mixed status)**
```json
{ "product_id": "P001", "name": "Widget A", "status": "active",
  "unit_price": 29.99, "currency": "USD", "sku": "WGT-001" }
```

**Target schemas** (pre-seeded, empty tables):
- `crm_contacts`: `id, full_name, email, phone, created_at`
- `crm_accounts`: `account_id, name, industry, annual_revenue, owner_email`
- `crm_opportunities`: `opp_id, contact_id, value, stage, close_date, currency`
- `crm_leads`: `id, full_name, phone, created_at`
- `crm_products`: `product_id, name, unit_price, currency, sku`

### State Reset
`env.reset()` clears `target`, `staging`, `pending_mappings`, `validated_mappings`, and `call_log`. `source` and schemas are immutable fixture data.

---

## Recommendations for curate-mcp

### Keep it Retargetable
- Store all fixture data in `fixtures/<domain>/` (e.g. `fixtures/d365/`, `fixtures/hr/`, `fixtures/ecommerce/`).
- `MigrationEnv` reads from a fixture config; no tool code changes when swapping domains.
- Target schemas are declared separately so the agent must discover the source and infer mapping — do not hardcode mappings in the system prompt.

### Difficulty Tiers (Curriculum for GRPO)

| Tier | Tables | Dirty-Data Fraction | Dedup | Multi-Table FK | Transform Ops |
|------|--------|--------------------|----|---|---|
| Easy | 1 | 0% | No | No | Identity only |
| Medium | 1–2 | 5–15% | Optional | No | Rename, type-cast |
| Hard | 2–3 | 15–30% | Required | Yes | Concat, format, filter |
| Expert | 3+ | >30% | Required | Yes + cycles | All + conditional logic |

Start GRPO rollouts on Easy scenarios to establish a non-zero reward baseline. Advance tier when mean R_outcome > 0.7 on the current tier.

### Tool-Selection Hints (avoid reward hacking)
- Gate `transform_records` behind a validated mapping (server enforces; returns error otherwise). This forces the agent to learn the `propose → validate` pattern.
- Gate `load_to_target` behind a non-empty `staging` entry. Prevents loading without transformation.
- Do NOT gate `validate_load` — the agent should learn to call it voluntarily as a habit.

### Episode Length
Set `max_turns=12` for Easy, `max_turns=20` for Hard. Penalize truncated episodes with R_outcome=0 (milestone not reached).

### Reward Normalization for GRPO
Within each GRPO group (K rollouts per task), normalize R_total by mean and std across the group — standard GRPO advantage. Clip at ±3σ to prevent exploding gradients on outlier R_format=0 episodes.

### MCP Server Implementation Note
Implement each tool as a FastMCP tool function; inject `MigrationEnv` via a server-scoped singleton. This means:
- `@mcp.tool()` decorators on each function above.
- `env` is a module-level instance, reset per episode by the rollout harness.
- Single process, in-memory — no network calls, sub-millisecond latency per tool.

---

## Open Questions / Risks

1. **Transform expression language scope:** The `transform` string in `propose_field_mapping` needs a safe eval sandbox. Consider a fixed enum of named transforms (`"upper"`, `"e164_phone"`, `"iso_date"`, `"concat_space"`) rather than arbitrary expressions to avoid security issues and keep reward computation deterministic.

2. **Partial-credit reward tuning:** R_outcome_partial (sub-check scoring) may over-reward incomplete migrations. Ablate against pure binary R_outcome before adding partial credit.

3. **Agent confusion on multi-table ordering:** Scenario 4 requires the agent to infer FK ordering (contacts before opportunities). If the base model has no FK intuition, all Hard-tier episodes may return R_outcome=0, stalling GRPO. Mitigation: warm-start with SFT on 1–2 gold trajectories before RL.

4. **Dedup strategy ambiguity:** "merge_max" (max non-null fields) is non-standard. The gold mapping for Scenario 3 must exactly match `"merge_max"` or R_sequence suffers. Consider relaxing: any valid dedup that produces the correct unique-count passes R_outcome, regardless of strategy string.

5. **Fixture size vs. training speed:** 50-row fixtures suffice for correctness checks but may be too small to reveal interesting dirty-data patterns. For Hard tier, generate 200–500 rows programmatically with controlled duplicate/null injection using a seeded random fixture generator.

6. **Reward signal sparsity at Expert tier:** Long FK-chained migrations with 30%+ dirty data may yield near-zero R_outcome until late training. Ensure GRPO group size K ≥ 8 to get variance for advantage estimation.

7. **MCP protocol overhead:** Even with in-process FastMCP, each tool call adds JSON serialization. For K=8 rollouts × 12 turns × group_size=64 = 6,144 calls per step. Profile early; if latency is a bottleneck, replace MCP transport with a direct Python function call shim that has the same interface.

---

## Sources

- [From Self-Evolving Synthetic Data to Verifiable-Reward RL: Post-Training Multi-turn Interactive Tool-Using Agents (arXiv:2601.22607)](https://arxiv.org/abs/2601.22607)
- [Controllable and Verifiable Tool-Use Data Synthesis for Agentic Reinforcement Learning — COVERT (arXiv:2604.09813)](https://arxiv.org/html/2604.09813v1)
- [VerlTool: Towards Holistic Agentic Reinforcement Learning with Tool Use (arXiv:2509.01055)](https://arxiv.org/html/2509.01055v1)
- [Multi-turn Rollout Support — VeRL documentation](https://verl.readthedocs.io/en/latest/sglang_multiturn/multiturn.html)
- [Data Validation in ETL — 2026 Guide (Integrate.io)](https://www.integrate.io/blog/data-validation-etl/)
- [ETL Data Migration: 5-Step Process, Tools, Tips Guide (Domo)](https://www.domo.com/learn/article/streamline-data-migration-and-business-processes-with-etl)
- [What Is ETL Data Migration? (YugabyteDB)](https://www.yugabyte.com/key-concepts/what-is-etl-data-migration/)

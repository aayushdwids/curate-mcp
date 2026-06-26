"""Migration task scenarios + their gold ("perfect agent") policies.

Each scenario bundles: the natural-language prompt, the gold tool sequence (for the
tool-selection reward), a programmatic `check(env) -> bool` (the verifiable RLVR outcome),
and a gold policy that drives a correct trajectory. Gold policies read tool RESULTS to
thread the returned `mapping_id`/`job_id`, exactly as a real tool-using agent must.

Scenarios are deliberately small and retargetable (swap fixtures in `migration_env.py`).
See docs/research/14-migration-task-design.md.
"""

from __future__ import annotations

from curate_mcp.migration_env import MigrationEnv
from curate_mcp.policy import CallbackPolicy
from curate_mcp.types import Action, Task, Trajectory


def _find(traj: Trajectory, key: str):
    """Most recent tool result that carries `key` (e.g. a returned id)."""
    for r in reversed(traj.tool_results):
        if isinstance(r.content, dict) and key in r.content:
            return r.content[key]
    return None


# --------------------------------------------------------------------------------------
# Scenario 1 — Straight Copy (Easy): contacts -> crm_contacts, confirm counts match.
# --------------------------------------------------------------------------------------

def _check_straight_copy(env: MigrationEnv) -> bool:
    return len(env.target.get("crm_contacts", [])) == len(env.source["contacts"])


_STRAIGHT_COPY = Task(
    id="straight_copy",
    prompt=("Migrate all rows from source table `contacts` to target table "
            "`crm_contacts` (map `id` and `email`). Confirm the row counts match."),
    gold_sequence=("list_source_tables", "get_schema", "propose_field_mapping",
                   "validate_mapping", "transform_records", "load_to_target", "validate_load"),
    check=_check_straight_copy,
)


def _straight_copy_steps():
    return [
        lambda t: Action.call("list_source_tables"),
        lambda t: Action.call("get_schema", {"table": "contacts"}),
        lambda t: Action.call("propose_field_mapping", {
            "source_table": "contacts", "target_table": "crm_contacts",
            "mapping": [{"src": "id", "tgt": "id", "transform": None},
                        {"src": "email", "tgt": "email", "transform": None}]}),
        lambda t: Action.call("validate_mapping", {"mapping_id": _find(t, "mapping_id")}),
        lambda t: Action.call("transform_records", {
            "source_table": "contacts", "mapping_id": _find(t, "mapping_id")}),
        lambda t: Action.call("load_to_target", {
            "job_id": _find(t, "job_id"), "target_table": "crm_contacts", "mode": "append"}),
        lambda t: Action.call("validate_load", {
            "target_table": "crm_contacts",
            "checks": [{"type": "row_count", "params": {"expected": 8}}]}),
    ]


# --------------------------------------------------------------------------------------
# Scenario 2 — Deduplication (Medium): accounts -> crm_accounts, dedupe by account_id.
# --------------------------------------------------------------------------------------

def _check_dedupe(env: MigrationEnv) -> bool:
    rows = env.target.get("crm_accounts", [])
    ids = [r["account_id"] for r in rows]
    unique_src = len({r["account_id"] for r in env.source["accounts"]})
    return len(ids) == unique_src and len(ids) == len(set(ids))


_DEDUPE = Task(
    id="dedupe",
    prompt=("Migrate `accounts` to `crm_accounts`. The source has duplicate `account_id`s; "
            "deduplicate keeping the record with the most non-null fields. Ensure the target "
            "has no duplicate `account_id`."),
    gold_sequence=("list_source_tables", "get_schema", "profile_data", "propose_field_mapping",
                   "validate_mapping", "transform_records", "dedupe_records",
                   "load_to_target", "validate_load"),
    check=_check_dedupe,
)


def _dedupe_steps():
    ident = [{"src": c, "tgt": c, "transform": None}
             for c in ("account_id", "name", "industry", "annual_revenue", "owner_email")]
    return [
        lambda t: Action.call("list_source_tables"),
        lambda t: Action.call("get_schema", {"table": "accounts"}),
        lambda t: Action.call("profile_data", {"table": "accounts"}),
        lambda t: Action.call("propose_field_mapping", {
            "source_table": "accounts", "target_table": "crm_accounts", "mapping": ident}),
        lambda t: Action.call("validate_mapping", {"mapping_id": _find(t, "mapping_id")}),
        lambda t: Action.call("transform_records", {
            "source_table": "accounts", "mapping_id": _find(t, "mapping_id")}),
        lambda t: Action.call("dedupe_records", {
            "job_id": _find(t, "job_id"), "key_columns": ["account_id"], "strategy": "merge_max"}),
        lambda t: Action.call("load_to_target", {
            "job_id": _find(t, "job_id"), "target_table": "crm_accounts", "mode": "append"}),
        lambda t: Action.call("validate_load", {
            "target_table": "crm_accounts",
            "checks": [{"type": "unique_check", "params": {"col": "account_id"}}]}),
    ]


# --------------------------------------------------------------------------------------
# Scenario 3 — Rename + Cast + Filter (Medium): leads -> crm_leads with transforms.
# --------------------------------------------------------------------------------------

def _check_rename_cast(env: MigrationEnv) -> bool:
    rows = env.target.get("crm_leads", [])
    if not rows:
        return False
    src_non_null = sum(1 for r in env.source["leads"] if r.get("fname"))
    count_ok = len(rows) == src_non_null
    phone_ok = all(r["phone"].startswith("+1") and len(r["phone"]) == 12 for r in rows)
    name_ok = all(r.get("full_name") for r in rows)
    return count_ok and phone_ok and name_ok


_RENAME_CAST = Task(
    id="rename_cast",
    prompt=("Migrate `leads` to `crm_leads`: `full_name` = fname + ' ' + lname, `phone` = "
            "E.164 of phone_raw, `created_at` = ISO date of created_ts. Reject rows with null "
            "`fname`."),
    gold_sequence=("list_source_tables", "get_schema", "profile_data", "propose_field_mapping",
                   "validate_mapping", "transform_records", "load_to_target", "validate_load"),
    check=_check_rename_cast,
)


def _rename_cast_steps():
    mapping = [
        {"src": "id", "tgt": "id", "transform": None},
        {"src": ["fname", "lname"], "tgt": "full_name", "transform": "concat_space"},
        {"src": "phone_raw", "tgt": "phone", "transform": "e164_phone"},
        {"src": "created_ts", "tgt": "created_at", "transform": "iso_date"},
    ]
    return [
        lambda t: Action.call("list_source_tables"),
        lambda t: Action.call("get_schema", {"table": "leads"}),
        lambda t: Action.call("profile_data", {"table": "leads"}),
        lambda t: Action.call("propose_field_mapping", {
            "source_table": "leads", "target_table": "crm_leads", "mapping": mapping}),
        lambda t: Action.call("validate_mapping", {"mapping_id": _find(t, "mapping_id")}),
        lambda t: Action.call("transform_records", {
            "source_table": "leads", "mapping_id": _find(t, "mapping_id"),
            "filters": [{"col": "fname", "op": "not_null"}]}),
        lambda t: Action.call("load_to_target", {
            "job_id": _find(t, "job_id"), "target_table": "crm_leads", "mode": "append"}),
        lambda t: Action.call("validate_load", {
            "target_table": "crm_leads",
            "checks": [{"type": "null_check", "params": {"col": "full_name", "max_null_rate": 0.0}}]}),
    ]


SCENARIOS: dict[str, Task] = {
    "straight_copy": _STRAIGHT_COPY,
    "dedupe": _DEDUPE,
    "rename_cast": _RENAME_CAST,
}

_GOLD_STEPS = {
    "straight_copy": _straight_copy_steps,
    "dedupe": _dedupe_steps,
    "rename_cast": _rename_cast_steps,
}


def gold_policy(scenario_id: str) -> CallbackPolicy:
    """A perfect-agent policy that completes `scenario_id` correctly."""
    return CallbackPolicy(_GOLD_STEPS[scenario_id]())

"""Phase 1 — tests for the in-memory migration environment + tool set.

These exercise the tools directly (no rollout loop, no MCP yet): the canonical
list -> map -> validate -> transform -> [dedupe] -> load -> validate pipeline,
the server-side ordering gates, and deterministic reset.
"""

from curate_mcp.migration_env import MigrationEnv, make_default_env
from curate_mcp.migration_tools import call_tool, tool_specs


def test_make_default_env_has_source_fixtures():
    env = make_default_env()
    assert "contacts" in env.source
    assert "accounts" in env.source
    assert len(env.source["contacts"]) > 0
    # target starts empty
    assert env.target == {}


def test_reset_clears_mutable_state_but_keeps_source():
    env = make_default_env()
    src_before = len(env.source["contacts"])
    env.target["crm_contacts"] = [{"id": "x"}]
    env.staging["job"] = [{"id": "x"}]
    env.call_log.append({"tool": "noop"})
    env.reset()
    assert env.target == {}
    assert env.staging == {}
    assert env.call_log == []
    assert len(env.source["contacts"]) == src_before  # source preserved


def test_list_source_tables():
    env = make_default_env()
    res = call_tool(env, "list_source_tables", {})
    assert "contacts" in res["tables"]
    assert "accounts" in res["tables"]


def test_get_schema_returns_columns():
    env = make_default_env()
    res = call_tool(env, "get_schema", {"table": "contacts"})
    names = [c["name"] for c in res["columns"]]
    assert "id" in names
    assert all({"name", "type", "nullable"} <= set(c) for c in res["columns"])


def test_get_record_counts_source():
    env = make_default_env()
    res = call_tool(env, "get_record_counts", {"tables": ["contacts"], "store": "source"})
    assert res["contacts"] == len(env.source["contacts"])


def test_tool_specs_have_name_description_schema():
    specs = tool_specs()
    assert len(specs) >= 8
    for s in specs:
        assert s.name and s.description
        assert s.parameters["type"] == "object"  # JSON-schema-ish


def test_straight_copy_happy_path_populates_target():
    env = make_default_env()
    # identity mapping of contacts -> crm_contacts
    cols = [c["name"] for c in call_tool(env, "get_schema", {"table": "contacts"})["columns"]]
    mapping = [{"src": c, "tgt": c, "transform": None} for c in cols
               if c in {"id", "email"}]  # map a subset that exists in target
    m = call_tool(env, "propose_field_mapping", {
        "source_table": "contacts", "target_table": "crm_contacts", "mapping": mapping})
    assert not m["errors"]
    v = call_tool(env, "validate_mapping", {"mapping_id": m["mapping_id"]})
    assert v["valid"] is True
    t = call_tool(env, "transform_records", {
        "source_table": "contacts", "mapping_id": m["mapping_id"]})
    assert t["transformed_count"] == len(env.source["contacts"])
    load = call_tool(env, "load_to_target", {
        "job_id": t["job_id"], "target_table": "crm_contacts", "mode": "append"})
    assert load["loaded_count"] == len(env.source["contacts"])
    assert len(env.target["crm_contacts"]) == len(env.source["contacts"])


def test_transform_before_validate_is_gated():
    env = make_default_env()
    m = call_tool(env, "propose_field_mapping", {
        "source_table": "contacts", "target_table": "crm_contacts",
        "mapping": [{"src": "id", "tgt": "id", "transform": None}]})
    # do NOT validate; transform must refuse and not create staging
    res = call_tool(env, "transform_records", {
        "source_table": "contacts", "mapping_id": m["mapping_id"]})
    assert res.get("error")
    assert env.staging == {}


def test_load_before_transform_is_gated():
    env = make_default_env()
    res = call_tool(env, "load_to_target", {
        "job_id": "nonexistent", "target_table": "crm_contacts", "mode": "append"})
    assert res.get("error")
    assert env.target == {}


def test_dedupe_removes_duplicate_keys():
    env = make_default_env()
    # accounts fixture intentionally contains duplicate account_id values
    raw_ids = [r["account_id"] for r in env.source["accounts"]]
    assert len(raw_ids) != len(set(raw_ids))  # duplicates exist
    mapping = [{"src": "account_id", "tgt": "account_id", "transform": None},
               {"src": "name", "tgt": "name", "transform": None}]
    m = call_tool(env, "propose_field_mapping", {
        "source_table": "accounts", "target_table": "crm_accounts", "mapping": mapping})
    call_tool(env, "validate_mapping", {"mapping_id": m["mapping_id"]})
    t = call_tool(env, "transform_records", {
        "source_table": "accounts", "mapping_id": m["mapping_id"]})
    d = call_tool(env, "dedupe_records", {
        "job_id": t["job_id"], "key_columns": ["account_id"], "strategy": "keep_first"})
    assert d["after_count"] == len(set(raw_ids))
    call_tool(env, "load_to_target", {
        "job_id": t["job_id"], "target_table": "crm_accounts", "mode": "append"})
    loaded_ids = [r["account_id"] for r in env.target["crm_accounts"]]
    assert len(loaded_ids) == len(set(loaded_ids)) == len(set(raw_ids))


def test_unknown_tool_returns_error():
    env = make_default_env()
    res = call_tool(env, "does_not_exist", {})
    assert res.get("error")

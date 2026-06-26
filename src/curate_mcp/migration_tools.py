"""The migration tool set, defined once as plain functions over a `MigrationEnv`.

This is the single source of truth for tool behaviour: the in-process executor
(`tool_executor.py`) and the FastMCP mock server (`mcp_server.py`) both dispatch here,
so the protocol path and the test path can never diverge.

Design choices (see docs/research/14-migration-task-design.md):
- Transforms are a fixed NAMED ENUM, never arbitrary `eval` — deterministic + safe.
- Ordering preconditions are enforced server-side (gates), returning a structured
  `{"error": ...}` instead of mutating state, so the agent must learn propose -> validate
  -> transform -> load and cannot reward-hack by skipping steps.
"""

from __future__ import annotations

from typing import Any, Callable

from curate_mcp.migration_env import MigrationEnv
from curate_mcp.types import ToolSpec

# --------------------------------------------------------------------------------------
# Named transforms (safe, deterministic). Each maps one source row -> one target value.
# --------------------------------------------------------------------------------------


def _apply_transform(entry: dict[str, Any], row: dict[str, Any]) -> Any:
    src = entry.get("src")
    name = entry.get("transform")
    vals = [row.get(c) for c in src] if isinstance(src, list) else [row.get(src)]
    if name in (None, "identity"):
        return vals[0]
    if name == "upper":
        return str(vals[0]).upper()
    if name == "lower":
        return str(vals[0]).lower()
    if name == "concat_space":
        return " ".join(str(v) for v in vals if v is not None)
    if name == "e164_phone":
        digits = "".join(ch for ch in str(vals[0]) if ch.isdigit())
        return "+1" + digits[-10:]
    if name == "iso_date":
        return str(vals[0])[:10]
    raise ValueError(f"unknown transform: {name!r}")


TRANSFORMS = ("identity", "upper", "lower", "concat_space", "e164_phone", "iso_date")


def _match_filter(row: dict[str, Any], f: dict[str, Any]) -> bool:
    col, op, value = f.get("col"), f.get("op"), f.get("value")
    v = row.get(col)
    if op == "not_null":
        return v is not None
    if op == "is_null":
        return v is None
    if op == "eq":
        return v == value
    if op == "ne":
        return v != value
    if op == "gt":
        return v is not None and v > value
    if op == "lt":
        return v is not None and v < value
    if op == "in":
        return v in (value or [])
    raise ValueError(f"unknown filter op: {op!r}")


# --------------------------------------------------------------------------------------
# Tool handlers — each takes (env, **args) and returns a JSON-serialisable dict.
# --------------------------------------------------------------------------------------


def list_source_tables(env: MigrationEnv) -> dict:
    return {"tables": sorted(env.source.keys())}


def get_schema(env: MigrationEnv, table: str) -> dict:
    if table not in env.source_schema:
        return {"error": f"unknown source table: {table}"}
    return {"table": table, "columns": env.source_schema[table]}


def get_record_counts(env: MigrationEnv, tables: list[str], store: str = "source") -> dict:
    book = {"source": env.source, "target": env.target, "staging": env.staging}.get(store)
    if book is None:
        return {"error": f"unknown store: {store}"}
    return {t: len(book.get(t, [])) for t in tables}


def profile_data(env: MigrationEnv, table: str, columns: list[str] | None = None) -> dict:
    if table not in env.source:
        return {"error": f"unknown source table: {table}"}
    rows = env.source[table]
    cols = columns or [c["name"] for c in env.source_schema[table]]
    null_rates, distinct = {}, {}
    for c in cols:
        n = len(rows) or 1
        null_rates[c] = sum(1 for r in rows if r.get(c) is None) / n
        distinct[c] = len({r.get(c) for r in rows})
    return {"table": table, "row_count": len(rows), "null_rates": null_rates,
            "distinct_counts": distinct, "sample": rows[:5]}


def propose_field_mapping(env: MigrationEnv, source_table: str, target_table: str,
                          mapping: list[dict]) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    if source_table not in env.source_schema:
        errors.append(f"unknown source table: {source_table}")
    if target_table not in env.target_schema:
        errors.append(f"unknown target table: {target_table}")
    if errors:
        return {"mapping_id": None, "warnings": warnings, "errors": errors}

    src_cols = {c["name"] for c in env.source_schema[source_table]}
    tgt_cols = {c["name"] for c in env.target_schema[target_table]}
    for entry in mapping:
        srcs = entry["src"] if isinstance(entry.get("src"), list) else [entry.get("src")]
        for s in srcs:
            if s not in src_cols:
                errors.append(f"unknown source column: {s}")
        if entry.get("tgt") not in tgt_cols:
            errors.append(f"unknown target column: {entry.get('tgt')}")
        if entry.get("transform") not in (None, *TRANSFORMS):
            errors.append(f"unknown transform: {entry.get('transform')}")
    if errors:
        return {"mapping_id": None, "warnings": warnings, "errors": errors}

    mapping_id = env.next_id("map")
    env.pending_mappings[mapping_id] = {
        "source_table": source_table, "target_table": target_table, "mapping": mapping}
    return {"mapping_id": mapping_id, "warnings": warnings, "errors": []}


def validate_mapping(env: MigrationEnv, mapping_id: str) -> dict:
    if mapping_id not in env.pending_mappings:
        return {"valid": False, "issues": [{"col": "*", "issue": "unknown mapping_id"}]}
    issues: list[dict] = []  # (light checks; permissive by design for the milestone)
    if not issues:
        env.validated_mappings.add(mapping_id)
    return {"valid": not issues, "issues": issues}


def transform_records(env: MigrationEnv, source_table: str, mapping_id: str,
                      filters: list[dict] | None = None) -> dict:
    if mapping_id not in env.validated_mappings:
        return {"error": "mapping must be validated before transform_records"}
    spec = env.pending_mappings[mapping_id]
    rows = env.source.get(source_table, [])
    if filters:
        rows = [r for r in rows if all(_match_filter(r, f) for f in filters)]
    out, rejected = [], 0
    for r in rows:
        try:
            out.append({e["tgt"]: _apply_transform(e, r) for e in spec["mapping"]})
        except Exception:  # transform error -> reject the row
            rejected += 1
    job_id = env.next_id("job")
    env.staging[job_id] = out
    return {"job_id": job_id, "transformed_count": len(out),
            "rejected_count": rejected, "rejected_sample": []}


def dedupe_records(env: MigrationEnv, job_id: str, key_columns: list[str],
                   strategy: str = "keep_first") -> dict:
    if job_id not in env.staging:
        return {"error": f"unknown job_id: {job_id}"}
    rows = env.staging[job_id]
    before = len(rows)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in key_columns), []).append(r)
    deduped = []
    for members in groups.values():
        if strategy == "keep_last":
            deduped.append(members[-1])
        elif strategy == "merge_max":  # keep the record with most non-null fields
            deduped.append(max(members, key=lambda m: sum(v is not None for v in m.values())))
        else:  # keep_first (default)
            deduped.append(members[0])
    env.staging[job_id] = deduped
    dup_groups = sum(1 for m in groups.values() if len(m) > 1)
    return {"job_id": job_id, "before_count": before,
            "after_count": len(deduped), "duplicate_groups": dup_groups}


def load_to_target(env: MigrationEnv, job_id: str, target_table: str,
                   mode: str = "append") -> dict:
    rows = env.staging.get(job_id)
    if not rows:
        return {"error": f"no staged rows for job_id: {job_id}"}
    if mode == "replace":
        env.target[target_table] = []
    dest = env.target.setdefault(target_table, [])
    dest.extend([dict(r) for r in rows])
    return {"loaded_count": len(rows), "skipped_count": 0, "errors": []}


def validate_load(env: MigrationEnv, target_table: str, checks: list[dict]) -> dict:
    rows = env.target.get(target_table, [])
    passed: list[str] = []
    failed: list[dict] = []
    for chk in checks:
        ctype, p = chk.get("type"), chk.get("params", {})
        ok, detail = True, ""
        if ctype == "row_count":
            ok = len(rows) == p.get("expected")
            detail = f"have {len(rows)} want {p.get('expected')}"
        elif ctype == "null_check":
            col = p.get("col")
            rate = sum(1 for r in rows if r.get(col) is None) / (len(rows) or 1)
            ok = rate <= p.get("max_null_rate", 0.0)
            detail = f"null_rate={rate}"
        elif ctype == "unique_check":
            col = p.get("col")
            vals = [r.get(col) for r in rows]
            ok = len(vals) == len(set(vals))
            detail = f"{len(vals)-len(set(vals))} dups"
        elif ctype == "value_range":
            col = p.get("col")
            lo, hi = p.get("min"), p.get("max")
            ok = all((lo is None or r.get(col, 0) >= lo) and (hi is None or r.get(col, 0) <= hi)
                     for r in rows)
        elif ctype == "fk_check":
            ref = {r.get(p.get("ref_col")) for r in env.target.get(p.get("ref_table"), [])}
            ok = all(r.get(p.get("fk_col")) in ref for r in rows)
        else:
            ok, detail = False, f"unknown check: {ctype}"
        (passed if ok else failed).append(ctype if ok else {"check": ctype, "detail": detail})
    return {"passed": passed, "failed": failed}


# --------------------------------------------------------------------------------------
# Registry + JSON-schemas + dispatch
# --------------------------------------------------------------------------------------

_OBJ = "object"


def _spec(name: str, desc: str, props: dict, required: list[str], handler: Callable) -> ToolSpec:
    return ToolSpec(name=name, description=desc, handler=handler,
                    parameters={"type": _OBJ, "properties": props, "required": required})


_STR = {"type": "string"}
_ARR_STR = {"type": "array", "items": {"type": "string"}}
_ARR_OBJ = {"type": "array", "items": {"type": "object"}}

TOOLS: dict[str, ToolSpec] = {t.name: t for t in [
    _spec("list_source_tables", "List all source table names.", {}, [], list_source_tables),
    _spec("get_schema", "Get column metadata for one source table.",
          {"table": _STR}, ["table"], get_schema),
    _spec("get_record_counts", "Count rows for tables in a store (source|target|staging).",
          {"tables": _ARR_STR, "store": _STR}, ["tables"], get_record_counts),
    _spec("profile_data", "Row count, null rates, distinct counts and a sample for a table.",
          {"table": _STR, "columns": _ARR_STR}, ["table"], profile_data),
    _spec("propose_field_mapping", "Propose a source->target column mapping (with transforms).",
          {"source_table": _STR, "target_table": _STR, "mapping": _ARR_OBJ},
          ["source_table", "target_table", "mapping"], propose_field_mapping),
    _spec("validate_mapping", "Validate a proposed mapping; gates transform_records.",
          {"mapping_id": _STR}, ["mapping_id"], validate_mapping),
    _spec("transform_records", "Apply a validated mapping to source rows into a staging batch.",
          {"source_table": _STR, "mapping_id": _STR, "filters": _ARR_OBJ},
          ["source_table", "mapping_id"], transform_records),
    _spec("dedupe_records", "Deduplicate a staging batch by key columns.",
          {"job_id": _STR, "key_columns": _ARR_STR, "strategy": _STR},
          ["job_id", "key_columns"], dedupe_records),
    _spec("load_to_target", "Load a staging batch into a target table.",
          {"job_id": _STR, "target_table": _STR, "mode": _STR},
          ["job_id", "target_table"], load_to_target),
    _spec("validate_load", "Run post-load assertions against a target table.",
          {"target_table": _STR, "checks": _ARR_OBJ}, ["target_table", "checks"], validate_load),
]}


def tool_specs() -> list[ToolSpec]:
    """Return the list of tool specs (name/description/JSON-schema)."""
    return list(TOOLS.values())


def tool_names() -> list[str]:
    return list(TOOLS.keys())


def call_tool(env: MigrationEnv, name: str, arguments: dict | None = None) -> dict:
    """Dispatch a tool call against `env`, logging it. Never raises: unknown tools and
    bad arguments come back as a structured ``{"error": ...}`` result."""
    arguments = arguments or {}
    env.call_log.append({"tool": name, "arguments": arguments})
    spec = TOOLS.get(name)
    if spec is None or spec.handler is None:
        return {"error": f"unknown tool: {name}"}
    try:
        return spec.handler(env, **arguments)
    except TypeError as e:  # wrong/missing arguments
        return {"error": f"bad arguments for {name}: {e}"}
    except Exception as e:  # defensive: tool logic error
        return {"error": f"tool {name} failed: {e}"}

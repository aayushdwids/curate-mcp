"""A runnable FastMCP server exposing the mock migration tools over the real MCP protocol.

This is the "real-or-mock MCP server" the rollout loop talks to in the dry-run. The tool
LOGIC is not reimplemented here — each thin wrapper forwards to the shared
`migration_tools.call_tool`, so the protocol path and the in-process test path can never
diverge. A fresh server process starts with a fresh `MigrationEnv`.

Run it directly over stdio:  python -m curate_mcp.mcp_server
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from curate_mcp.migration_env import make_default_env
from curate_mcp.migration_tools import call_tool

mcp = FastMCP("curate-mcp-migration")
env = make_default_env()


@mcp.tool()
def list_source_tables() -> dict:
    """List all source table names."""
    return call_tool(env, "list_source_tables", {})


@mcp.tool()
def get_schema(table: str) -> dict:
    """Get column metadata for one source table."""
    return call_tool(env, "get_schema", {"table": table})


@mcp.tool()
def get_record_counts(tables: list[str], store: str = "source") -> dict:
    """Count rows for tables in a store (source|target|staging)."""
    return call_tool(env, "get_record_counts", {"tables": tables, "store": store})


@mcp.tool()
def profile_data(table: str, columns: list[str] | None = None) -> dict:
    """Row count, null rates, distinct counts and a sample for a table."""
    return call_tool(env, "profile_data", {"table": table, "columns": columns})


@mcp.tool()
def propose_field_mapping(source_table: str, target_table: str, mapping: list[dict]) -> dict:
    """Propose a source->target column mapping (entries: {src, tgt, transform})."""
    return call_tool(env, "propose_field_mapping", {
        "source_table": source_table, "target_table": target_table, "mapping": mapping})


@mcp.tool()
def validate_mapping(mapping_id: str) -> dict:
    """Validate a proposed mapping; gates transform_records."""
    return call_tool(env, "validate_mapping", {"mapping_id": mapping_id})


@mcp.tool()
def transform_records(source_table: str, mapping_id: str, filters: list[dict] | None = None) -> dict:
    """Apply a validated mapping to source rows into a staging batch."""
    return call_tool(env, "transform_records", {
        "source_table": source_table, "mapping_id": mapping_id, "filters": filters})


@mcp.tool()
def dedupe_records(job_id: str, key_columns: list[str], strategy: str = "keep_first") -> dict:
    """Deduplicate a staging batch by key columns."""
    return call_tool(env, "dedupe_records", {
        "job_id": job_id, "key_columns": key_columns, "strategy": strategy})


@mcp.tool()
def load_to_target(job_id: str, target_table: str, mode: str = "append") -> dict:
    """Load a staging batch into a target table."""
    return call_tool(env, "load_to_target", {
        "job_id": job_id, "target_table": target_table, "mode": mode})


@mcp.tool()
def validate_load(target_table: str, checks: list[dict]) -> dict:
    """Run post-load assertions against a target table."""
    return call_tool(env, "validate_load", {"target_table": target_table, "checks": checks})


def main() -> None:
    mcp.run()  # stdio transport by default


if __name__ == "__main__":
    main()

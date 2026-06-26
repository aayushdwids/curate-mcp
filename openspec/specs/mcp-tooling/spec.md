# mcp-tooling Specification

## Purpose
TBD - created by archiving change scaffold-curate-mcp-harness. Update Purpose after archive.
## Requirements
### Requirement: In-memory migration environment
The system SHALL provide an in-memory `MigrationEnv` holding immutable source tables (with
schemas), declared empty target schemas, and mutable `target`/`staging`/mapping state, plus
a `call_log`. It SHALL support `reset()` that clears all mutable state while preserving the
source fixtures, so each episode starts clean and deterministically.

#### Scenario: Reset restores a clean starting state
- **WHEN** a migration has populated `target`, `staging`, and mappings, and `reset()` is called
- **THEN** `target`, `staging`, mappings, and `call_log` are empty while `source` and schemas
  are unchanged

#### Scenario: Environment is retargetable via fixtures
- **WHEN** the environment is constructed from a different fixture set (different domain)
- **THEN** the same tools operate over the new tables without code changes

### Requirement: Migration tool set
The system SHALL expose a set of data-migration tools over a shared environment, covering
the canonical ETL pipeline: discovery (`list_source_tables`, `get_schema`, `profile_data`,
`get_record_counts`), mapping (`propose_field_mapping`, `validate_mapping`), and movement
(`transform_records`, `dedupe_records`, `load_to_target`, `validate_load`). Each tool SHALL
declare a name, description, and a JSON-schema for its arguments. Ordering preconditions
SHALL be enforced server-side (e.g. `transform_records` requires a validated mapping;
`load_to_target` requires a non-empty staging batch), returning a structured error rather
than mutating state when a precondition is unmet.

#### Scenario: A correct sequence migrates records
- **WHEN** an agent lists tables, proposes and validates an identity mapping, transforms,
  then loads to a target
- **THEN** the target table contains the migrated rows and a record-count check reconciles

#### Scenario: Precondition gate blocks out-of-order calls
- **WHEN** `transform_records` is called before a mapping has been validated
- **THEN** the tool returns a structured error and does not write to staging

### Requirement: Mock MCP server
The system SHALL provide a runnable FastMCP server that registers the migration tool set so
a real MCP client can connect over stdio, discover the tools via `list_tools`, and invoke
them via `call_tool`. Tool logic SHALL be shared with the in-process executor (single source
of truth), not duplicated.

#### Scenario: Client discovers and calls tools over MCP
- **WHEN** an MCP client connects to the mock server and calls `list_tools` then a migration tool
- **THEN** it receives the declared tool schemas and a structured tool result over the protocol

### Requirement: Verifiable task scenarios
The system SHALL define migration task scenarios, each with a natural-language prompt, a gold
tool sequence, and a programmatic `check(env) -> bool` success function that requires no LLM
judge. Scenarios SHALL cover at least a straight copy, a transform/cast, and a deduplication.

#### Scenario: Scenario success is decided programmatically
- **WHEN** an episode for a scenario finishes and its `check(env)` is evaluated
- **THEN** it returns `True` only if the final environment state matches the scenario's gold
  outcome (e.g. target counts/uniqueness/values), with no model or human in the loop


# D365 Data Migration Domain: How It Actually Works

**Question:** Explain, for a newcomer, how data migration into Dynamics 365 actually works — focusing on Dynamics 365 Finance & Operations (and noting Customer Engagement/Dataverse differences). Cover the Data Management Framework (DMF), data entities, data projects (import/export), staging vs target tables, field/column mapping, data transformation, deduplication, and validation/error handling. Crucially, identify which migration OUTCOMES are programmatically VERIFIABLE — because our RL rewards must be auto-checkable.

**TL;DR:**
- D365 F&O uses the **Data Management Framework (DMF / DIXF)** for all bulk data migration. Every import passes through a *staging table* before writing to live ("target") tables — giving you a two-phase pipeline where errors can be inspected and fixed before committing.
- The unit of data transport is the **data entity** — a logical abstraction over one or more physical DB tables, named in business terms (e.g., `CustomersV3`, `VendorGroupEntity`). Importers never touch raw tables directly.
- A **data project** groups entities with sequencing, field mappings, and format settings; a **data job** is a single execution run of a project. The REST Package API lets you drive the whole lifecycle programmatically.
- Validation is layered: field-level (`validateField`), record-level (`validateWrite`), and entity-level checks all run automatically; errors surface in the staging log with field names and descriptions.
- **Many migration outcomes are directly API-checkable**: execution status (Succeeded/PartiallySucceeded/Failed), per-entity record counts (staged vs. succeeded vs. errored), error file download, and field-mapping inspection.
- D365 Customer Engagement (CE/Dataverse) uses a completely different mechanism — the Dataverse API / Power Platform Dataflows — not DMF. **Dual-write** is a *live sync* layer between F&O and Dataverse, not a migration tool; avoid using it for bulk initial load.
- Everything here maps cleanly to tool-use tasks: a mock MCP server can expose DMF-shaped APIs and the reward function can check counts, status codes, and error lists without a real D365 instance.

---

## How a D365 data migration actually works (step by step)

> Context: "Finance & Operations" (F&O) covers Dynamics 365 Finance, Supply Chain Management, Commerce, and HR. They share the same underlying platform and the same DMF.

### 1. Choose what to migrate
A migration is organized into **data packages** — zip files each containing one or more entity CSV/XML files plus a manifest. Microsoft ships reference packages on Lifecycle Services (LCS) grouped by module (e.g., `1010 - GL Setup`, `2010 - AR Master`). The manifest encodes entity names, sequence order, and field mappings.

### 2. Create a data project
In the **Data Management** workspace (`System Administration > Data Management`), you create either an *Import* or *Export* project. You:
- Give it a name (this becomes the `definitionGroupId` in the API).
- Add data entities (select from ~1,500+ built-in entities, or custom ones).
- Set the **execution unit / level / sequence** for each entity to declare dependencies (e.g., Tax Codes must load before Tax Groups).
- Choose a source data format: Excel, CSV (delimited), XML-Element, or XML-Attribute.

### 3. Configure field mapping
Each entity has a **mapping** from source file columns → staging table columns. If column names match the entity field names exactly, mapping is automatic. Otherwise you open **View Map** and drag-and-drop or manually set each source→target column pair. Required fields are flagged with a red asterisk (*) and *must* be mapped before import can run. You can also set **auto-generated** fields (e.g., party number) and disable automatic number sequences to import legacy IDs.

### 4. Upload and trigger import
Via UI: upload the package file, click **Import**.
Via REST API (the programmatic path):
1. `POST GetAzureWriteUrl` → get a blob SAS URL.
2. Upload the zip package to that blob URL.
3. `POST ImportFromPackage` with `{packageUrl, definitionGroupId, executionId, legalEntityId}` → returns `executionId`.
4. Poll `POST GetExecutionSummaryStatus` with `{executionId}` until status is not `Executing`.

### 5. Source → Staging (Phase 1)
DMF reads the source file and copies each row into a **staging table** (e.g., `CUSTCUSTOMERV3STAGINGENTITY`). This is a temporary, inspectable buffer. At this phase:
- Data type parsing errors are caught.
- File format errors are caught.
- No business logic runs yet.

If rows fail here, `GetImportStagingErrorFileUrl` returns the error file URL with the failing rows.

### 6. Staging → Target (Phase 2)
After successful staging, DMF maps staging fields to physical database tables and triggers business logic:
- **`Table.initValue`** — field default initialization.
- **`Table.validateField`** — field-level validation (data type, AllowEdit, AllowEditOnCreate, foreign-key lookups, domain checks).
- **`Table.validateWrite`** — record-level validation (cross-field rules, referential integrity, mandatory relationships).
- **Entity-level `validateField` / `validateWrite`** — additional checks defined on the entity itself (mandatory columns, EDT/table relationships).

If a row fails staging→target, it gets `TransferStatus = Error` in the staging table with an error message in `DMFSTAGINGVALIDATIONLOG`. The row is skipped (other rows can continue). You can fix rows directly in the staging table and re-run **Copy data to target** without re-uploading the file.

If staging→target errors exist, `GenerateImportTargetErrorKeysFile` + `GetImportTargetErrorKeysFileUrl` return a file of the failing record keys.

### 7. Verify and clean up
Check execution results via UI (Execution Summary → per-entity tile shows counts) or via `GetExecutionErrors`. After verifying, run **Job History Cleanup** to purge staging data (default retention: 90 days auto-purge; configurable to 7 days).

---

## Key concepts (DMF, data entities, data projects, staging, field mapping, dedupe, validation)

| Concept | What it means for a newcomer |
|---|---|
| **DMF / DIXF** | Data Management Framework (also called Data Import Export Framework). The built-in D365 F&O module that handles all bulk data movement. You access it at `System Administration > Data Management`. |
| **Data entity** | A named, versioned business object (e.g., `CustomersV3`) that wraps one or many physical DB tables. It defines what fields are importable, which are required, and what validations apply. Think of it like a typed API endpoint for a business concept. |
| **Data project** | A saved configuration: which entities, in what order, with what field mappings and file format. Reusable across runs. Identified by `definitionGroupId` in the API. |
| **Data job / execution** | One run of a data project. Identified by `executionId`. Has a status lifecycle: `NotRun → Executing → Succeeded / PartiallySucceeded / Failed`. |
| **Data package** | A `.zip` file containing one CSV/XML per entity + a manifest XML. The portable unit exchanged between environments. |
| **Staging table** | A per-entity temporary table in D365's DB that buffers imported rows before they go to live tables. Named `<EntityName>STAGINGENTITY`. Lets you inspect, edit, and reprocess bad rows. |
| **Target tables** | The actual business tables (e.g., `CUSTTABLE`, `DIRPARTYTABLE`). Data only lands here after passing all validations. |
| **Field mapping** | The column→column correspondence between your source file and the staging table. Auto-detected by name; overridable. Required fields must be mapped. |
| **Transformation** | XSLT (for XML sources) or auto-generated field logic (virtual/computed fields on the entity). Can reshape or derive values during staging. |
| **Deduplication** | DMF itself does **not** deduplicate — that is the caller's responsibility. However, entities may enforce unique keys (e.g., Customer Account number uniqueness), causing duplicate rows to fail validation at staging→target with a unique-constraint error. Callers should deduplicate source data before import or handle `validateWrite` errors. |
| **Sequencing** | Within a data project, entities are assigned Execution Unit / Level / Sequence numbers. Entities at the same level run in parallel; different levels run sequentially. This enforces referential integrity order (e.g., Vendor Groups before Vendors). |
| **Legal entity (Company)** | D365 F&O is multi-company. Every import is scoped to one `legalEntityId` (e.g., `USMF`). |

---

## What's programmatically VERIFIABLE (counts, mappings, validation pass/fail)

This section is the most important for `curate-mcp` — these are the outcomes that can be checked without human review.

### Via the DMF Package REST API

All endpoints are under: `POST https://<d365-base-url>/data/DataManagementDefinitionGroups/Microsoft.Dynamics.DataEntities.<MethodName>`

| Verifiable outcome | API / method | What it returns |
|---|---|---|
| **Job execution status** | `GetExecutionSummaryStatus({executionId})` | Enum: `Unknown`, `NotRun`, `Executing`, `Succeeded`, `PartiallySucceeded`, `Failed`, `Canceled` |
| **Error existence (staging→target)** | `GenerateImportTargetErrorKeysFile({executionId, entityName})` | Boolean: `true` if any rows failed staging→target |
| **Error keys file** | `GetImportTargetErrorKeysFileUrl({executionId, entityName})` | URL to CSV of failing record keys (empty if no errors) |
| **Staging error file** | `GetImportStagingErrorFileUrl({executionId, entityName})` | URL to file of rows that failed source→staging step |
| **Full error messages** | `GetExecutionErrors({executionId})` | JSON list of error messages for the job |
| **Export record count** | Run export job, check Execution Summary | Per-entity record count visible in UI and via OData queries on staging tables |

### Via OData / direct entity query (after import)

D365 F&O exposes all data entities as OData endpoints. Post-import verification can query:

| Verifiable outcome | Method |
|---|---|
| **Target record count matches source** | `GET /data/<EntityName>?$count=true` (e.g., `/data/CustomersV3?$count=true`) |
| **Required fields populated** | Query with `$filter=FieldName eq null` to find nulls in mandatory fields |
| **Referential integrity** | Query child entity, `$expand` or `$filter` against parent FK — missing FK returns 0 results |
| **Field value correctness** | Query specific records by natural key, compare field values to source |
| **Duplicate detection** | Query `$count` with `$filter` on the natural key |
| **Field mapping correctness** | Export the same entity after import and compare column-by-column to source |

### Via staging table inspection

The staging tables themselves are queryable. During or after a job:
- `TransferStatus` column: `NotStarted`, `Completed`, `Error` — per-row outcome.
- `DMFSTAGINGVALIDATIONLOG` table: per-row, per-field error descriptions.
- Row counts in staging vs. row counts in target = a direct source/target reconciliation signal.

### Summary of auto-checkable RL reward signals

1. **Status = "Succeeded"** (not PartiallySucceeded or Failed) — binary pass/fail.
2. **Error count = 0** from `GetExecutionErrors` — binary, or graded by count.
3. **Source row count = target OData count** — numeric reconciliation.
4. **No null required fields** — OData filter check, binary or per-field.
5. **All FK lookups resolve** — OData expand, binary or count of dangling FKs.
6. **Correct sequencing respected** — parent entity job completed before child (checkable via job timestamps).
7. **Field mapping covers all required fields** — inspect mapping config (UI or via metadata API).

---

## Recommendations for curate-mcp (how this maps to tool-use tasks)

The DMF lifecycle maps naturally to a sequence of MCP tool calls with verifiable intermediate states:

| Migration step | MCP tool (mock or real) | Verifiable reward signal |
|---|---|---|
| Choose entities to migrate | `list_entities(module)` → returns entity names + descriptions | Entity chosen is appropriate for the data type (classifiable) |
| Create/configure data project | `create_data_project(name, entities, sequence)` | Project created with correct entity order |
| Configure field mapping | `get_entity_schema(entity_name)`, `set_field_mapping(project, src_col, tgt_field)` | All required fields mapped; no unmapped required fields |
| Upload source data | `upload_package(project_name, file_url)` | Returns blob URL (or mock equivalent) |
| Trigger import | `import_from_package(definition_group_id, package_url, legal_entity)` | Returns execution ID |
| Poll job status | `get_execution_status(execution_id)` | Status reaches terminal state (Succeeded / Failed) |
| Check error count | `get_execution_errors(execution_id)` | Error count = 0 |
| Verify record counts | `query_entity_count(entity_name, legal_entity)` | Count matches source row count |
| Verify required fields | `query_entity_nulls(entity_name, field_name)` | Returns 0 null rows |
| Verify referential integrity | `query_entity_fk(entity_name, fk_field)` | Returns 0 dangling FK records |

**Design principles for retargetability:**
- Keep entity names, field names, and sequence as parameters — swap D365 entity names for SAP BAPI names, Salesforce object names, or NetSuite record types without changing the tool interface.
- The staging/target two-phase pattern is common across ERP systems; reward functions that check staging errors separately from target errors generalize well.
- Count reconciliation (source rows = target records) is universal — implement it as a generic reward component.
- The `TransferStatus` pattern (per-row state machine) appears in many ETL systems; model it as a standardized enum.

---

## Open questions / risks

1. **No built-in dedup tool in DMF.** Duplicate source rows either create duplicates in target (if the entity allows it) or fail with a unique-constraint error. A real migration needs a pre-processing step. Our mock environment should simulate this as a realistic failure mode.

2. **Entity version drift.** D365 entities are versioned (e.g., `CustomersV3` vs. older `Customers`). Older versions may lack fields. This is a source of subtle errors. Flag uncertainty: it's unclear which version is current across all modules as of June 2026 without live access.

3. **Composite entities.** Some entities bundle a header + lines (e.g., `PurchPurchaseOrderHeaderV2Entity`). The package API has restrictions: a package with a composite entity may contain *only* that entity. This complicates multi-entity packages.

4. **Legal entity scoping.** Every import is per-company. Cross-company migrations (moving data between D365 legal entities) require separate jobs. Our mock should expose `legal_entity` as a required parameter.

5. **Number sequence conflicts.** D365 auto-generates IDs (customer account numbers, etc.) via number sequences. During migration, you typically need to disable auto-generation and import legacy IDs. This is a common failure mode worth simulating.

6. **Batch throttling.** The DMF API uses batch jobs, which may queue. `GetExecutionSummaryStatus` will return `Executing` for an indeterminate time. The agent must poll and handle timeouts gracefully.

7. **Dataverse (CE) migration is entirely different.** D365 CE (Sales, Customer Service, Field Service) uses the Dataverse Web API or Power Platform Dataflows — not DMF. Dual-write is a live sync, not an initial-load mechanism. Our framework should clearly separate F&O (DMF-based) from CE (API/Dataflow-based) scenarios.

8. **OData count limits.** The OData `$count` endpoint may be subject to row-count limits or throttling on large datasets. For RL environments, keep entity sizes small (hundreds of rows) to keep verification fast.

---

## Sources

- [Data management overview — Finance & Operations (Microsoft Learn, updated 2026-04-03)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/data-entities-data-packages)
- [Data import and export jobs overview — Finance & Operations (Microsoft Learn, updated 2026-01-22)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/fin-ops/data-entities/data-import-export-job)
- [Validations, default values, and unmapped fields — Finance & Operations (Microsoft Learn, updated 2026-04-03)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/validations-defaults-unmapped-fields)
- [Data management package REST API — Finance & Operations (Microsoft Learn, updated 2026-04-03)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/data-management-api)
- [Dual-write overview — Finance & Operations (Microsoft Learn, updated 2026-04-03)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/dual-write/dual-write-overview)
- [Data management error descriptions and known limitations (Microsoft Learn)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/dm-error-descriptions)
- [Dual-write FAQ (Microsoft Learn)](https://learn.microsoft.com/en-us/dynamics365/fin-ops-core/dev-itpro/data-entities/dual-write/dual-write-faq)
- [D365 Dual-Write Between F&O and Dataverse: Pitfalls and Patterns (The Augmented Dev, 2025)](https://theaugmenteddev.com/blog/dual-write-d365-fo-dataverse-pitfalls-patterns)
- [Streamline D365 F&O Data Migration with DMF: Complete Guide (TheDataGuy, Oct 2025)](https://thedataguy.pro/writing/2025/10/d365fo-data-package-migration/)
- [DMF Integration Scenario 05 — Microsoft Partner Resources (GitHub)](https://microsoft.github.io/PartnerResources/skilling/d365-academy/business-applications/finops-implementation-bestpractices-and-patterns/dmscenario-05)

"""In-memory mock data-migration environment.

A deterministic stand-in for a real system (e.g. D365's Data Management Framework):
immutable `source` tables flow through `staging` into `target` tables. Outcomes are
fully programmatically checkable, which is exactly what RLVR needs. Swap the fixtures
to retarget to another domain — the tools and rewards are unchanged.

See docs/research/13-d365-migration-domain.md and 14-migration-task-design.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MigrationEnv:
    # Immutable fixture data (never mutated by tools):
    source: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    source_schema: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    target_schema: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    # Mutable per-episode state:
    target: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    staging: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    pending_mappings: dict[str, dict[str, Any]] = field(default_factory=dict)
    validated_mappings: set[str] = field(default_factory=set)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    _counter: int = 0

    def reset(self) -> None:
        """Clear all per-episode state; preserve the immutable source fixtures."""
        self.target.clear()
        self.staging.clear()
        self.pending_mappings.clear()
        self.validated_mappings.clear()
        self.call_log.clear()
        self._counter = 0

    def next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter}"


def _col(name: str, type_: str, nullable: bool = True) -> dict[str, Any]:
    return {"name": name, "type": type_, "nullable": nullable}


def make_default_env() -> MigrationEnv:
    """Build the default CRM-migration fixture set (small + deterministic).

    Properties relied on by tests/scenarios:
    - `accounts` contains duplicate `account_id` values (dedupe scenario).
    - `leads` contains some null `fname` values (filter/transform scenario).
    - `products` has mixed `status` (selective-migration scenario).
    """
    source: dict[str, list[dict[str, Any]]] = {
        "contacts": [
            {"id": f"C{i:03d}", "first_name": fn, "last_name": ln,
             "email": f"{fn.lower()}@example.com", "phone_raw": f"415555{i:04d}",
             "created_ts": "2024-01-15T08:30:00Z", "status": "active"}
            for i, (fn, ln) in enumerate(
                [("Jane", "Doe"), ("John", "Roe"), ("Amy", "Poe"), ("Ben", "Lee"),
                 ("Cara", "Fox"), ("Dan", "Ray"), ("Eve", "Sun"), ("Finn", "Oak")], start=1)
        ],
        "accounts": [
            {"account_id": aid, "name": name, "industry": ind,
             "annual_revenue": rev, "owner_email": "owner@acme.com"}
            for aid, name, ind, rev in [
                ("A001", "Acme Corp", "Tech", 1_200_000),
                ("A001", "Acme Corporation", "Tech", 1_250_000),  # dup id (more fields filled)
                ("A002", "Globex", "Finance", 800_000),
                ("A003", "Initech", "Tech", 500_000),
                ("A003", "Initech LLC", "Tech", 0),               # dup id
                ("A004", "Umbrella", "Pharma", 3_000_000),
                ("A005", "Soylent", "Food", 250_000),
                ("A005", "Soylent Co", "Food", 260_000),          # dup id
            ]
        ],
        "leads": [
            {"id": f"L{i:03d}", "fname": fn, "lname": "Smith",
             "phone_raw": f"650555{i:04d}", "created_ts": "2024-03-01T12:00:00Z"}
            for i, fn in enumerate(
                ["Bob", None, "Cy", "Di", None, "Ed"], start=1)  # 2 null fname
        ],
        "products": [
            {"product_id": f"P{i:03d}", "name": nm, "status": st,
             "unit_price": price, "currency": "USD", "sku": f"SKU-{i:03d}"}
            for i, (nm, st, price) in enumerate(
                [("Widget A", "active", 29.99), ("Widget B", "draft", 9.99),
                 ("Widget C", "active", 49.50), ("Widget D", "archived", 0.0),
                 ("Widget E", "active", 15.00)], start=1)
        ],
    }

    source_schema = {
        "contacts": [_col("id", "str", False), _col("first_name", "str"),
                     _col("last_name", "str"), _col("email", "str"),
                     _col("phone_raw", "str"), _col("created_ts", "str"),
                     _col("status", "str")],
        "accounts": [_col("account_id", "str", False), _col("name", "str"),
                     _col("industry", "str"), _col("annual_revenue", "int"),
                     _col("owner_email", "str")],
        "leads": [_col("id", "str", False), _col("fname", "str"),
                  _col("lname", "str"), _col("phone_raw", "str"),
                  _col("created_ts", "str")],
        "products": [_col("product_id", "str", False), _col("name", "str"),
                     _col("status", "str"), _col("unit_price", "float"),
                     _col("currency", "str"), _col("sku", "str")],
    }

    target_schema = {
        "crm_contacts": [_col("id", "str", False), _col("full_name", "str"),
                         _col("email", "str"), _col("phone", "str"),
                         _col("created_at", "str")],
        "crm_accounts": [_col("account_id", "str", False), _col("name", "str"),
                         _col("industry", "str"), _col("annual_revenue", "int"),
                         _col("owner_email", "str")],
        "crm_leads": [_col("id", "str", False), _col("full_name", "str"),
                      _col("phone", "str"), _col("created_at", "str")],
        "crm_products": [_col("product_id", "str", False), _col("name", "str"),
                         _col("unit_price", "float"), _col("currency", "str"),
                         _col("sku", "str")],
    }

    return MigrationEnv(source=source, source_schema=source_schema,
                        target_schema=target_schema)

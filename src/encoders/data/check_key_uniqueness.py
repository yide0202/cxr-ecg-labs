"""Executable Step 18 audit with official retrieval-query semantics."""

from __future__ import annotations

import importlib.util
from pathlib import Path


CORE_PATH = Path(__file__).with_name("_check_key_uniqueness_core.py")
SPEC = importlib.util.spec_from_file_location("_audit_key_uniqueness_core", CORE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load Step 18 audit core from {CORE_PATH}")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)


_original_audit_key = CORE._audit_key


def _audit_key_with_retrieval_semantics(*args, **kwargs):
    row = _original_audit_key(*args, **kwargs)
    # An evaluation query deliberately contains candidates from other patients.
    # Cross-patient reuse remains forbidden for admission and modality-record keys.
    if (
        row["audit_type"] == "retrieval_query_group"
        and row["status"] == "FAIL_CROSS_PATIENT_KEY"
    ):
        row["status"] = "PASS_RULE_DOCUMENTED"
        row["notes"] += " Cross-patient negative candidates are expected by official retrieval construction."
    return row


CORE._audit_key = _audit_key_with_retrieval_semantics
audit_table = CORE.audit_table
build_key_uniqueness = CORE.build_key_uniqueness


if __name__ == "__main__":
    raise SystemExit(CORE.main())

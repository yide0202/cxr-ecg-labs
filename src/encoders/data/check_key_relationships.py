"""Executable Step 17 audit with the validated relationship counter."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


CORE_PATH = Path(__file__).with_name("_check_key_relationships_core.py")
SPEC = importlib.util.spec_from_file_location("_audit_key_relationships_core", CORE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load Step 17 audit core from {CORE_PATH}")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)


def _relationship_counts(
    frame: pd.DataFrame, record_columns: list[str]
) -> dict[str, int]:
    present = frame[record_columns].notna().all(axis=1)
    selected_columns = list(dict.fromkeys(record_columns + ["hadm_id", "subject_id"]))
    keyed = frame.loc[present, selected_columns].copy()
    group_key: str | list[str] = (
        record_columns[0] if len(record_columns) == 1 else record_columns
    )
    grouped = keyed.groupby(group_key, dropna=False, sort=False)
    hadm_counts = grouped["hadm_id"].nunique(dropna=True)
    subject_counts = grouped["subject_id"].nunique(dropna=True)
    return {
        "rows_with_record_key": int(present.sum()),
        "distinct_record_keys": int(keyed[record_columns].drop_duplicates().shape[0]),
        "rows_linked_to_hadm_id": int((present & frame["hadm_id"].notna()).sum()),
        "rows_linked_to_subject_id": int(
            (present & frame["subject_id"].notna()).sum()
        ),
        "record_keys_with_multiple_hadm": int((hadm_counts > 1).sum()),
        "max_hadm_per_record_key": int(hadm_counts.max()) if len(hadm_counts) else 0,
        "record_keys_with_multiple_subject": int((subject_counts > 1).sum()),
        "max_subject_per_record_key": (
            int(subject_counts.max()) if len(subject_counts) else 0
        ),
    }


# The core's row builder resolves this name dynamically, so the correction is
# applied before exposing the public function or invoking its CLI.
CORE._relationship_counts = _relationship_counts
build_key_dictionary = CORE.build_key_dictionary


if __name__ == "__main__":
    raise SystemExit(CORE.main())

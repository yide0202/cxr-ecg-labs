"""Build the Step 17 key relationship dictionary for Symile-MIMIC.

The released ``symile_mimic_data.csv`` is constructed by the bundled official
``process_mimic_data.py``.  That code joins the CXR, ECG, and aggregated labs
tables to admissions on ``subject_id`` and ``hadm_id``.  This audit verifies
that the released identifiers and encoded paths preserve those relationships.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "relationship_id",
    "modality",
    "record_key",
    "parent_keys",
    "source_table",
    "rows_evaluated",
    "rows_with_record_key",
    "distinct_record_keys",
    "rows_linked_to_hadm_id",
    "rows_linked_to_subject_id",
    "hadm_trace_rate",
    "subject_trace_rate",
    "record_keys_with_multiple_hadm",
    "max_hadm_per_record_key",
    "record_keys_with_multiple_subject",
    "max_subject_per_record_key",
    "consistency_failure_rows",
    "expected_relationship",
    "status",
    "notes",
]


def _normalized_integer_text(series: pd.Series) -> pd.Series:
    """Return numeric IDs as nullable strings without a trailing ``.0``."""
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype("string")


def _relationship_counts(
    frame: pd.DataFrame, record_columns: list[str]
) -> dict[str, int]:
    present = frame[record_columns].notna().all(axis=1)
    keyed = frame.loc[present, record_columns + ["hadm_id", "subject_id"]].copy()

    if len(record_columns) == 1:
        group_key: str | list[str] = record_columns[0]
    else:
        group_key = record_columns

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


def _make_row(
    frame: pd.DataFrame,
    *,
    relationship_id: str,
    modality: str,
    record_columns: list[str],
    parent_keys: str,
    source_table: str,
    expected_relationship: str,
    consistency_failures: pd.Series | None = None,
    notes: str = "",
) -> dict[str, object]:
    counts = _relationship_counts(frame, record_columns)
    present_rows = counts["rows_with_record_key"]
    consistency_failure_rows = (
        int(consistency_failures.fillna(True).sum())
        if consistency_failures is not None
        else 0
    )
    traceable = (
        present_rows == len(frame)
        and counts["rows_linked_to_hadm_id"] == len(frame)
        and counts["rows_linked_to_subject_id"] == len(frame)
        and counts["record_keys_with_multiple_subject"] == 0
        and consistency_failure_rows == 0
    )
    reused_across_admissions = counts["record_keys_with_multiple_hadm"] > 0
    if not traceable:
        status = "FAIL"
    elif reused_across_admissions:
        status = "PASS_TRACEABLE_REUSE_REVIEW"
    else:
        status = "PASS"

    return {
        "relationship_id": relationship_id,
        "modality": modality,
        "record_key": "+".join(record_columns),
        "parent_keys": parent_keys,
        "source_table": source_table,
        "rows_evaluated": len(frame),
        **counts,
        "hadm_trace_rate": (
            counts["rows_linked_to_hadm_id"] / len(frame) if len(frame) else 0.0
        ),
        "subject_trace_rate": (
            counts["rows_linked_to_subject_id"] / len(frame) if len(frame) else 0.0
        ),
        "consistency_failure_rows": consistency_failure_rows,
        "expected_relationship": expected_relationship,
        "status": status,
        "notes": notes,
    }


def _cxr_path_failures(frame: pd.DataFrame) -> pd.Series:
    parts = frame["cxr_path"].astype("string").str.extract(
        r"^files/p(?P<prefix>\d{2})/p(?P<subject>\d+)/"
        r"s(?P<study>\d+)/(?P<record>[^/]+)\.jpg$"
    )
    subject = _normalized_integer_text(frame["subject_id"])
    study = _normalized_integer_text(frame["cxr_study_id"])
    record = frame["cxr_dicom_id"].astype("string")
    return (
        parts.isna().any(axis=1)
        | parts["prefix"].ne(subject.str[:2])
        | parts["subject"].ne(subject)
        | parts["study"].ne(study)
        | parts["record"].ne(record)
    )


def _ecg_path_failures(frame: pd.DataFrame) -> pd.Series:
    parts = frame["ecg_path"].astype("string").str.extract(
        r"^files/p(?P<prefix>\d{4})/p(?P<subject>\d+)/"
        r"s(?P<study>\d+)/(?P<record>\d+)$"
    )
    subject = _normalized_integer_text(frame["subject_id"])
    study = _normalized_integer_text(frame["ecg_study_id"])
    record = _normalized_integer_text(frame["ecg_file_name"])
    return (
        parts.isna().any(axis=1)
        | parts["prefix"].ne(subject.str[:4])
        | parts["subject"].ne(subject)
        | parts["study"].ne(study)
        | parts["record"].ne(record)
    )


def build_key_dictionary(frame: pd.DataFrame, source_table: str) -> pd.DataFrame:
    required = {
        "subject_id",
        "hadm_id",
        "cxr_24_72_hr",
        "cxr_dicom_id",
        "cxr_study_id",
        "cxr_path",
        "ecg_adm",
        "ecg_study_id",
        "ecg_file_name",
        "ecg_path",
        "labs_all_nan",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    admission_failure = (
        frame["hadm_id"].isna()
        | frame["subject_id"].isna()
        | frame.groupby("hadm_id", dropna=False)["subject_id"]
        .transform("nunique")
        .gt(1)
    )
    cxr_alias_failure = frame["cxr_24_72_hr"].astype("string").ne(
        frame["cxr_dicom_id"].astype("string")
    )
    ecg_alias_failure = (
        _normalized_integer_text(frame["ecg_adm"]).ne(
            _normalized_integer_text(frame["ecg_study_id"])
        )
        | _normalized_integer_text(frame["ecg_file_name"]).ne(
            _normalized_integer_text(frame["ecg_study_id"])
        )
    )
    lab_columns = [column for column in frame.columns if re.fullmatch(r"\d+", column)]
    labs_failure = frame["labs_all_nan"].ne(0) | frame[lab_columns].notna().sum(axis=1).eq(0)

    rows = [
        _make_row(
            frame,
            relationship_id="admission_to_patient",
            modality="cohort",
            record_columns=["hadm_id"],
            parent_keys="subject_id",
            source_table=source_table,
            expected_relationship="one hadm_id belongs to exactly one subject_id",
            consistency_failures=admission_failure,
            notes="Official admissions and patients tables are joined on subject_id.",
        ),
        _make_row(
            frame,
            relationship_id="cxr_record_to_admission_patient",
            modality="CXR",
            record_columns=["cxr_dicom_id"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="each selected CXR row traces to hadm_id and subject_id",
            consistency_failures=cxr_alias_failure,
            notes=(
                "cxr_24_72_hr equals cxr_dicom_id; repeated record IDs across "
                "admissions are carried to Steps 18-19 for explicit review."
            ),
        ),
        _make_row(
            frame,
            relationship_id="cxr_study_to_admission_patient",
            modality="CXR",
            record_columns=["cxr_study_id"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="each selected CXR study row traces to hadm_id and subject_id",
            notes="Study identifier retained from official MIMIC-CXR metadata.",
        ),
        _make_row(
            frame,
            relationship_id="cxr_path_to_admission_patient",
            modality="CXR",
            record_columns=["cxr_path"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="path encodes matching subject, study, and DICOM record IDs",
            consistency_failures=_cxr_path_failures(frame),
            notes="Logical official JPG path is audited; raw JPG presence is outside Step 17.",
        ),
        _make_row(
            frame,
            relationship_id="ecg_record_to_admission_patient",
            modality="ECG",
            record_columns=["ecg_study_id"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="each selected ECG row traces to hadm_id and subject_id",
            consistency_failures=ecg_alias_failure,
            notes=(
                "ecg_adm and ecg_file_name equal ecg_study_id; repeated record IDs "
                "across admissions are carried to Steps 18-19 for explicit review."
            ),
        ),
        _make_row(
            frame,
            relationship_id="ecg_path_to_admission_patient",
            modality="ECG",
            record_columns=["ecg_path"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="path encodes matching subject, study, and ECG record IDs",
            consistency_failures=_ecg_path_failures(frame),
            notes="Path points to the WFDB record base (.hea plus .dat).",
        ),
        _make_row(
            frame,
            relationship_id="labs_vector_to_admission_patient",
            modality="Labs",
            record_columns=["subject_id", "hadm_id"],
            parent_keys="hadm_id+subject_id",
            source_table=source_table,
            expected_relationship="one aggregated lab vector is keyed by subject_id and hadm_id",
            consistency_failures=labs_failure,
            notes=(
                f"{len(lab_columns)} official itemid columns detected; raw labevent_id "
                "is not retained after official admission-window aggregation."
            ),
        ),
    ]
    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frame = pd.read_csv(args.metadata, low_memory=False)
    result = build_key_dictionary(frame, source_table=args.metadata.name)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, encoding="utf-8", lineterminator="\n")

    failed = result.loc[result["status"].eq("FAIL"), "relationship_id"].tolist()
    print(f"rows={len(frame)} relationships={len(result)} output={args.output}")
    print(result[["relationship_id", "status", "consistency_failure_rows"]].to_string(index=False))
    if failed:
        print(f"STEP17_FAIL relationships={','.join(failed)}")
        return 1
    print("STEP17_PASS all modality rows trace to hadm_id and subject_id")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Executable Steps 20-24 audit with mortality labels joined by hadm_id."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd


CORE_PATH = Path(__file__).with_name("_build_split_checks_core.py")
SPEC = importlib.util.spec_from_file_location("_build_split_audits_core", CORE_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load split audit core from {CORE_PATH}")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)


def _attach_mortality(frame: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    labels = metadata[["hadm_id", "hospital_expire_flag"]]
    if labels["hadm_id"].duplicated().any():
        raise AssertionError("Cannot attach mortality labels from non-unique hadm_id")
    return frame.drop(columns=["hospital_expire_flag"], errors="ignore").merge(
        labels, on="hadm_id", how="left", validate="many_to_one"
    )


def build_official_split_summary(
    release_dir: Path, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    splits = {
        name: _attach_mortality(frame, metadata)
        for name, frame in CORE._canonical_splits(release_dir).items()
    }
    val_retrieval = _attach_mortality(
        pd.read_csv(release_dir / "val_retrieval.csv", low_memory=False), metadata
    )
    test_candidates = _attach_mortality(
        pd.read_csv(release_dir / "test.csv", low_memory=False), metadata
    )
    expected_source_rows = {
        "train": int(np.load(release_dir / "data_npy/train/hadm_id_train.npy", mmap_mode="r").shape[0]),
        "validation": int(np.load(release_dir / "data_npy/val/hadm_id_val.npy", mmap_mode="r").shape[0]),
        "validation_retrieval": int(
            np.load(release_dir / "data_npy/val_retrieval/hadm_id_val_retrieval.npy", mmap_mode="r").shape[0]
        ),
        "test_retrieval": int(np.load(release_dir / "data_npy/test/hadm_id_test.npy", mmap_mode="r").shape[0]),
    }
    rows: list[dict[str, object]] = []
    for split, frame in splits.items():
        expected = (
            expected_source_rows["test_retrieval"] // 10
            if split == "test"
            else expected_source_rows[split]
        )
        deaths = int(frame["hospital_expire_flag"].sum())
        rows.append(
            {
                "split": split,
                "source_file": {
                    "train": "train.csv",
                    "validation": "val.csv",
                    "test": "test.csv positive rows",
                }[split],
                "source_rows": len(frame),
                "admission_count": int(frame["hadm_id"].nunique()),
                "patient_count": int(frame["subject_id"].nunique()),
                "death_count": deaths,
                "mortality_rate": deaths / len(frame),
                "expected_rows": expected,
                "row_difference": len(frame) - expected,
                "status": "PASS" if len(frame) == expected else "FAIL",
                "explanation": "Canonical one-row-per-admission split; mortality joined from official master by hadm_id.",
            }
        )
    for split, source_name, frame in (
        ("validation_retrieval", "val_retrieval.csv", val_retrieval),
        ("test_retrieval", "test.csv", test_candidates),
    ):
        deaths = int(frame["hospital_expire_flag"].sum())
        rows.append(
            {
                "split": split,
                "source_file": source_name,
                "source_rows": len(frame),
                "admission_count": int(frame["hadm_id"].nunique()),
                "patient_count": int(frame["subject_id"].nunique()),
                "death_count": deaths,
                "mortality_rate": deaths / len(frame),
                "expected_rows": expected_source_rows[split],
                "row_difference": len(frame) - expected_source_rows[split],
                "status": "PASS" if len(frame) == expected_source_rows[split] else "FAIL",
                "explanation": (
                    "Official retrieval expansion: 10 candidates per query; row-level mortality is joined by candidate hadm_id."
                ),
            }
        )
    assigned_hadm = set().union(*(set(frame["hadm_id"]) for frame in splits.values()))
    unassigned = metadata[~metadata["hadm_id"].isin(assigned_hadm)]
    rows.append(
        {
            "split": "unassigned_from_official_split",
            "source_file": "symile_mimic_data.csv minus canonical splits",
            "source_rows": len(unassigned),
            "admission_count": int(unassigned["hadm_id"].nunique()),
            "patient_count": int(unassigned["subject_id"].nunique()),
            "death_count": int(unassigned["hospital_expire_flag"].sum()),
            "mortality_rate": float(unassigned["hospital_expire_flag"].mean()) if len(unassigned) else 0.0,
            "expected_rows": len(metadata) - sum(len(frame) for frame in splits.values()),
            "row_difference": 0,
            "status": "PASS_EXPLAINED",
            "explanation": (
                "Official row-level split code removes admissions whose subject was assigned to an earlier split, preserving patient disjointness."
            ),
        }
    )
    result = pd.DataFrame(rows)
    if result["status"].eq("FAIL").any() or any(
        frame["hospital_expire_flag"].isna().any() for frame in splits.values()
    ):
        raise AssertionError("Official split size or mortality-label join failed")
    return result, splits


CORE.build_official_split_summary = build_official_split_summary
build_patient_leakage_report = CORE.build_patient_leakage_report
build_label_audit = CORE.build_label_audit
build_master_index = CORE.build_master_index
build_split_manifest = CORE.build_split_manifest


if __name__ == "__main__":
    raise SystemExit(CORE.main())

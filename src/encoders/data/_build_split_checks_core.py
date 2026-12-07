"""Steps 20-24: audit official splits and freeze the version-1 split manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_splits(release_dir: Path) -> dict[str, pd.DataFrame]:
    train = pd.read_csv(release_dir / "train.csv", low_memory=False)
    validation = pd.read_csv(release_dir / "val.csv", low_memory=False)
    test_candidates = pd.read_csv(release_dir / "test.csv", low_memory=False)
    test = test_candidates[
        test_candidates["label"].eq(1)
        & test_candidates["hadm_id"].eq(test_candidates["label_hadm_id"])
    ].copy()
    train["source_row_index"] = np.arange(len(train), dtype=np.int64)
    validation["source_row_index"] = np.arange(len(validation), dtype=np.int64)
    test["source_row_index"] = test.index.astype(np.int64)
    return {"train": train, "validation": validation, "test": test}


def build_official_split_summary(
    release_dir: Path, metadata: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    splits = _canonical_splits(release_dir)
    val_retrieval = pd.read_csv(release_dir / "val_retrieval.csv", low_memory=False)
    test_candidates = pd.read_csv(release_dir / "test.csv", low_memory=False)
    expected_source_rows = {
        "train": int(np.load(release_dir / "data_npy/train/hadm_id_train.npy", mmap_mode="r").shape[0]),
        "validation": int(np.load(release_dir / "data_npy/val/hadm_id_val.npy", mmap_mode="r").shape[0]),
        "validation_retrieval": int(
            np.load(
                release_dir / "data_npy/val_retrieval/hadm_id_val_retrieval.npy",
                mmap_mode="r",
            ).shape[0]
        ),
        "test_retrieval": int(
            np.load(release_dir / "data_npy/test/hadm_id_test.npy", mmap_mode="r").shape[0]
        ),
    }
    rows: list[dict[str, object]] = []
    for split, frame in splits.items():
        source_rows = len(frame)
        source_name = {"train": "train.csv", "validation": "val.csv", "test": "test.csv positive rows"}[split]
        expected = expected_source_rows["test_retrieval"] // 10 if split == "test" else expected_source_rows[split]
        deaths = int(frame["hospital_expire_flag"].sum())
        rows.append(
            {
                "split": split,
                "source_file": source_name,
                "source_rows": source_rows,
                "admission_count": int(frame["hadm_id"].nunique()),
                "patient_count": int(frame["subject_id"].nunique()),
                "death_count": deaths,
                "mortality_rate": deaths / len(frame),
                "expected_rows": expected,
                "row_difference": source_rows - expected,
                "status": "PASS" if source_rows == expected else "FAIL",
                "explanation": "Canonical one-row-per-admission split.",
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
                "explanation": "Official retrieval expansion: 10 candidates per query admission.",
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
            "mortality_rate": (
                float(unassigned["hospital_expire_flag"].mean()) if len(unassigned) else 0.0
            ),
            "expected_rows": len(metadata) - sum(len(frame) for frame in splits.values()),
            "row_difference": 0,
            "status": "PASS_EXPLAINED",
            "explanation": (
                "Official row-level split code removes admissions whose subject was assigned "
                "to an earlier split, preserving patient disjointness."
            ),
        }
    )
    result = pd.DataFrame(rows)
    if result["status"].eq("FAIL").any():
        raise AssertionError("Official split size differs from paired NPY arrays")
    return result, splits


def build_patient_leakage_report(splits: dict[str, pd.DataFrame]) -> dict[str, object]:
    pairwise = []
    names = list(splits)
    for index, left_name in enumerate(names):
        for right_name in names[index + 1 :]:
            left, right = splits[left_name], splits[right_name]
            entry = {"left_split": left_name, "right_split": right_name}
            for key, column in (
                ("subject_id_intersection", "subject_id"),
                ("hadm_id_intersection", "hadm_id"),
                ("cxr_path_intersection", "cxr_path"),
                ("ecg_path_intersection", "ecg_path"),
            ):
                entry[key] = len(set(left[column].dropna()) & set(right[column].dropna()))
            pairwise.append(entry)
    all_zero = all(
        value == 0
        for entry in pairwise
        for key, value in entry.items()
        if key.endswith("_intersection")
    )
    report = {
        "schema_version": 1,
        "split_unit": "one canonical row per hadm_id",
        "split_counts": {
            name: {
                "rows": len(frame),
                "patients": int(frame["subject_id"].nunique()),
                "admissions": int(frame["hadm_id"].nunique()),
            }
            for name, frame in splits.items()
        },
        "pairwise_intersections": pairwise,
        "acceptance": {
            "patient_intersections_zero": all_zero,
            "admission_intersections_zero": all_zero,
            "duplicate_input_intersections_zero": all_zero,
            "status": "PASS" if all_zero else "FAIL",
        },
    }
    if not all_zero:
        raise AssertionError("Patient, admission, or input leakage detected across splits")
    return report


def build_label_audit(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    combined = []
    for split, frame in splits.items():
        current = frame[["subject_id", "hadm_id", "hospital_expire_flag"]].copy()
        current["split"] = split
        combined.append(current)
    audit_frames = {**splits, "all_assigned": pd.concat(combined, ignore_index=True)}
    for split, frame in audit_frames.items():
        label = frame["hospital_expire_flag"]
        conflicts = (
            frame.groupby("hadm_id")["hospital_expire_flag"].nunique(dropna=False).gt(1).sum()
        )
        invalid = int((label.notna() & ~label.isin([0, 1])).sum())
        rows.append(
            {
                "split": split,
                "row_count": len(frame),
                "admission_count": int(frame["hadm_id"].nunique()),
                "label_non_null_count": int(label.notna().sum()),
                "label_null_count": int(label.isna().sum()),
                "label_zero_count": int(label.eq(0).sum()),
                "label_one_count": int(label.eq(1).sum()),
                "invalid_value_count": invalid,
                "hadm_label_conflict_count": int(conflicts),
                "mortality_rate": float(label.mean()),
                "status": (
                    "PASS" if label.notna().all() and invalid == 0 and conflicts == 0 else "FAIL"
                ),
                "label_definition": "in-hospital mortality from hospital_expire_flag only",
            }
        )
    result = pd.DataFrame(rows)
    if result["status"].eq("FAIL").any():
        raise AssertionError("Mortality label audit failed")
    return result


def build_master_index(
    metadata: pd.DataFrame,
    splits: dict[str, pd.DataFrame],
    selection_log: pd.DataFrame,
) -> pd.DataFrame:
    split_rows = []
    for split, frame in splits.items():
        part = frame[["subject_id", "hadm_id", "source_row_index"]].copy()
        part["split"] = split
        split_rows.append(part)
    split_map = pd.concat(split_rows, ignore_index=True)
    if split_map["hadm_id"].duplicated().any():
        raise AssertionError("hadm_id appears in more than one canonical split")
    selected = selection_log[selection_log["is_primary"].eq(1)].copy()
    selected = selected.pivot(
        index=["subject_id", "hadm_id"], columns="modality", values=[
            "selected_record_id", "selected_study_id", "record_time",
            "hours_from_admit", "selected_path", "selected_view"
        ]
    )
    selected.columns = [f"{value.lower()}_{modality.lower()}" for value, modality in selected.columns]
    selected = selected.reset_index()
    keep = [
        "subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag",
        "cxr_dicom_id", "cxr_study_id", "cxr_path", "ecg_study_id", "ecg_path",
    ]
    master = split_map.merge(metadata[keep], on=["subject_id", "hadm_id"], how="left", validate="one_to_one")
    master = master.merge(selected, on=["subject_id", "hadm_id"], how="left", validate="one_to_one")
    master.insert(0, "sample_id", master["hadm_id"].map(lambda x: f"SMIMIC-{int(x)}"))
    master["labs_path"] = "00_raw_readonly/labevents.csv.gz"
    master["labs_key"] = master.apply(
        lambda row: f"subject_id={int(row.subject_id)};hadm_id={int(row.hadm_id)}", axis=1
    )
    master["index_version"] = "v0"
    master = master.sort_values(["split", "subject_id", "hadm_id"], kind="stable").reset_index(drop=True)
    if master["sample_id"].duplicated().any() or master["hadm_id"].duplicated().any():
        raise AssertionError("master_index_v0 contains duplicate sample/admission keys")
    if master[["subject_id", "hadm_id", "split", "hospital_expire_flag", "cxr_path"]].isna().any().any():
        raise AssertionError("master_index_v0 key/path/label fields are incomplete")
    return master


def build_split_manifest(master: pd.DataFrame, master_path: Path) -> dict[str, object]:
    split_payload: dict[str, object] = {}
    patient_sets = {}
    for split, frame in master.groupby("split", sort=False):
        patient_ids = sorted(int(value) for value in frame["subject_id"].unique())
        hadm_ids = sorted(int(value) for value in frame["hadm_id"].unique())
        sample_ids = sorted(frame["sample_id"].astype(str).tolist())
        canonical_lists = json.dumps(
            {"patient_ids": patient_ids, "hadm_ids": hadm_ids, "sample_ids": sample_ids},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        split_payload[split] = {
            "sample_count": len(frame),
            "patient_count": len(patient_ids),
            "admission_count": len(hadm_ids),
            "death_count": int(frame["hospital_expire_flag"].sum()),
            "mortality_rate": float(frame["hospital_expire_flag"].mean()),
            "patient_ids": patient_ids,
            "hadm_ids": hadm_ids,
            "sample_ids": sample_ids,
            "lists_sha256": hashlib.sha256(canonical_lists).hexdigest(),
        }
        patient_sets[split] = set(patient_ids)
    names = list(patient_sets)
    intersections = {
        f"{left}__{right}": len(patient_sets[left] & patient_sets[right])
        for i, left in enumerate(names)
        for right in names[i + 1 :]
    }
    if any(intersections.values()):
        raise AssertionError("Cannot freeze manifest with patient overlap")
    payload = {
        "manifest_version": "v1",
        "source_index": master_path.name,
        "source_index_sha256": _sha256(master_path),
        "split_unit": "subject_id with one row per hadm_id",
        "splits": split_payload,
        "patient_intersections": intersections,
        "acceptance_status": "PASS",
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["manifest_payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--selection-log", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.release_dir / "symile_mimic_data.csv", low_memory=False)

    summary, splits = build_official_split_summary(args.release_dir, metadata)
    summary_path = args.output_dir / "official_split_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8", lineterminator="\n")
    print("STEP20_PASS official split sizes match paired arrays or are explained")

    leakage = build_patient_leakage_report(splits)
    leakage_path = args.output_dir / "patient_leakage_report.json"
    leakage_path.write_text(json.dumps(leakage, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STEP21_PASS patient, admission, CXR, and ECG intersections are zero")

    label_audit = build_label_audit(splits)
    label_path = args.output_dir / "label_audit.csv"
    label_audit.to_csv(label_path, index=False, encoding="utf-8", lineterminator="\n")
    print("STEP22_PASS labels are binary, complete, and conflict-free")

    selection_log = pd.read_csv(args.selection_log, low_memory=False)
    master = build_master_index(metadata, splits, selection_log)
    master_path = args.output_dir / "master_index_v0.parquet"
    master.to_parquet(master_path, index=False)
    reloaded = pd.read_parquet(master_path)
    if len(reloaded) != len(master) or reloaded["hadm_id"].duplicated().any():
        raise AssertionError("master_index_v0 parquet round-trip failed")
    print(f"STEP23_PASS master rows={len(master)} one row per admission")

    manifest = build_split_manifest(master, master_path)
    manifest_path = args.output_dir / "split_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("STEP24_PASS split manifest frozen with patient-disjoint hashes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

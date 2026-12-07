"""Step-14 batch audit for unreadable, malformed, non-finite, empty, or missing inputs."""

from __future__ import annotations

import argparse
import csv
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd


RELEASE_DIR = (
    "symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-"
    "electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0"
)
BATCH_SIZE = 64


def issue(
    source_path: str,
    modality: str,
    split: str,
    sample_index: int | str,
    hadm_id: int | str,
    issue_type: str,
    reason: str,
    processing_status: str,
    exclude_flag: bool,
) -> dict[str, Any]:
    return {
        "source_path": source_path,
        "modality": modality,
        "split": split,
        "sample_index": sample_index,
        "hadm_id": hadm_id,
        "issue_type": issue_type,
        "reason": reason,
        "processing_status": processing_status,
        "exclude_flag": int(exclude_flag),
    }


def split_from_path(path: Path) -> str:
    return path.parent.name


def audit_npy_arrays(release_root: Path, issues: list[dict[str, Any]]) -> dict[str, int]:
    counts = {
        "npy_files_checked": 0,
        "npy_records_checked": 0,
        "npy_shape_issues": 0,
        "npy_nonfinite_records": 0,
        "npy_invalid_indicator_records": 0,
    }
    for path in sorted((release_root / "data_npy").rglob("*.npy")):
        relative_path = path.relative_to(release_root.parent).as_posix()
        split = split_from_path(path)
        try:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except Exception as error:
            issues.append(
                issue(
                    relative_path,
                    "unknown",
                    split,
                    "",
                    "",
                    "npy_load_failure",
                    f"{type(error).__name__}: {error}",
                    "unresolved",
                    True,
                )
            )
            continue

        counts["npy_files_checked"] += 1
        counts["npy_records_checked"] += int(array.shape[0]) if array.ndim else 0
        name = path.name.lower()
        expected_tail: tuple[int, ...] | None = None
        modality = "metadata"
        if name.startswith("cxr_"):
            expected_tail = (3, 320, 320)
            modality = "cxr"
        elif name.startswith("ecg_"):
            expected_tail = (1, 5000, 12)
            modality = "ecg"
        elif name.startswith("labs_"):
            expected_tail = (50,)
            modality = "labs"
        elif name.startswith("hadm_id_") or name.startswith("label"):
            expected_tail = ()
            modality = "linkage_label"

        if expected_tail is not None and tuple(array.shape[1:]) != expected_tail:
            counts["npy_shape_issues"] += 1
            issues.append(
                issue(
                    relative_path,
                    modality,
                    split,
                    "",
                    "",
                    "shape_anomaly",
                    f"expected tail {expected_tail}, observed {tuple(array.shape[1:])}",
                    "unresolved",
                    True,
                )
            )

        if np.issubdtype(array.dtype, np.floating):
            for start in range(0, array.shape[0], BATCH_SIZE):
                batch = np.asarray(array[start : start + BATCH_SIZE])
                finite_by_record = np.isfinite(batch).reshape(len(batch), -1).all(axis=1)
                for local_index in np.flatnonzero(~finite_by_record):
                    sample_index = start + int(local_index)
                    counts["npy_nonfinite_records"] += 1
                    issues.append(
                        issue(
                            relative_path,
                            modality,
                            split,
                            sample_index,
                            "",
                            "nan_or_inf",
                            "sample contains at least one non-finite value",
                            "exclude sample pending cohort linkage",
                            True,
                        )
                    )
        if name.startswith("labs_missingness_"):
            for start in range(0, array.shape[0], 4096):
                batch = np.asarray(array[start : start + 4096])
                valid_by_record = np.isin(batch, (0, 1)).reshape(len(batch), -1).all(axis=1)
                for local_index in np.flatnonzero(~valid_by_record):
                    sample_index = start + int(local_index)
                    counts["npy_invalid_indicator_records"] += 1
                    issues.append(
                        issue(
                            relative_path,
                            "labs",
                            split,
                            sample_index,
                            "",
                            "invalid_missing_indicator",
                            "Labs missingness contains a value outside {0,1}",
                            "exclude sample pending cohort linkage",
                            True,
                        )
                    )
        print(
            f"NPY_AUDITED={relative_path} SHAPE={tuple(array.shape)} DTYPE={array.dtype}",
            flush=True,
        )
    return counts


def audit_tables(release_root: Path, raw_root: Path, issues: list[dict[str, Any]]) -> int:
    tables = sorted(raw_root.rglob("*.csv")) + sorted(raw_root.rglob("*.csv.gz"))
    checked = 0
    for path in tables:
        relative_path = path.relative_to(raw_root).as_posix()
        try:
            frame = pd.read_csv(path, nrows=1, low_memory=False)
            checked += 1
            if frame.empty:
                issues.append(
                    issue(
                        relative_path,
                        "metadata",
                        "",
                        "",
                        "",
                        "empty_table",
                        "table contains a header but no data rows",
                        "unresolved",
                        True,
                    )
                )
        except Exception as error:
            issues.append(
                issue(
                    relative_path,
                    "metadata",
                    "",
                    "",
                    "",
                    "table_read_failure",
                    f"{type(error).__name__}: {error}",
                    "unresolved",
                    True,
                )
            )
    return checked


def audit_ecg_archive(
    archive_path: Path,
    target_paths: set[str],
    issues: list[dict[str, Any]],
) -> dict[str, int]:
    found: dict[str, int] = {target: 0 for target in target_paths}
    member_count = 0
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            member_count += 1
            name = member.name.replace("\\", "/")
            prefix = "mimic-iv-ecg-1.0/"
            if name.startswith(prefix):
                name = name[len(prefix) :]
            suffix = PurePosixPath(name).suffix.lower()
            if suffix in {".hea", ".dat"}:
                stem = name[: -len(suffix)]
                if stem in found:
                    found[stem] |= 1 if suffix == ".hea" else 2
            if member_count % 100_000 == 0:
                complete = sum(bits == 3 for bits in found.values())
                print(
                    f"ECG_ARCHIVE_MEMBERS={member_count} TARGETS_COMPLETE={complete}/{len(found)}",
                    flush=True,
                )
    for target, bits in found.items():
        if bits != 3:
            missing = []
            if not bits & 1:
                missing.append(".hea")
            if not bits & 2:
                missing.append(".dat")
            issues.append(
                issue(
                    target,
                    "ecg",
                    "full_cohort",
                    "",
                    "",
                    "archive_path_incomplete",
                    "missing archive member(s): " + ", ".join(missing),
                    "unresolved",
                    True,
                )
            )
    return {
        "ecg_archive_members_checked": member_count,
        "ecg_target_paths": len(found),
        "ecg_target_paths_complete": sum(bits == 3 for bits in found.values()),
    }


def audit_cxr_paths(
    raw_root: Path,
    metadata: pd.DataFrame,
    issues: list[dict[str, Any]],
) -> dict[str, int]:
    unique_rows = metadata[["hadm_id", "cxr_path"]].drop_duplicates()
    present = 0
    for row in unique_rows.itertuples(index=False):
        path_text = str(row.cxr_path).replace("\\", "/")
        candidates = [raw_root / path_text]
        exists = any(candidate.is_file() for candidate in candidates)
        if exists:
            present += 1
        else:
            issues.append(
                issue(
                    path_text,
                    "cxr",
                    "full_cohort",
                    "",
                    int(row.hadm_id),
                    "source_path_missing",
                    "referenced MIMIC-CXR-JPG file is not present in 00_raw_readonly",
                    "open: release-provided CXR tensor remains readable; raw JPG unavailable",
                    False,
                )
            )
    return {
        "cxr_target_paths": len(unique_rows),
        "cxr_source_paths_present": present,
        "cxr_source_paths_missing": len(unique_rows) - present,
    }


def write_issues(output: Path, issues: list[dict[str, Any]]) -> None:
    fieldnames = (
        "source_path",
        "modality",
        "split",
        "sample_index",
        "hadm_id",
        "issue_type",
        "reason",
        "processing_status",
        "exclude_flag",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(issues)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw_root = args.raw_root.resolve()
    release_root = raw_root / RELEASE_DIR
    issues: list[dict[str, Any]] = []

    npy_counts = audit_npy_arrays(release_root, issues)
    table_count = audit_tables(release_root, raw_root, issues)
    metadata = pd.read_csv(
        release_root / "symile_mimic_data.csv",
        usecols=("hadm_id", "cxr_path", "ecg_path"),
    )
    cxr_counts = audit_cxr_paths(raw_root, metadata, issues)
    ecg_targets = set(metadata["ecg_path"].astype(str).str.replace("\\", "/", regex=False))
    ecg_counts = audit_ecg_archive(
        raw_root / "mimic-iv-ecg-1.0.tar.gz",
        ecg_targets,
        issues,
    )
    write_issues(args.output.resolve(), issues)

    print(f"TABLES_READABLE={table_count}")
    for name, value in npy_counts.items():
        print(f"{name.upper()}={value}")
    for name, value in cxr_counts.items():
        print(f"{name.upper()}={value}")
    for name, value in ecg_counts.items():
        print(f"{name.upper()}={value}")
    print(f"ISSUE_ROWS={len(issues)}")
    print(f"EXCLUDE_TRUE={sum(int(row['exclude_flag']) for row in issues)}")


if __name__ == "__main__":
    main()

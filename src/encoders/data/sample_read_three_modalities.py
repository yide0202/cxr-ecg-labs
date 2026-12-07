"""Generate the step-13 ten-admission three-modality sample read report."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 20260904
SAMPLE_COUNT = 10
RELEASE_DIR = (
    "symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-"
    "electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0"
)


def shape_text(array: np.ndarray) -> str:
    return "×".join(str(dimension) for dimension in array.shape)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw_root = args.raw_root.resolve()
    release_root = raw_root / RELEASE_DIR
    data_root = release_root / "data_npy" / "val"

    metadata = pd.read_csv(release_root / "val.csv", low_memory=False)
    cohort = pd.read_csv(
        release_root / "symile_mimic_data.csv",
        usecols=("subject_id", "hadm_id", "hospital_expire_flag"),
    )
    mortality = cohort.set_index("hadm_id")["hospital_expire_flag"]

    arrays = {
        "cxr": np.load(data_root / "cxr_val.npy", mmap_mode="r", allow_pickle=False),
        "ecg": np.load(data_root / "ecg_val.npy", mmap_mode="r", allow_pickle=False),
        "hadm_id": np.load(data_root / "hadm_id_val.npy", mmap_mode="r", allow_pickle=False),
        "labs_percentiles": np.load(
            data_root / "labs_percentiles_val.npy", mmap_mode="r", allow_pickle=False
        ),
        "labs_missingness": np.load(
            data_root / "labs_missingness_val.npy", mmap_mode="r", allow_pickle=False
        ),
    }
    row_counts = {name: array.shape[0] for name, array in arrays.items()}
    if set(row_counts.values()) != {len(metadata)}:
        raise RuntimeError(f"leading-dimension mismatch: {row_counts}, csv={len(metadata)}")
    if not np.array_equal(arrays["hadm_id"], metadata["hadm_id"].to_numpy()):
        raise RuntimeError("hadm_id_val.npy is not row-aligned with val.csv")

    rng = np.random.default_rng(SEED)
    sample_indices = np.sort(rng.choice(len(metadata), size=SAMPLE_COUNT, replace=False))
    if len(set(metadata.iloc[sample_indices]["hadm_id"].tolist())) != SAMPLE_COUNT:
        raise RuntimeError("random selection did not contain ten unique admissions")

    records: list[dict[str, object]] = []
    for index in sample_indices:
        row = metadata.iloc[int(index)]
        hadm_id = int(arrays["hadm_id"][index])
        if int(row["hadm_id"]) != hadm_id:
            raise RuntimeError(f"row linkage mismatch at index {index}")
        if hadm_id not in mortality.index:
            raise RuntimeError(f"mortality label missing for hadm_id {hadm_id}")

        cxr = np.asarray(arrays["cxr"][index])
        ecg = np.asarray(arrays["ecg"][index])
        labs = np.asarray(arrays["labs_percentiles"][index])
        indicators = np.asarray(arrays["labs_missingness"][index])
        if not (
            np.isfinite(cxr).all()
            and np.isfinite(ecg).all()
            and np.isfinite(labs).all()
        ):
            raise RuntimeError(f"NaN or Inf found in sampled modalities at index {index}")
        if not set(np.unique(indicators).tolist()).issubset({0, 1}):
            raise RuntimeError(f"invalid Labs missing indicator at index {index}")

        records.append(
            {
                "index": int(index),
                "subject_id": int(row["subject_id"]),
                "hadm_id": hadm_id,
                "hospital_expire_flag": int(mortality.loc[hadm_id]),
                "cxr_path": str(row["cxr_path"]),
                "ecg_path": str(row["ecg_path"]),
                "cxr_shape": shape_text(cxr),
                "cxr_min": float(cxr.min()),
                "cxr_max": float(cxr.max()),
                "ecg_shape": shape_text(ecg),
                "ecg_min": float(ecg.min()),
                "ecg_max": float(ecg.max()),
                "labs_shape": shape_text(labs),
                "labs_min": float(labs.min()),
                "labs_max": float(labs.max()),
                "labs_observed": int(indicators.sum()),
                "labs_missing": int((indicators == 0).sum()),
                "linkage": "PASS",
            }
        )

    lines = [
        "# Step 13 — Three-modality sample read report",
        "",
        f"- Random seed: `{SEED}`",
        f"- Split sampled: `validation` (`val.csv`, {len(metadata):,} admissions)",
        f"- Random unique admissions read: `{len(records)}`",
        "- Row linkage checked: `val.csv` ↔ `hadm_id_val.npy` ↔ CXR/ECG/Labs arrays",
        "- Mortality label source: `symile_mimic_data.csv: hospital_expire_flag`",
        "- Overall acceptance: `PASS`",
        "",
        "## Representation and units",
        "",
        "| Modality | Stored sample shape | Value representation | Unit |",
        "|---|---:|---|---|",
        "| CXR | 3×320×320 | ImageNet-normalized float32 image tensor | unitless normalized intensity |",
        "| ECG | 1×5000×12 | release-normalized float32 signal in [-1, 1] | unitless normalized amplitude |",
        "| Labs values | 50 | training empirical-CDF percentile or training mean percentile when missing | unitless percentile |",
        "| Labs missing indicator | 50 | 1=observed, 0=missing | binary indicator |",
        "",
        "## Sampled admissions and numeric reads",
        "",
        "| index | subject_id | hadm_id | mortality | CXR shape | CXR min | CXR max | ECG shape | ECG min | ECG max | Labs shape | Labs min | Labs max | observed | missing | linkage |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for record in records:
        lines.append(
            "| {index} | {subject_id} | {hadm_id} | {hospital_expire_flag} | {cxr_shape} | {cxr_min:.6f} | {cxr_max:.6f} | {ecg_shape} | {ecg_min:.6f} | {ecg_max:.6f} | {labs_shape} | {labs_min:.6f} | {labs_max:.6f} | {labs_observed} | {labs_missing} | {linkage} |".format(
                **record
            )
        )

    lines.extend(
        [
            "",
            "## Source path linkage for the same admissions",
            "",
            "| index | hadm_id | cxr_path | ecg_path |",
            "|---:|---:|---|---|",
        ]
    )
    for record in records:
        lines.append(
            "| {index} | {hadm_id} | `{cxr_path}` | `{ecg_path}` |".format(**record)
        )

    lines.extend(
        [
            "",
            "## Availability note",
            "",
            "All ten admissions were successfully read from the row-aligned, release-provided NPY tensors. The downloaded raw directory does not contain the separate MIMIC-CXR-JPG files referenced by `cxr_path`; CXR availability at this stage is therefore the release-provided tensor representation. The MIMIC-IV-ECG 1.0 archive is present but not extracted; ECG availability at this stage is likewise the release-provided tensor representation.",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(f"SAMPLED_ADMISSIONS={len(records)}")
    print("ALL_MODALITIES_FINITE=true")
    print("ROW_ALIGNMENT=true")
    print("SAME_HADM_LINKAGE=true")
    print("STEP13_ACCEPTANCE=PASS")


if __name__ == "__main__":
    main()

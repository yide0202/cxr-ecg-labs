"""Step 32: freeze cohort v1 from validated Step 25-31 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def remove_superseded_modal_columns(master: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "cxr_dicom_id", "cxr_study_id", "cxr_path",
        "ecg_study_id", "ecg_path",
    ]
    return master.drop(columns=columns, errors="ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_dir
    output_dir = project / "02_cohort"

    import sys
    sys.path.insert(0, str(project / "src" / "data"))
    import build_temporal_cohort as core

    master = pd.read_parquet(output_dir / "master_index_v0.parquet")
    master["admittime"] = pd.to_datetime(master["admittime"], errors="coerce")
    master["dischtime"] = pd.to_datetime(master["dischtime"], errors="coerce")
    master = remove_superseded_modal_columns(master)
    ecg_index = pd.read_csv(output_dir / "ecg_time_index.csv", parse_dates=["ecg_time"])
    cxr_index = pd.read_csv(output_dir / "cxr_time_index.csv", parse_dates=["cxr_time"])
    labs_index = pd.read_parquet(output_dir / "labs_time_index.parquet")
    labs_index["charttime"] = pd.to_datetime(labs_index["charttime"], errors="coerce")
    exclusion = pd.read_csv(output_dir / "exclusion_log.csv", low_memory=False)
    if exclusion["included"].dtype != bool:
        exclusion["included"] = exclusion["included"].astype(str).str.lower().eq("true")
    _, anchor = core.build_anchor_definition(master, ecg_index, labs_index, cxr_index)

    cohort = core.build_cohort_index(
        master, exclusion, ecg_index, labs_index, cxr_index, anchor
    )
    final_count = int(exclusion["included"].sum())
    flow = pd.read_csv(output_dir / "cohort_flow.csv")
    if len(cohort) != final_count or int(flow.iloc[-1]["remaining_count"]) != final_count:
        raise AssertionError("Frozen cohort count differs from exclusion log or cohort flow")
    cohort_path = output_dir / "cohort_index_v1.parquet"
    cohort.to_parquet(cohort_path, index=False)
    reloaded = pd.read_parquet(cohort_path)
    if len(reloaded) != final_count or reloaded["hadm_id"].duplicated().any():
        raise AssertionError("Frozen cohort parquet round-trip failed")
    digest = core._sha256(cohort_path)
    (output_dir / "cohort_index_v1.sha256").write_text(
        f"{digest}  {cohort_path.name}\n", encoding="ascii"
    )
    print(f"STEP32_PASS frozen_rows={len(cohort)} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

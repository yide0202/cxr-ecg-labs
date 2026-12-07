"""Resume Steps 30-32 from the validated Step 25-29 outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_temporal_leakage_report(anchor: pd.DataFrame, labs_index: pd.DataFrame) -> pd.DataFrame:
    eligible = anchor[anchor["complete_inputs"]].copy()
    labs = labs_index.merge(
        eligible[["hadm_id", "analysis_anchor"]], on="hadm_id", how="inner", validate="many_to_one"
    )
    rows = [
        {
            "feature_group": "ECG waveform", "timestamp_field": "ecg_time",
            "rows_checked": len(eligible),
            "after_anchor_count": int(eligible["ecg_time"].gt(eligible["analysis_anchor"]).sum()),
            "outcome_proxy": False, "included_in_main_model": True,
            "decision": "INCLUDE", "notes": "Selected 0-24h ECG only.",
        },
        {
            "feature_group": "Labs values", "timestamp_field": "charttime",
            "rows_checked": len(labs),
            "after_anchor_count": int(labs["charttime"].gt(labs["analysis_anchor"]).sum()),
            "outcome_proxy": False, "included_in_main_model": True,
            "decision": "INCLUDE",
            "notes": "Earliest value per itemid in 0-24h; no future lab values retained.",
        },
        {
            "feature_group": "CXR pixels", "timestamp_field": "cxr_time",
            "rows_checked": len(eligible),
            "after_anchor_count": int(eligible["cxr_time"].gt(eligible["analysis_anchor"]).sum()),
            "outcome_proxy": False, "included_in_main_model": True,
            "decision": "INCLUDE", "notes": "Selected AP/PA CXR in 24-72h.",
        },
        {
            "feature_group": "hospital_expire_flag", "timestamp_field": "outcome",
            "rows_checked": len(eligible), "after_anchor_count": 0,
            "outcome_proxy": True, "included_in_main_model": False,
            "decision": "TARGET_ONLY",
            "notes": "Mortality outcome; never exposed as an input feature.",
        },
        {
            "feature_group": "dischtime deathtime dod discharge_location",
            "timestamp_field": "post-admission outcome fields",
            "rows_checked": len(eligible),
            "after_anchor_count": int(eligible["dischtime"].gt(eligible["analysis_anchor"]).sum()),
            "outcome_proxy": True, "included_in_main_model": False,
            "decision": "EXCLUDE_FROM_FEATURES",
            "notes": "Outcome and future-care proxies are index/audit fields only.",
        },
        {
            "feature_group": "treatment information", "timestamp_field": "not present",
            "rows_checked": 0, "after_anchor_count": 0,
            "outcome_proxy": True, "included_in_main_model": False,
            "decision": "NOT_INGESTED",
            "notes": "No medications, procedures, interventions, or post-anchor treatments are model inputs.",
        },
    ]
    result = pd.DataFrame(rows)
    result["status"] = np.where(
        result["included_in_main_model"] & result["after_anchor_count"].gt(0), "FAIL", "PASS"
    )
    if result.loc[result["included_in_main_model"], "after_anchor_count"].sum() != 0:
        raise AssertionError("Main-model feature after anchor detected")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_dir
    output_dir = project / "02_cohort"

    import sys
    sys.path.insert(0, str(project / "src" / "data"))
    import build_temporal_cohort as core

    metadata = pd.read_csv(
        project / "00_raw_readonly/symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0/symile_mimic_data.csv",
        low_memory=False,
    )
    for field in ("admittime", "dischtime", "deathtime"):
        metadata[field] = pd.to_datetime(metadata[field], errors="coerce")
    master = pd.read_parquet(output_dir / "master_index_v0.parquet")
    master["admittime"] = pd.to_datetime(master["admittime"], errors="coerce")
    master["dischtime"] = pd.to_datetime(master["dischtime"], errors="coerce")
    ecg_index = pd.read_csv(output_dir / "ecg_time_index.csv", parse_dates=["ecg_time"])
    cxr_index = pd.read_csv(output_dir / "cxr_time_index.csv", parse_dates=["cxr_time"])
    labs_index = pd.read_parquet(output_dir / "labs_time_index.parquet")
    labs_index["charttime"] = pd.to_datetime(labs_index["charttime"], errors="coerce")

    _, anchor = core.build_anchor_definition(master, ecg_index, labs_index, cxr_index)
    leakage = build_temporal_leakage_report(anchor, labs_index)
    leakage.to_csv(
        output_dir / "temporal_leakage_report.csv", index=False,
        encoding="utf-8", lineterminator="\n"
    )
    print("STEP30_PASS main-model inputs after anchor=0")

    exclusion, flow = core.build_exclusions_and_flow(
        metadata, master, ecg_index, labs_index, cxr_index, anchor
    )
    exclusion.to_csv(
        output_dir / "exclusion_log.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    flow.to_csv(
        output_dir / "cohort_flow.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    final_count = int(exclusion["included"].sum())
    print(f"STEP31_PASS original={len(exclusion)} final={final_count} flow_closed=true")

    cohort = core.build_cohort_index(
        master, exclusion, ecg_index, labs_index, cxr_index, anchor
    )
    if len(cohort) != final_count:
        raise AssertionError("Frozen cohort count differs from cohort flow")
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

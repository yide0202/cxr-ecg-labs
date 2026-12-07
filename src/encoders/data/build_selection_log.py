"""Step 19: select one primary CXR and ECG record per admission."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _parse_cxr_time(frame: pd.DataFrame) -> pd.Series:
    date_text = pd.to_numeric(frame["StudyDate"], errors="coerce").astype("Int64").astype("string")
    time_text = (
        pd.to_numeric(frame["StudyTime"], errors="coerce")
        .fillna(-1)
        .astype("int64")
        .astype(str)
        .str.zfill(6)
    )
    return pd.to_datetime(date_text + " " + time_text, format="%Y%m%d %H%M%S", errors="coerce")


def _select_cxr(admissions: pd.DataFrame, cxr_metadata: Path) -> pd.DataFrame:
    columns = [
        "dicom_id",
        "subject_id",
        "study_id",
        "ViewPosition",
        "StudyDate",
        "StudyTime",
        "ViewCodeSequence_CodeMeaning",
    ]
    cxr = pd.read_csv(cxr_metadata, usecols=columns, low_memory=False)
    cxr["source_row"] = range(len(cxr))
    cxr["record_time"] = _parse_cxr_time(cxr)
    cxr = cxr[cxr["ViewPosition"].isin(["AP", "PA"]) & cxr["record_time"].notna()].copy()
    merged = admissions[["subject_id", "hadm_id", "admittime", "cxr_dicom_id"]].merge(
        cxr, on="subject_id", how="left"
    )
    merged["hours_from_admit"] = (
        merged["record_time"] - merged["admittime"]
    ).dt.total_seconds() / 3600.0
    window = merged[
        merged["hours_from_admit"].gt(24.0)
        & merged["hours_from_admit"].le(72.0)
    ].copy()
    window = window.sort_values(
        ["hadm_id", "record_time", "source_row"], kind="stable"
    )
    counts = window.groupby("hadm_id").size().rename("raw_candidate_count")
    earliest = (
        window.drop_duplicates("hadm_id", keep="first")
        .set_index("hadm_id")[["dicom_id", "record_time"]]
        .rename(
            columns={
                "dicom_id": "earliest_window_record_id",
                "record_time": "earliest_window_time",
            }
        )
    )

    # The approved Step 33 exception provides pixels only for the official NPY
    # queue. Therefore, the official selected DICOM is the eligible pixel-backed
    # CXR, while raw-window counts and any earlier metadata-only record are kept.
    eligible = window[window["dicom_id"].eq(window["cxr_dicom_id"])].copy()
    eligible_counts = eligible.groupby("hadm_id").size().rename("eligible_candidate_count")
    selected = eligible.drop_duplicates("hadm_id", keep="first").set_index("hadm_id")

    base = admissions[["subject_id", "hadm_id", "admittime", "cxr_dicom_id"]].copy()
    base = base.join(counts, on="hadm_id").join(eligible_counts, on="hadm_id").join(earliest, on="hadm_id")
    fields = [
        "dicom_id",
        "study_id",
        "record_time",
        "hours_from_admit",
        "ViewPosition",
        "ViewCodeSequence_CodeMeaning",
    ]
    base = base.join(selected[fields], on="hadm_id")
    base["raw_candidate_count"] = base["raw_candidate_count"].fillna(0).astype(int)
    base["eligible_candidate_count"] = base["eligible_candidate_count"].fillna(0).astype(int)
    base["modality"] = "CXR"
    base["window_rule"] = "24h < record_time - admittime <= 72h; AP/PA"
    base["selected_record_id"] = base["dicom_id"]
    base["selected_study_id"] = base["study_id"]
    base["selected_path"] = base.apply(
        lambda row: (
            f"files/p{str(int(row.subject_id))[:2]}/p{int(row.subject_id)}/"
            f"s{int(row.study_id)}/{row.dicom_id}.jpg"
            if pd.notna(row["dicom_id"])
            else pd.NA
        ),
        axis=1,
    )
    base["selected_view"] = base["ViewPosition"]
    base["official_selected_record_id"] = base["cxr_dicom_id"]
    base["official_match"] = base["selected_record_id"].eq(base["official_selected_record_id"])
    base["is_primary"] = base["selected_record_id"].notna().astype(int)
    base["selection_changed_from_raw_earliest"] = (
        base["selected_record_id"].notna()
        & base["earliest_window_record_id"].notna()
        & base["selected_record_id"].ne(base["earliest_window_record_id"])
    ).astype(int)
    base["selection_rule"] = (
        "earliest AP/PA in 24-72h among pixel-backed official NPY queue"
    )
    base["tie_break_rule"] = "record_time then source metadata row order"
    base["selection_issue"] = ""
    base.loc[base["selected_record_id"].isna(), "selection_issue"] = "NO_ELIGIBLE_CXR"
    base.loc[
        base["selection_changed_from_raw_earliest"].eq(1), "selection_issue"
    ] = "EARLIER_METADATA_CANDIDATE_NOT_IN_SUPPLIED_TENSOR_QUEUE"
    base["quality_check_stage"] = "pixel readability covered by approved Step 33 NPY exception"
    return base


def _select_ecg(
    admissions: pd.DataFrame, ecg_record_list: Path, ecg_data_dir: Path
) -> pd.DataFrame:
    ecg = pd.read_csv(
        ecg_record_list,
        usecols=["subject_id", "study_id", "file_name", "ecg_time", "path"],
        parse_dates=["ecg_time"],
        low_memory=False,
    )
    ecg["source_row"] = range(len(ecg))
    merged = admissions[["subject_id", "hadm_id", "admittime", "ecg_study_id"]].merge(
        ecg, on="subject_id", how="left"
    )
    merged["hours_from_admit"] = (
        merged["ecg_time"] - merged["admittime"]
    ).dt.total_seconds() / 3600.0
    window = merged[
        merged["hours_from_admit"].ge(0.0)
        & merged["hours_from_admit"].le(24.0)
    ].copy()
    window["hea_exists"] = window["path"].map(
        lambda value: (ecg_data_dir / f"{value}.hea").is_file()
    )
    window["dat_exists"] = window["path"].map(
        lambda value: (ecg_data_dir / f"{value}.dat").is_file()
    )
    window["path_pair_exists"] = window["hea_exists"] & window["dat_exists"]
    window = window.sort_values(["hadm_id", "ecg_time", "source_row"], kind="stable")
    counts = window.groupby("hadm_id").size().rename("raw_candidate_count")
    eligible = window[window["path_pair_exists"]].copy()
    eligible_counts = eligible.groupby("hadm_id").size().rename("eligible_candidate_count")
    selected = eligible.drop_duplicates("hadm_id", keep="first").set_index("hadm_id")

    base = admissions[["subject_id", "hadm_id", "admittime", "ecg_study_id"]].copy()
    base = base.join(counts, on="hadm_id").join(eligible_counts, on="hadm_id")
    fields = ["study_id", "file_name", "ecg_time", "hours_from_admit", "path"]
    base = base.join(selected[fields], on="hadm_id")
    base["raw_candidate_count"] = base["raw_candidate_count"].fillna(0).astype(int)
    base["eligible_candidate_count"] = base["eligible_candidate_count"].fillna(0).astype(int)
    base["modality"] = "ECG"
    base["window_rule"] = "0h <= ecg_time - admittime <= 24h"
    base["selected_record_id"] = base["study_id"].astype("Int64")
    base["selected_study_id"] = base["study_id"].astype("Int64")
    base["record_time"] = base["ecg_time"]
    base["selected_path"] = base["path"]
    base["selected_view"] = pd.NA
    base["official_selected_record_id"] = base["ecg_study_id"].astype("Int64")
    base["official_match"] = base["selected_record_id"].eq(
        base["official_selected_record_id"]
    ).fillna(False)
    base["is_primary"] = base["selected_record_id"].notna().astype(int)
    base["earliest_window_record_id"] = base["selected_record_id"]
    base["earliest_window_time"] = base["record_time"]
    base["selection_changed_from_raw_earliest"] = 0
    base["selection_rule"] = "earliest paired WFDB record in 0-24h after admission"
    base["tie_break_rule"] = "ecg_time then source record_list row order"
    base["selection_issue"] = ""
    base.loc[base["selected_record_id"].isna(), "selection_issue"] = "NO_ELIGIBLE_ECG_0_24H"
    base["quality_check_stage"] = "signal-value quality deferred to Steps 41-44"
    return base


def build_selection_log(
    metadata: Path,
    cxr_metadata: Path,
    ecg_record_list: Path,
    ecg_data_dir: Path,
) -> pd.DataFrame:
    usecols = [
        "subject_id",
        "hadm_id",
        "admittime",
        "cxr_dicom_id",
        "ecg_study_id",
    ]
    admissions = pd.read_csv(metadata, usecols=usecols, parse_dates=["admittime"])
    if admissions["hadm_id"].duplicated().any():
        raise ValueError("Metadata hadm_id is not unique")
    cxr_log = _select_cxr(admissions, cxr_metadata)
    ecg_log = _select_ecg(admissions, ecg_record_list, ecg_data_dir)
    output = pd.concat([cxr_log, ecg_log], ignore_index=True)
    output = output[
        [
            "subject_id",
            "hadm_id",
            "modality",
            "admittime",
            "window_rule",
            "raw_candidate_count",
            "eligible_candidate_count",
            "earliest_window_record_id",
            "earliest_window_time",
            "selected_record_id",
            "selected_study_id",
            "record_time",
            "hours_from_admit",
            "selected_path",
            "selected_view",
            "official_selected_record_id",
            "official_match",
            "is_primary",
            "selection_changed_from_raw_earliest",
            "selection_rule",
            "tie_break_rule",
            "selection_issue",
            "quality_check_stage",
        ]
    ].sort_values(["hadm_id", "modality"], kind="stable")

    primary_counts = output.groupby(["hadm_id", "modality"])["is_primary"].sum()
    if primary_counts.gt(1).any():
        raise AssertionError("More than one primary record selected per admission/modality")
    cxr_rows = output[output["modality"].eq("CXR")]
    if not cxr_rows["is_primary"].eq(1).all():
        raise AssertionError("Every released admission must retain one pixel-backed CXR")
    ecg_rows = output[output["modality"].eq("ECG") & output["is_primary"].eq(1)]
    if not ecg_rows["hours_from_admit"].between(0.0, 24.0, inclusive="both").all():
        raise AssertionError("Selected ECG outside the 0-24h window")
    return output.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--cxr-metadata", type=Path, required=True)
    parser.add_argument("--ecg-record-list", type=Path, required=True)
    parser.add_argument("--ecg-data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = build_selection_log(
        args.metadata, args.cxr_metadata, args.ecg_record_list, args.ecg_data_dir
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, encoding="utf-8", lineterminator="\n")
    summary = output.groupby("modality").agg(
        admissions=("hadm_id", "size"),
        selected=("is_primary", "sum"),
        multiple_raw_candidates=("raw_candidate_count", lambda x: int(x.gt(1).sum())),
        max_raw_candidates=("raw_candidate_count", "max"),
        official_matches=("official_match", "sum"),
    )
    print(summary.to_string())
    print("STEP19_PASS at most one primary record per admission and modality")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

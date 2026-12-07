"""Steps 25-32: normalize time, enforce windows, audit leakage, and freeze cohort v1."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


TIME_BASIS = "MIMIC deidentified local clinical time; timezone-naive"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _time_log_row(
    source: str,
    field: str,
    values: pd.Series,
    parsed: pd.Series,
    notes: str,
) -> dict[str, object]:
    non_null = int(values.notna().sum())
    failures = int((values.notna() & parsed.isna()).sum())
    return {
        "source": source,
        "time_field": field,
        "rows_evaluated": len(values),
        "non_null_source_values": non_null,
        "normalized_non_null_values": int(parsed.notna().sum()),
        "parse_failure_count": failures,
        "normalized_format": "YYYY-MM-DD HH:MM:SS",
        "time_basis": TIME_BASIS,
        "minimum_time": parsed.min().isoformat(sep=" ") if parsed.notna().any() else "",
        "maximum_time": parsed.max().isoformat(sep=" ") if parsed.notna().any() else "",
        "status": "PASS" if failures == 0 else "FAIL",
        "notes": notes,
    }


def scan_and_select_labs(
    labevents_path: Path,
    admissions: pd.DataFrame,
    lab_itemids: list[int],
    chunksize: int = 1_000_000,
) -> tuple[pd.DataFrame, list[dict[str, object]], dict[str, int]]:
    intervals = admissions[["subject_id", "hadm_id", "admittime"]].copy()
    subjects = set(intervals["subject_id"].astype(int))
    itemids = set(lab_itemids)
    best: pd.DataFrame | None = None
    candidate_counts: pd.Series | None = None
    source_rows = 0
    relevant_numeric_rows = 0
    chart_source_non_null = 0
    chart_normalized_non_null = 0
    chart_failures = 0
    store_source_non_null = 0
    store_normalized_non_null = 0
    store_failures = 0
    chart_min: pd.Timestamp | None = None
    chart_max: pd.Timestamp | None = None
    store_min: pd.Timestamp | None = None
    store_max: pd.Timestamp | None = None

    columns = [
        "labevent_id", "subject_id", "hadm_id", "itemid", "charttime",
        "storetime", "value", "valuenum", "valueuom"
    ]
    for chunk_index, chunk in enumerate(
        pd.read_csv(labevents_path, usecols=columns, chunksize=chunksize, low_memory=False),
        start=1,
    ):
        source_rows += len(chunk)
        chunk = chunk[
            chunk["subject_id"].isin(subjects)
            & chunk["itemid"].isin(itemids)
            & chunk["valuenum"].notna()
        ].copy()
        if chunk.empty:
            if chunk_index % 20 == 0:
                print(f"LAB_SCAN chunk={chunk_index} source_rows={source_rows}", flush=True)
            continue
        relevant_numeric_rows += len(chunk)
        chart_raw = chunk["charttime"].copy()
        store_raw = chunk["storetime"].copy()
        chunk["charttime"] = pd.to_datetime(chart_raw, errors="coerce")
        chunk["storetime"] = pd.to_datetime(store_raw, errors="coerce")
        chart_source_non_null += int(chart_raw.notna().sum())
        chart_normalized_non_null += int(chunk["charttime"].notna().sum())
        chart_failures += int((chart_raw.notna() & chunk["charttime"].isna()).sum())
        store_source_non_null += int(store_raw.notna().sum())
        store_normalized_non_null += int(chunk["storetime"].notna().sum())
        store_failures += int((store_raw.notna() & chunk["storetime"].isna()).sum())
        if chunk["charttime"].notna().any():
            local_min, local_max = chunk["charttime"].min(), chunk["charttime"].max()
            chart_min = local_min if chart_min is None else min(chart_min, local_min)
            chart_max = local_max if chart_max is None else max(chart_max, local_max)
        if chunk["storetime"].notna().any():
            local_min, local_max = chunk["storetime"].min(), chunk["storetime"].max()
            store_min = local_min if store_min is None else min(store_min, local_min)
            store_max = local_max if store_max is None else max(store_max, local_max)

        chunk = chunk.rename(columns={"hadm_id": "source_hadm_id"})
        merged = chunk.merge(intervals, on="subject_id", how="inner")
        merged["hours_from_admit"] = (
            merged["charttime"] - merged["admittime"]
        ).dt.total_seconds() / 3600.0
        window = merged[
            merged["hours_from_admit"].ge(0.0)
            & merged["hours_from_admit"].le(24.0)
        ].copy()
        if not window.empty:
            counts = window.groupby(["hadm_id", "itemid"]).size()
            candidate_counts = counts if candidate_counts is None else candidate_counts.add(counts, fill_value=0)
            current = (
                window.sort_values(["hadm_id", "itemid", "charttime", "labevent_id"], kind="stable")
                .drop_duplicates(["hadm_id", "itemid"], keep="first")
            )
            best = current if best is None else pd.concat([best, current], ignore_index=True)
            best = (
                best.sort_values(["hadm_id", "itemid", "charttime", "labevent_id"], kind="stable")
                .drop_duplicates(["hadm_id", "itemid"], keep="first")
            )
        if chunk_index % 20 == 0:
            print(
                f"LAB_SCAN chunk={chunk_index} source_rows={source_rows} "
                f"relevant_numeric_rows={relevant_numeric_rows} selected_pairs={0 if best is None else len(best)}",
                flush=True,
            )

    if best is None:
        best = pd.DataFrame(
            columns=[
                "labevent_id", "subject_id", "source_hadm_id", "itemid", "charttime",
                "storetime", "value", "valuenum", "valueuom", "hadm_id",
                "admittime", "hours_from_admit"
            ]
        )
    if candidate_counts is None:
        candidate_counts = pd.Series(dtype="int64")
    count_frame = candidate_counts.rename("candidate_count").reset_index()
    best = best.merge(count_frame, on=["hadm_id", "itemid"], how="left", validate="one_to_one")
    best["candidate_count"] = best["candidate_count"].fillna(0).astype(int)
    best.insert(0, "sample_id", best["hadm_id"].map(lambda x: f"SMIMIC-{int(x)}"))
    best["selection_rank"] = 1
    best["selection_rule"] = "earliest non-null numeric value per itemid in 0-24h after admission"
    best = best[
        [
            "sample_id", "subject_id", "hadm_id", "itemid", "labevent_id",
            "source_hadm_id", "charttime", "storetime", "hours_from_admit",
            "value", "valuenum", "valueuom", "candidate_count", "selection_rank",
            "selection_rule"
        ]
    ].sort_values(["hadm_id", "itemid"], kind="stable").reset_index(drop=True)

    log_rows = [
        {
            "source": labevents_path.name,
            "time_field": "charttime",
            "rows_evaluated": relevant_numeric_rows,
            "non_null_source_values": chart_source_non_null,
            "normalized_non_null_values": chart_normalized_non_null,
            "parse_failure_count": chart_failures,
            "normalized_format": "YYYY-MM-DD HH:MM:SS",
            "time_basis": TIME_BASIS,
            "minimum_time": chart_min.isoformat(sep=" ") if chart_min is not None else "",
            "maximum_time": chart_max.isoformat(sep=" ") if chart_max is not None else "",
            "status": "PASS" if chart_failures == 0 else "FAIL",
            "notes": "Cohort subjects, official 50 itemids, and non-null valuenum rows.",
        },
        {
            "source": labevents_path.name,
            "time_field": "storetime",
            "rows_evaluated": relevant_numeric_rows,
            "non_null_source_values": store_source_non_null,
            "normalized_non_null_values": store_normalized_non_null,
            "parse_failure_count": store_failures,
            "normalized_format": "YYYY-MM-DD HH:MM:SS",
            "time_basis": TIME_BASIS,
            "minimum_time": store_min.isoformat(sep=" ") if store_min is not None else "",
            "maximum_time": store_max.isoformat(sep=" ") if store_max is not None else "",
            "status": "PASS" if store_failures == 0 else "FAIL",
            "notes": "Retained for provenance; selection uses charttime.",
        },
    ]
    counters = {
        "source_rows_scanned": source_rows,
        "relevant_numeric_rows": relevant_numeric_rows,
        "selected_lab_pairs": len(best),
    }
    return best, log_rows, counters


def build_time_normalization_log(
    metadata: pd.DataFrame,
    selection: pd.DataFrame,
    lab_log_rows: list[dict[str, object]],
) -> pd.DataFrame:
    rows = []
    for field in ("admittime", "dischtime", "deathtime"):
        values = metadata[field]
        rows.append(
            _time_log_row(
                "symile_mimic_data.csv", field, values,
                pd.to_datetime(values, errors="coerce"),
                "Admission timeline field from official paired metadata.",
            )
        )
    for modality, source in (("CXR", "mimic-cxr-2.0.0-metadata.csv.gz"), ("ECG", "record_list.csv")):
        values = selection.loc[selection["modality"].eq(modality), "record_time"]
        rows.append(
            _time_log_row(
                source, "record_time", values,
                pd.to_datetime(values, errors="coerce"),
                f"Selected {modality} records from Step 19.",
            )
        )
    rows.extend(lab_log_rows)
    result = pd.DataFrame(rows)
    if result["status"].eq("FAIL").any():
        raise AssertionError("Critical time normalization produced parse failures")
    return result


def build_ecg_time_index(selection: pd.DataFrame, ecg_data_dir: Path) -> pd.DataFrame:
    ecg = selection[selection["modality"].eq("ECG") & selection["is_primary"].eq(1)].copy()
    ecg["ecg_time"] = pd.to_datetime(ecg["record_time"], errors="coerce")
    ecg["sample_id"] = ecg["hadm_id"].map(lambda x: f"SMIMIC-{int(x)}")
    ecg["ecg_study_id"] = pd.to_numeric(ecg["selected_study_id"], errors="coerce").astype("Int64")
    ecg["ecg_path"] = ecg["selected_path"]
    ecg["hea_exists"] = ecg["ecg_path"].map(lambda x: (ecg_data_dir / f"{x}.hea").is_file())
    ecg["dat_exists"] = ecg["ecg_path"].map(lambda x: (ecg_data_dir / f"{x}.dat").is_file())
    result = ecg[
        [
            "sample_id", "subject_id", "hadm_id", "ecg_study_id", "ecg_path",
            "ecg_time", "hours_from_admit", "raw_candidate_count",
            "eligible_candidate_count", "hea_exists", "dat_exists", "selection_rule"
        ]
    ].sort_values("hadm_id").reset_index(drop=True)
    if result["hadm_id"].duplicated().any():
        raise AssertionError("More than one ECG retained per admission")
    if not result["hours_from_admit"].between(0.0, 24.0, inclusive="both").all():
        raise AssertionError("ECG window violation")
    if not (result["hea_exists"] & result["dat_exists"]).all():
        raise AssertionError("Selected ECG missing WFDB file pair")
    return result


def build_cxr_time_index(selection: pd.DataFrame) -> pd.DataFrame:
    cxr = selection[selection["modality"].eq("CXR") & selection["is_primary"].eq(1)].copy()
    cxr["cxr_time"] = pd.to_datetime(cxr["record_time"], errors="coerce")
    cxr["sample_id"] = cxr["hadm_id"].map(lambda x: f"SMIMIC-{int(x)}")
    cxr["cxr_dicom_id"] = cxr["selected_record_id"]
    cxr["cxr_study_id"] = pd.to_numeric(cxr["selected_study_id"], errors="coerce").astype("Int64")
    cxr["cxr_path"] = cxr["selected_path"]
    cxr["view_position"] = cxr["selected_view"]
    result = cxr[
        [
            "sample_id", "subject_id", "hadm_id", "cxr_dicom_id", "cxr_study_id",
            "cxr_path", "cxr_time", "hours_from_admit", "view_position",
            "raw_candidate_count", "eligible_candidate_count",
            "selection_changed_from_raw_earliest", "selection_rule"
        ]
    ].sort_values("hadm_id").reset_index(drop=True)
    if result["hadm_id"].duplicated().any():
        raise AssertionError("More than one CXR retained per admission")
    if not (result["hours_from_admit"].gt(24.0) & result["hours_from_admit"].le(72.0)).all():
        raise AssertionError("CXR window violation")
    if not result["view_position"].isin(["AP", "PA"]).all():
        raise AssertionError("CXR view violation")
    return result


def build_anchor_definition(
    master: pd.DataFrame,
    ecg_index: pd.DataFrame,
    labs_index: pd.DataFrame,
    cxr_index: pd.DataFrame,
) -> tuple[dict[str, object], pd.DataFrame]:
    lab_completion = labs_index.groupby("hadm_id")["charttime"].max().rename("labs_completion_time")
    anchor = master[["sample_id", "subject_id", "hadm_id", "admittime", "dischtime"]].copy()
    anchor["admittime"] = pd.to_datetime(anchor["admittime"], errors="coerce")
    anchor["dischtime"] = pd.to_datetime(anchor["dischtime"], errors="coerce")
    anchor = anchor.merge(
        ecg_index[["hadm_id", "ecg_time"]], on="hadm_id", how="left", validate="one_to_one"
    )
    anchor = anchor.join(lab_completion, on="hadm_id")
    anchor = anchor.merge(
        cxr_index[["hadm_id", "cxr_time"]], on="hadm_id", how="left", validate="one_to_one"
    )
    time_columns = ["ecg_time", "labs_completion_time", "cxr_time"]
    anchor["complete_inputs"] = anchor[time_columns].notna().all(axis=1)
    anchor["analysis_anchor"] = anchor[time_columns].max(axis=1)
    anchor.loc[~anchor["complete_inputs"], "analysis_anchor"] = pd.NaT
    anchor["anchor_source_modality"] = ""
    eligible = anchor["complete_inputs"]
    if eligible.any():
        source_map = {
            "ecg_time": "ECG", "labs_completion_time": "Labs", "cxr_time": "CXR"
        }
        anchor.loc[eligible, "anchor_source_modality"] = (
            anchor.loc[eligible, time_columns].idxmax(axis=1).map(source_map)
        )
    anchor["comparison_anchor"] = anchor["analysis_anchor"]
    anchor["comparison_anchor_policy"] = "freeze complete-input anchor across all modality combinations"

    samples = []
    for row in anchor[anchor["complete_inputs"]].itertuples(index=False):
        samples.append(
            {
                "sample_id": row.sample_id,
                "hadm_id": int(row.hadm_id),
                "analysis_anchor": row.analysis_anchor.isoformat(sep=" "),
                "anchor_source_modality": row.anchor_source_modality,
                "comparison_anchor": row.comparison_anchor.isoformat(sep=" "),
            }
        )
    definition = {
        "version": "v1",
        "time_basis": TIME_BASIS,
        "main_complete_analysis_rule": "max(ecg_time, latest selected lab completion time, cxr_time)",
        "comparison_fairness_rule": "freeze the complete-input anchor for every missing-modality combination",
        "tie_source_priority": ["ECG", "Labs", "CXR"],
        "base_sample_count": len(anchor),
        "complete_input_sample_count": int(anchor["complete_inputs"].sum()),
        "incomplete_samples_are_excluded_in_step": 31,
        "samples": samples,
    }
    if anchor.loc[eligible, "analysis_anchor"].isna().any() or anchor.loc[eligible, "anchor_source_modality"].eq("").any():
        raise AssertionError("Complete-input sample lacks unique anchor/source")
    return definition, anchor


def build_temporal_leakage_report(
    anchor: pd.DataFrame,
    ecg_index: pd.DataFrame,
    labs_index: pd.DataFrame,
    cxr_index: pd.DataFrame,
) -> pd.DataFrame:
    eligible = anchor[anchor["complete_inputs"]].copy()
    ecg = eligible.merge(ecg_index[["hadm_id", "ecg_time"]], on="hadm_id", validate="one_to_one")
    cxr = eligible.merge(cxr_index[["hadm_id", "cxr_time"]], on="hadm_id", validate="one_to_one")
    labs = labs_index.merge(eligible[["hadm_id", "analysis_anchor"]], on="hadm_id", how="inner")
    rows = [
        {
            "feature_group": "ECG waveform",
            "timestamp_field": "ecg_time",
            "rows_checked": len(ecg),
            "after_anchor_count": int(ecg["ecg_time"].gt(ecg["analysis_anchor"]).sum()),
            "outcome_proxy": False,
            "included_in_main_model": True,
            "decision": "INCLUDE",
            "notes": "Selected 0-24h ECG only.",
        },
        {
            "feature_group": "Labs values",
            "timestamp_field": "charttime",
            "rows_checked": len(labs),
            "after_anchor_count": int(labs["charttime"].gt(labs["analysis_anchor"]).sum()),
            "outcome_proxy": False,
            "included_in_main_model": True,
            "decision": "INCLUDE",
            "notes": "Earliest value per itemid in 0-24h; no future lab values retained.",
        },
        {
            "feature_group": "CXR pixels",
            "timestamp_field": "cxr_time",
            "rows_checked": len(cxr),
            "after_anchor_count": int(cxr["cxr_time"].gt(cxr["analysis_anchor"]).sum()),
            "outcome_proxy": False,
            "included_in_main_model": True,
            "decision": "INCLUDE",
            "notes": "Selected AP/PA CXR in 24-72h.",
        },
        {
            "feature_group": "hospital_expire_flag",
            "timestamp_field": "outcome",
            "rows_checked": len(eligible),
            "after_anchor_count": 0,
            "outcome_proxy": True,
            "included_in_main_model": False,
            "decision": "TARGET_ONLY",
            "notes": "Mortality outcome; never exposed as an input feature.",
        },
        {
            "feature_group": "dischtime deathtime dod discharge_location",
            "timestamp_field": "post-admission outcome fields",
            "rows_checked": len(eligible),
            "after_anchor_count": int(eligible["dischtime"].gt(eligible["analysis_anchor"]).sum()),
            "outcome_proxy": True,
            "included_in_main_model": False,
            "decision": "EXCLUDE_FROM_FEATURES",
            "notes": "Outcome and future-care proxies are index/audit fields only.",
        },
        {
            "feature_group": "treatment information",
            "timestamp_field": "not present",
            "rows_checked": 0,
            "after_anchor_count": 0,
            "outcome_proxy": True,
            "included_in_main_model": False,
            "decision": "NOT_INGESTED",
            "notes": "No medications, procedures, interventions, or post-anchor treatments are model inputs.",
        },
    ]
    result = pd.DataFrame(rows)
    included_after = result.loc[result["included_in_main_model"], "after_anchor_count"].sum()
    if included_after != 0:
        raise AssertionError("Main-model feature after anchor detected")
    result["status"] = np.where(
        result["included_in_main_model"] & result["after_anchor_count"].gt(0), "FAIL", "PASS"
    )
    return result


def build_exclusions_and_flow(
    metadata: pd.DataFrame,
    master: pd.DataFrame,
    ecg_index: pd.DataFrame,
    labs_index: pd.DataFrame,
    cxr_index: pd.DataFrame,
    anchor: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = metadata[["subject_id", "hadm_id", "hospital_expire_flag"]].copy()
    base.insert(0, "sample_id", base["hadm_id"].map(lambda x: f"SMIMIC-{int(x)}"))
    base = base.merge(master[["hadm_id", "split"]], on="hadm_id", how="left", validate="one_to_one")
    ecg_set, cxr_set = set(ecg_index["hadm_id"]), set(cxr_index["hadm_id"])
    lab_set = set(labs_index["hadm_id"])
    anchor_fields = anchor[["hadm_id", "complete_inputs", "analysis_anchor", "dischtime"]]
    base = base.merge(anchor_fields, on="hadm_id", how="left", validate="one_to_one")
    base["split_unassigned"] = base["split"].isna()
    base["label_invalid"] = base["hospital_expire_flag"].isna() | ~base["hospital_expire_flag"].isin([0, 1])
    base["association_anomaly"] = base["subject_id"].isna() | base["hadm_id"].isna()
    base["cxr_window_missing"] = ~base["hadm_id"].isin(cxr_set)
    base["ecg_window_missing"] = ~base["hadm_id"].isin(ecg_set)
    base["labs_window_missing"] = ~base["hadm_id"].isin(lab_set)
    base["corrupt_input"] = False
    base["quality_failure"] = False
    base["anchor_not_before_discharge"] = (
        base["analysis_anchor"].notna()
        & base["dischtime"].notna()
        & base["analysis_anchor"].ge(base["dischtime"])
    )
    reason_columns = [
        ("split_unassigned", "OFFICIAL_SPLIT_UNASSIGNED"),
        ("label_invalid", "LABEL_INVALID_OR_MISSING"),
        ("association_anomaly", "KEY_ASSOCIATION_ANOMALY"),
        ("cxr_window_missing", "CXR_24_72H_MISSING"),
        ("ecg_window_missing", "ECG_0_24H_MISSING"),
        ("labs_window_missing", "LABS_0_24H_MISSING"),
        ("anchor_not_before_discharge", "ANCHOR_AT_OR_AFTER_DISCHARGE"),
        ("corrupt_input", "CORRUPT_INPUT"),
        ("quality_failure", "QUALITY_FAILURE"),
    ]
    base["exclusion_reasons"] = base.apply(
        lambda row: ";".join(label for column, label in reason_columns if bool(row[column])), axis=1
    )
    base["included"] = base["exclusion_reasons"].eq("")
    base["primary_exclusion_reason"] = ""
    for column, label in reason_columns:
        mask = base["primary_exclusion_reason"].eq("") & base[column]
        base.loc[mask, "primary_exclusion_reason"] = label

    flow_rows = []
    remaining = pd.Series(True, index=base.index)
    flow_rows.append(
        {
            "flow_order": 0, "stage": "original_paired_cohort", "entered_count": len(base),
            "excluded_at_stage": 0, "remaining_count": len(base),
            "criterion": "Official Symile-MIMIC paired metadata rows"
        }
    )
    for order, (column, label) in enumerate(reason_columns, start=1):
        entered = int(remaining.sum())
        excluded = int((remaining & base[column]).sum())
        remaining &= ~base[column]
        flow_rows.append(
            {
                "flow_order": order,
                "stage": label.lower(),
                "entered_count": entered,
                "excluded_at_stage": excluded,
                "remaining_count": int(remaining.sum()),
                "criterion": label,
            }
        )
    flow_rows.append(
        {
            "flow_order": len(reason_columns) + 1,
            "stage": "final_frozen_cohort",
            "entered_count": int(remaining.sum()),
            "excluded_at_stage": 0,
            "remaining_count": int(remaining.sum()),
            "criterion": "All inclusion and quality rules passed",
        }
    )
    flow = pd.DataFrame(flow_rows)
    if int(base["included"].sum()) != int(remaining.sum()):
        raise AssertionError("Exclusion flags and sequential flow do not close")
    if len(base) - int(flow.iloc[-1]["remaining_count"]) != int(flow["excluded_at_stage"].sum()):
        raise AssertionError("Cohort flow arithmetic does not close")
    return base, flow


def build_cohort_index(
    master: pd.DataFrame,
    exclusion: pd.DataFrame,
    ecg_index: pd.DataFrame,
    labs_index: pd.DataFrame,
    cxr_index: pd.DataFrame,
    anchor: pd.DataFrame,
) -> pd.DataFrame:
    included = exclusion.loc[exclusion["included"], ["hadm_id"]]
    cohort = master.merge(included, on="hadm_id", how="inner", validate="one_to_one")
    cohort = cohort.drop(
        columns=[column for column in cohort.columns if column.endswith("_cxr") or column.endswith("_ecg")],
        errors="ignore",
    )
    cohort = cohort.merge(
        cxr_index[
            ["hadm_id", "cxr_dicom_id", "cxr_study_id", "cxr_path", "cxr_time",
             "hours_from_admit", "view_position", "selection_changed_from_raw_earliest"]
        ].rename(columns={"hours_from_admit": "cxr_hours_from_admit"}),
        on="hadm_id", validate="one_to_one"
    )
    cohort = cohort.merge(
        ecg_index[
            ["hadm_id", "ecg_study_id", "ecg_path", "ecg_time", "hours_from_admit",
             "hea_exists", "dat_exists"]
        ].rename(columns={"hours_from_admit": "ecg_hours_from_admit"}),
        on="hadm_id", validate="one_to_one"
    )
    lab_summary = labs_index.groupby("hadm_id").agg(
        labs_feature_count=("itemid", "nunique"),
        labs_first_time=("charttime", "min"),
        labs_completion_time=("charttime", "max"),
        labs_unit_non_null_count=("valueuom", lambda values: int(values.notna().sum())),
    ).reset_index()
    cohort = cohort.merge(lab_summary, on="hadm_id", validate="one_to_one")
    cohort = cohort.merge(
        anchor[["hadm_id", "analysis_anchor", "anchor_source_modality", "comparison_anchor"]],
        on="hadm_id", validate="one_to_one"
    )
    cohort["labs_index_path"] = "02_cohort/labs_time_index.parquet"
    cohort["cxr_quality_pass"] = cohort["view_position"].isin(["AP", "PA"])
    cohort["ecg_file_pair_pass"] = cohort["hea_exists"] & cohort["dat_exists"]
    cohort["labs_quality_pass"] = cohort["labs_feature_count"].between(1, 50)
    cohort["temporal_quality_pass"] = (
        cohort["ecg_hours_from_admit"].between(0, 24)
        & cohort["cxr_hours_from_admit"].gt(24)
        & cohort["cxr_hours_from_admit"].le(72)
        & cohort["analysis_anchor"].lt(pd.to_datetime(cohort["dischtime"]))
    )
    cohort["cohort_version"] = "v1"
    cohort = cohort.sort_values(["split", "subject_id", "hadm_id"], kind="stable").reset_index(drop=True)
    required = [
        "sample_id", "subject_id", "hadm_id", "split", "hospital_expire_flag",
        "cxr_path", "ecg_path", "analysis_anchor"
    ]
    if cohort[required].isna().any().any() or cohort["hadm_id"].duplicated().any():
        raise AssertionError("Frozen cohort has missing or duplicate core fields")
    if not (
        cohort["cxr_quality_pass"]
        & cohort["ecg_file_pair_pass"]
        & cohort["labs_quality_pass"]
        & cohort["temporal_quality_pass"]
    ).all():
        raise AssertionError("Frozen cohort contains a failed quality flag")
    patient_split_counts = cohort.groupby("subject_id")["split"].nunique()
    if patient_split_counts.gt(1).any():
        raise AssertionError("Frozen cohort has cross-split patient leakage")
    return cohort


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--master-index", type=Path, required=True)
    parser.add_argument("--selection-log", type=Path, required=True)
    parser.add_argument("--labevents", type=Path, required=True)
    parser.add_argument("--ecg-data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(args.metadata, low_memory=False)
    selection = pd.read_csv(args.selection_log, low_memory=False)
    for field in ("admittime", "dischtime", "deathtime"):
        metadata[field] = pd.to_datetime(metadata[field], errors="coerce")
    selection["record_time"] = pd.to_datetime(selection["record_time"], errors="coerce")
    selection["earliest_window_time"] = pd.to_datetime(selection["earliest_window_time"], errors="coerce")
    master = pd.read_parquet(args.master_index)
    master["admittime"] = pd.to_datetime(master["admittime"], errors="coerce")
    master["dischtime"] = pd.to_datetime(master["dischtime"], errors="coerce")
    lab_itemids = [int(column) for column in metadata.columns if str(column).isdigit()]
    if len(lab_itemids) != 50:
        raise AssertionError(f"Expected 50 official lab itemids, found {len(lab_itemids)}")

    labs_index, lab_time_rows, lab_counters = scan_and_select_labs(
        args.labevents, metadata[["subject_id", "hadm_id", "admittime"]], lab_itemids
    )
    time_log = build_time_normalization_log(metadata, selection, lab_time_rows)
    time_log.to_csv(args.output_dir / "time_normalization_log.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"STEP25_PASS time fields normalized; labs_source_rows={lab_counters['source_rows_scanned']}")

    ecg_index = build_ecg_time_index(selection, args.ecg_data_dir)
    ecg_index.to_csv(args.output_dir / "ecg_time_index.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"STEP26_PASS ecg_rows={len(ecg_index)}")

    labs_path = args.output_dir / "labs_time_index.parquet"
    labs_index.to_parquet(labs_path, index=False)
    labs_roundtrip = pd.read_parquet(labs_path)
    if len(labs_roundtrip) != len(labs_index) or labs_roundtrip.duplicated(["hadm_id", "itemid"]).any():
        raise AssertionError("Labs parquet round-trip or uniqueness failed")
    if not labs_roundtrip["hours_from_admit"].between(0, 24).all():
        raise AssertionError("Labs time-window violation")
    print(f"STEP27_PASS selected_lab_pairs={len(labs_index)} admissions={labs_index['hadm_id'].nunique()}")

    cxr_index = build_cxr_time_index(selection)
    cxr_index.to_csv(args.output_dir / "cxr_time_index.csv", index=False, encoding="utf-8", lineterminator="\n")
    print(f"STEP28_PASS cxr_rows={len(cxr_index)}")

    anchor_definition, anchor = build_anchor_definition(master, ecg_index, labs_index, cxr_index)
    anchor_path = args.output_dir / "anchor_definition.yaml"
    anchor_path.write_text(
        yaml.safe_dump(anchor_definition, allow_unicode=True, sort_keys=False, width=120),
        encoding="utf-8",
    )
    print(f"STEP29_PASS complete_input_anchors={anchor_definition['complete_input_sample_count']}")

    leakage = build_temporal_leakage_report(anchor, ecg_index, labs_index, cxr_index)
    leakage.to_csv(args.output_dir / "temporal_leakage_report.csv", index=False, encoding="utf-8", lineterminator="\n")
    print("STEP30_PASS main-model inputs after anchor=0")

    exclusion, flow = build_exclusions_and_flow(metadata, master, ecg_index, labs_index, cxr_index, anchor)
    exclusion.to_csv(args.output_dir / "exclusion_log.csv", index=False, encoding="utf-8", lineterminator="\n")
    flow.to_csv(args.output_dir / "cohort_flow.csv", index=False, encoding="utf-8", lineterminator="\n")
    final_count = int(exclusion["included"].sum())
    print(f"STEP31_PASS original={len(exclusion)} final={final_count} flow_closed=true")

    cohort = build_cohort_index(master, exclusion, ecg_index, labs_index, cxr_index, anchor)
    if len(cohort) != final_count:
        raise AssertionError("Frozen cohort count differs from cohort flow")
    cohort_path = args.output_dir / "cohort_index_v1.parquet"
    cohort.to_parquet(cohort_path, index=False)
    reloaded = pd.read_parquet(cohort_path)
    if len(reloaded) != final_count or reloaded["hadm_id"].duplicated().any():
        raise AssertionError("Frozen cohort parquet round-trip failed")
    digest = _sha256(cohort_path)
    (args.output_dir / "cohort_index_v1.sha256").write_text(
        f"{digest}  {cohort_path.name}\n", encoding="ascii"
    )
    print(f"STEP32_PASS frozen_rows={len(cohort)} sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only raw-data inventory, not a new training or frozen cohort protocol.

Compare the project's documented windows with descriptive wider windows after
excluding every patient present in the released Symile-MIMIC CSV. All output is
local to this inventory directory; source archives and extracted ECGs are read-only.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from external_validation_feasibility import LAB_ITEMIDS
from validate_external_candidates import signal_quality

SYMDIR = PROJECT / "00_raw_readonly" / "symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0"
MIMIC = Path(__import__('os').environ['TOPIC1_MIMIC_IV_ARCHIVE'])
CXRDIR = Path(__import__('os').environ['TOPIC1_RAW_CXR_ROOT'])
ECGROOT = Path(__import__('os').environ['TOPIC1_RAW_ECG_ROOT'])
# This already-extracted, unprocessed v1.0 source is the same release as the
# F: archive verified in the earlier inventory. Avoid re-extracting 800k ECGs.
WINDOWS = {
    "document_0_24_ecg_labs_24_72_cxr": (24, 72, 24, 24),
    "all_0_24": (0, 24, 24, 24),
    "all_0_48": (0, 48, 48, 48),
    "all_0_72": (0, 72, 72, 72),
    "same_admission_unrestricted": (0, None, None, None),
}


def log(s):
    print(s, flush=True)


def read_table(z, name, **kwargs):
    with z.open("mimic-iv-2.2/hosp/" + name + ".csv.gz") as f:
        with gzip.GzipFile(fileobj=f) as g:
            return pd.read_csv(g, **kwargs)


def count(df):
    return {"admissions": len(df), "patients": int(df.subject_id.nunique()),
            "deaths": int(df.hospital_expire_flag.sum())}


def time_match(adm, records, tcol, idcol):
    joined = adm.merge(records, on="subject_id", how="inner")
    joined = joined[(joined[tcol] >= joined.admittime) &
                    (joined[tcol] < joined.observation_end)].copy()
    multiplicity = joined.groupby(idcol).hadm_id.nunique()
    ambiguous = set(multiplicity[multiplicity > 1].index)
    joined = joined[~joined[idcol].isin(ambiguous)].copy()
    joined[tcol + "_hours"] = (joined[tcol] - joined.admittime).dt.total_seconds() / 3600
    return joined, len(ambiguous)


def cxr_members(paths):
    by_prefix = {}
    for path in sorted(set(paths)):
        prefix = path.split("/")[1]
        by_prefix.setdefault(prefix, []).append(path)
    present = {}
    for prefix, batch in by_prefix.items():
        root = CXRDIR / "files_P10-P12" if prefix in {"p10", "p11", "p12"} else Path(__import__('os').environ['TOPIC1_CXR_PART2_ROOT'])
        with zipfile.ZipFile(root / (prefix + ".zip")) as z:
            for path in batch:
                try:
                    present[path] = z.getinfo(path.removeprefix("files/")).file_size > 0
                except KeyError:
                    present[path] = False
    return present


def wave_quality(ecg):
    paths = ecg.ecg_path.drop_duplicates().tolist()
    quality = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (path, value) in enumerate(zip(paths, pool.map(lambda p: signal_quality(ECGROOT / p), paths)), 1):
            quality[path] = value
            if i % 1000 == 0:
                log(f"ECG {i}/{len(paths)} {dict(Counter(x[0] for x in quality.values()))}")
    pd.DataFrame([{"ecg_path": k, "quality": v[0], "detail": v[1]} for k, v in quality.items()]).to_csv(HERE / "ecg_quality.csv", index=False)
    return quality


def scan_labs(adm):
    """Count collection-time eligibility and known result availability separately.

    Use a recorded hadm_id when present. For null hadm_id only, match by patient
    and in-admission time; discard ambiguous temporal assignments. No unit
    conversion, percentile fit, or lab feature construction is done here.
    """
    keys = adm[["subject_id", "hadm_id", "admittime", "observation_end"]]
    wanted = set(keys.hadm_id)
    subjects = set(keys.subject_id)
    rows_total = 0
    null_ambiguous = 0
    bucket = {limit: {"earliest_chart": {}, "earliest_available": {}, "nonnull_hadm": set(), "null_hadm": set()}
              for limit in (24, 48, 72, None)}
    cols = ["labevent_id", "subject_id", "hadm_id", "itemid", "charttime", "storetime", "valuenum"]

    def update_min(target, values):
        for hadm, timestamp in values.items():
            if hadm not in target or timestamp < target[hadm]:
                target[hadm] = timestamp

    with zipfile.ZipFile(MIMIC) as z:
        with z.open("mimic-iv-2.2/hosp/labevents.csv.gz") as f:
            with gzip.GzipFile(fileobj=f) as g:
                for idx, chunk in enumerate(pd.read_csv(g, usecols=cols, chunksize=1_000_000, low_memory=False), 1):
                    rows_total += len(chunk)
                    chunk = chunk[chunk.subject_id.isin(subjects) & chunk.itemid.isin(LAB_ITEMIDS) & np.isfinite(chunk.valuenum)].copy()
                    if chunk.empty:
                        if idx % 10 == 0: log(f"LABS rows={rows_total} eligible_any={len(bucket[None]['earliest_chart'])}")
                        continue
                    chunk["charttime"] = pd.to_datetime(chunk.charttime)
                    chunk["storetime"] = pd.to_datetime(chunk.storetime)
                    direct = chunk[chunk.hadm_id.isin(wanted)].merge(keys, on=["subject_id", "hadm_id"], how="inner")
                    direct["null_hadm_matched"] = False
                    unassigned = chunk[chunk.hadm_id.isna()].drop(columns="hadm_id").merge(keys, on="subject_id", how="inner")
                    unassigned = unassigned[(unassigned.charttime >= unassigned.admittime) & (unassigned.charttime < unassigned.observation_end)]
                    duplicated = unassigned.labevent_id.duplicated(keep=False)
                    null_ambiguous += int(unassigned.loc[duplicated, "labevent_id"].nunique())
                    unassigned = unassigned[~duplicated].copy()
                    unassigned["null_hadm_matched"] = True
                    matched = pd.concat([direct, unassigned], ignore_index=True)
                    matched = matched[(matched.charttime >= matched.admittime) & (matched.charttime < matched.observation_end)].copy()
                    if matched.empty:
                        continue
                    matched["hours"] = (matched.charttime - matched.admittime).dt.total_seconds() / 3600
                    matched["available_time"] = matched[["charttime", "storetime"]].max(axis=1)
                    for limit, output in bucket.items():
                        part = matched if limit is None else matched[matched.hours <= limit]
                        update_min(output["earliest_chart"], part.groupby("hadm_id").charttime.min())
                        output["nonnull_hadm"].update(part.loc[~part.null_hadm_matched, "hadm_id"].astype(int))
                        output["null_hadm"].update(part.loc[part.null_hadm_matched, "hadm_id"].astype(int))
                        available = part[part.storetime.notna() & (part.available_time < part.observation_end)]
                        update_min(output["earliest_available"], available.groupby("hadm_id").available_time.min())
                    if idx % 10 == 0:
                        log(f"LABS rows={rows_total} eligible_any={len(bucket[None]['earliest_chart'])}")
    records = []
    for limit, output in bucket.items():
        for hadm, earliest in output["earliest_chart"].items():
            records.append({"hadm_id": int(hadm), "collection_window_hours": str(limit),
                            "first_lab_charttime": earliest,
                            "first_lab_available_time": output["earliest_available"].get(hadm, pd.NaT),
                            "has_explicit_hadm_lab": hadm in output["nonnull_hadm"],
                            "has_null_hadm_temporal_lab": hadm in output["null_hadm"]})
    result = pd.DataFrame(records)
    result.to_csv(HERE / "lab_availability_by_window.csv", index=False)
    log(f"LABS_COMPLETE scanned={rows_total} candidates={len(bucket[None]['earliest_chart'])}")
    return result, {"total_labevents_rows_scanned": rows_total, "ambiguous_null_hadm_lab_events_excluded": null_ambiguous}


def decode_samples(candidates):
    paths = candidates.cxr_path.drop_duplicates().sort_values()
    chosen = paths.sample(min(100, len(paths)), random_state=20260916).tolist()
    strict_path = HERE / "candidates_document_0_24_ecg_labs_24_72_cxr.csv"
    if strict_path.exists():
        strict = pd.read_csv(strict_path)
        chosen = sorted(set(chosen) | set(strict.cxr_path))
    by_prefix = {}
    for path in chosen:
        by_prefix.setdefault(path.split("/")[1], []).append(path)
    results = []
    for prefix, batch in by_prefix.items():
        root = CXRDIR / "files_P10-P12" if prefix in {"p10", "p11", "p12"} else Path(__import__('os').environ['TOPIC1_CXR_PART2_ROOT'])
        with zipfile.ZipFile(root / (prefix + ".zip")) as z:
            for path in batch:
                try:
                    with Image.open(io.BytesIO(z.read(path.removeprefix("files/")))) as im:
                        im.load()
                        results.append({"cxr_path": path, "success": True, "width": im.width, "height": im.height})
                except Exception as exc:
                    results.append({"cxr_path": path, "success": False, "error": str(exc)})
    pd.DataFrame(results).to_csv(HERE / "cxr_decode_sample.csv", index=False)
    return {"selected_images": len(results), "decoded": sum(x["success"] for x in results),
            "scope": "100 fixed-seed sample images from broad candidates plus all documented-window candidates; not a full image decode"}


def main():
    started = time.time()
    sym = pd.read_csv(SYMDIR / "symile_mimic_data.csv", low_memory=False)
    subjects = set(sym.subject_id)
    list_hash = hashlib.sha256((ECGROOT / "record_list.csv").read_bytes()).hexdigest()
    if list_hash != "b6f113023e955406e924a9ce10c1108f3bf8080e14cfe2f3ba3a2e858ebb621b":
        raise RuntimeError("ECG record list differs from the previously verified raw v1.0 release")
    with zipfile.ZipFile(MIMIC) as z:
        adm = read_table(z, "admissions", usecols=["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"])
    raw_adm_count = len(adm)
    adm = adm[~adm.subject_id.isin(subjects) & adm.hospital_expire_flag.isin([0, 1])].copy()
    for column in ["admittime", "dischtime", "deathtime"]:
        adm[column] = pd.to_datetime(adm[column])
    adm["observation_end"] = adm[["dischtime", "deathtime"]].min(axis=1)
    adm = adm[adm.admittime < adm.observation_end].copy()
    log(f"ADMISSIONS excluded_symile_patients={len(subjects)} remaining={len(adm)}")

    cxr = pd.read_csv(CXRDIR / "mimic-cxr-2.0.0-metadata.csv.gz", low_memory=False)
    cxr = cxr[cxr.ViewPosition.isin(["AP", "PA"]) & ~cxr.subject_id.isin(subjects)].copy()
    timestamp = cxr.StudyDate.astype("int64").astype(str) + " " + cxr.StudyTime.astype("int64").astype(str).str.zfill(6)
    cxr["cxr_time"] = pd.to_datetime(timestamp, format="%Y%m%d %H%M%S")
    cxr["cxr_path"] = "files/p" + cxr.subject_id.astype(str).str[:2] + "/p" + cxr.subject_id.astype(str) + "/s" + cxr.study_id.astype(str) + "/" + cxr.dicom_id + ".jpg"
    cxr = cxr.rename(columns={"study_id": "cxr_study_id", "dicom_id": "cxr_dicom_id", "ViewPosition": "cxr_view"})
    cxr, cxr_ambiguous = time_match(adm, cxr[["subject_id", "cxr_study_id", "cxr_dicom_id", "cxr_view", "cxr_time", "cxr_path"]], "cxr_time", "cxr_dicom_id")
    log(f"CXR_IN_ADMISSION records={len(cxr)} admissions={cxr.hadm_id.nunique()}")

    ecg = pd.read_csv(ECGROOT / "record_list.csv", low_memory=False).rename(columns={"study_id": "ecg_study_id", "path": "ecg_path"})
    ecg["ecg_time"] = pd.to_datetime(ecg.ecg_time)
    ecg, ecg_ambiguous = time_match(adm[adm.hadm_id.isin(cxr.hadm_id)], ecg[["subject_id", "ecg_study_id", "ecg_time", "ecg_path"]], "ecg_time", "ecg_study_id")
    common = set(ecg.hadm_id)
    cxr = cxr[cxr.hadm_id.isin(common)].copy()
    candidate_adm = adm[adm.hadm_id.isin(common)].copy()
    cxr.to_csv(HERE / "cxr_in_admission_records.csv", index=False)
    ecg.to_csv(HERE / "ecg_in_admission_records.csv", index=False)
    log(f"CXR_ECG_IN_ADMISSION admissions={len(candidate_adm)} unique_ecg={ecg.ecg_path.nunique()}")
    presence = cxr_members(cxr.cxr_path)
    cxr["cxr_member_present"] = cxr.cxr_path.map(presence)
    with ThreadPoolExecutor(max_workers=2) as pool:
        waves_future = pool.submit(wave_quality, ecg)
        labs_future = pool.submit(scan_labs, candidate_adm)
        quality = waves_future.result()
        labs, lab_scan_stats = labs_future.result()
    ecg["ecg_quality"] = ecg.ecg_path.map(lambda p: quality[p][0])

    summaries = {}
    distributions = {}
    for name, (cstart, cend, eend, lend) in WINDOWS.items():
        c = cxr[(cxr.cxr_time_hours >= cstart) & cxr.cxr_member_present].copy()
        if cend is not None:
            c = c[c.cxr_time_hours <= cend]
        e = ecg.copy()
        if eend is not None:
            e = e[e.ecg_time_hours <= eend]
        firstc = c.sort_values(["hadm_id", "cxr_time", "cxr_dicom_id"]).drop_duplicates("hadm_id")
        l = labs[labs.collection_window_hours.eq(str(lend))].copy()
        metadata_hadm = set(firstc.hadm_id) & set(e.hadm_id) & set(l.hadm_id)
        metadata = candidate_adm[candidate_adm.hadm_id.isin(metadata_hadm)]
        firste = e[e.ecg_quality.eq("valid")].sort_values(["hadm_id", "ecg_time", "ecg_study_id"]).drop_duplicates("hadm_id")
        out = firstc.merge(firste[["hadm_id", "ecg_study_id", "ecg_path", "ecg_time", "ecg_time_hours"]], on="hadm_id", how="inner")
        out = out.merge(l, on="hadm_id", how="inner")
        quality_count = count(out)
        out = out[out.first_lab_available_time.notna()].copy()
        # One qualifying lab suffices for this feasibility inventory. Full
        # earliest-per-item 50-lab selection is intentionally not frozen here.
        out["minimum_three_modal_anchor"] = out[["cxr_time", "ecg_time", "first_lab_available_time"]].max(axis=1)
        out = out[out.minimum_three_modal_anchor < out.observation_end].copy()
        out["anchor_hours"] = (out.minimum_three_modal_anchor - out.admittime).dt.total_seconds() / 3600
        out["first_lab_chart_hours"] = (out.first_lab_charttime - out.admittime).dt.total_seconds() / 3600
        out["first_lab_available_hours"] = (out.first_lab_available_time - out.admittime).dt.total_seconds() / 3600
        overlap = {col: len(set(out[col]) & set(sym[col])) for col in ["subject_id", "hadm_id", "cxr_study_id", "cxr_dicom_id", "cxr_path", "ecg_study_id", "ecg_path"]}
        assert not any(overlap.values()), overlap
        assert out.hadm_id.is_unique
        out.to_csv(HERE / ("candidates_" + name + ".csv"), index=False)
        summaries[name] = {"metadata_triples_with_cxr_file": count(metadata),
                           "after_ecg_quality": quality_count,
                           "with_known_lab_availability_before_exit": count(out),
                           "symile_overlap": overlap,
                           "only_null_hadm_lab_support": int((~out.has_explicit_hadm_lab).sum()),
                           "minimum_anchor_within_24h": int((out.anchor_hours <= 24).sum()),
                           "minimum_anchor_within_48h": int((out.anchor_hours <= 48).sum()),
                           "minimum_anchor_within_72h": int((out.anchor_hours <= 72).sum())}
        distributions[name] = {column: {str(k): float(v) for k, v in out[column].quantile([0, .25, .5, .75, .9, 1]).items()}
                               for column in ["cxr_time_hours", "ecg_time_hours", "first_lab_chart_hours", "first_lab_available_hours", "anchor_hours"]}
        log(f"WINDOW {name} {summaries[name]}")

    # Windows are overlapping views of the same data, not separate datasets.
    broad = pd.read_csv(HERE / "candidates_same_admission_unrestricted.csv")
    decode = decode_samples(broad)
    bins = pd.cut(broad.anchor_hours, [0, 24, 48, 72, 168, np.inf], labels=["0-24", ">24-48", ">48-72", ">72-168", ">168"], include_lowest=True)
    time_buckets = {str(k): int(v) for k, v in bins.value_counts(sort=False).items()}
    result = {
        "status": "descriptive_inventory_not_frozen_validation_dataset",
        "sources": {"mimic_archive": str(MIMIC), "cxr_metadata_and_p10_p12": str(CXRDIR), "cxr_p13_p19": __import__('os').environ['TOPIC1_CXR_PART2_ROOT'],
                    "ecg_raw_extracted_copy": str(ECGROOT), "ecg_archive": __import__('os').environ['TOPIC1_ECG_ARCHIVE'],
                    "ecg_record_list_sha256": list_hash,
                    "ecg_archive_equivalence_basis": "prior full-archive SHA256 verification; no rehash in this inventory",
                    "wfdb_version": wfdb.__version__},
        "rules": {"exclude": "all official Symile subjects, across all splits and admissions",
                  "same_admission": "admittime <= collection time < min(dischtime, deathtime if present)",
                  "cxr": "AP/PA; no CheXpert-label requirement because the project outcome is mortality; earliest available in each window",
                  "ecg": "earliest WFDB-readable finite non-all-zero 5000x12 500Hz waveform in each window",
                  "labs": "at least one finite numeric value among the 50 official itemids; explicit hadm_id match or unambiguous null-hadm temporal match",
                  "lab_availability": "at least one selected-window result has known storetime; max(charttime,storetime) precedes exit/death",
                  "document_cxr_lower_boundary": "24 hours inclusive as written in Topic_02_02; official code uses strictly >24",
                  "anchor": "max(earliest selected CXR time, earliest valid ECG time, earliest known available qualifying lab); minimal feasibility anchor only",
                  "not_done": ["full decoding of every CXR", "unit cleaning of all 50 labs", "final per-item lab selection and research anchor", "preprocessing or model inference"]},
        "raw_admissions": raw_adm_count, "excluded_symile_subjects": len(subjects),
        "non_symile_admissions_with_valid_exit": len(adm),
        "non_symile_cxr_ecg_same_admission_metadata": count(candidate_adm),
        "ambiguous_cxr_records_excluded": cxr_ambiguous, "ambiguous_ecg_records_excluded": ecg_ambiguous,
        "cxr_unique_paths_checked": len(presence), "cxr_missing_or_empty": sum(not v for v in presence.values()),
        "ecg_records_checked": len(quality), "ecg_quality_counts": dict(Counter(x[0] for x in quality.values())),
        "lab_scan": lab_scan_stats, "windows": summaries,
        "earliest_available_triple_time_buckets": time_buckets, "time_quantiles_hours": distributions,
        "cxr_decode": decode, "elapsed_seconds": round(time.time() - started, 2),
    }
    (HERE / "inventory_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log("COMPLETE " + str(HERE / "inventory_summary.json"))


if __name__ == "__main__":
    main()

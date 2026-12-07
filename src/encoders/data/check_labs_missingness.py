"""Generate the step-15 raw Labs missingness and extreme-value audit."""

from __future__ import annotations

import argparse
import ast
import csv
from pathlib import Path
from typing import Any

import pandas as pd


RELEASE_DIR = (
    "symile-mimic-a-multimodal-clinical-dataset-of-chest-x-rays-"
    "electrocardiograms-and-blood-labs-from-mimic-iv-1.0.0"
)


def read_labs_dictionary(constants_path: Path) -> dict[str, str]:
    tree = ast.parse(constants_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "LABS"
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, dict):
                break
            return {str(key): str(name) for key, name in value.items()}
    raise RuntimeError("LABS dictionary was not found in constants.py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    release_root = args.raw_root.resolve() / RELEASE_DIR
    labs = read_labs_dictionary(release_root / "code" / "constants.py")
    if len(labs) != 50:
        raise RuntimeError(f"expected 50 Labs features, found {len(labs)}")

    feature_ids = list(labs)
    frame = pd.read_csv(
        release_root / "symile_mimic_data.csv",
        usecols=feature_ids + ["labs_all_nan"],
        low_memory=False,
    )
    total_rows = len(frame)
    computed_modality_missing = frame[feature_ids].isna().all(axis=1)
    declared_modality_missing = frame["labs_all_nan"].astype(bool)
    if not computed_modality_missing.equals(declared_modality_missing):
        raise RuntimeError("computed all-Labs-missing rows disagree with labs_all_nan")

    rows: list[dict[str, Any]] = []
    for order, (itemid, name) in enumerate(labs.items(), start=1):
        series = frame[itemid]
        non_missing = series.dropna()
        dtype_anomaly = not pd.api.types.is_numeric_dtype(series.dtype)
        unique_non_missing = int(non_missing.nunique(dropna=True))
        constant_column = unique_non_missing <= 1
        if non_missing.empty:
            minimum = q1 = q3 = maximum = lower = upper = None
            extreme_count = 0
            extreme_rate = None
        else:
            minimum = float(non_missing.min())
            q1 = float(non_missing.quantile(0.25))
            q3 = float(non_missing.quantile(0.75))
            maximum = float(non_missing.max())
            iqr = q3 - q1
            lower = q1 - 3.0 * iqr
            upper = q3 + 3.0 * iqr
            extreme_count = int(((non_missing < lower) | (non_missing > upper)).sum())
            extreme_rate = extreme_count / len(non_missing)
        missing_count = int(series.isna().sum())
        rows.append(
            {
                "record_type": "feature",
                "feature_order": order,
                "itemid": itemid,
                "feature_name": name,
                "dtype_observed": str(series.dtype),
                "row_count": total_rows,
                "non_missing_count": len(non_missing),
                "missing_count": missing_count,
                "missing_rate": missing_count / total_rows,
                "unique_non_missing": unique_non_missing,
                "constant_column": int(constant_column),
                "dtype_anomaly": int(dtype_anomaly),
                "min": minimum,
                "q1": q1,
                "q3": q3,
                "max": maximum,
                "extreme_rule": "outside Q1-3*IQR or Q3+3*IQR; audit only",
                "extreme_lower_bound": lower,
                "extreme_upper_bound": upper,
                "extreme_count": extreme_count,
                "extreme_rate_among_observed": extreme_rate,
                "all_missing_row_count": "",
                "all_missing_row_rate": "",
            }
        )

    all_missing_count = int(computed_modality_missing.sum())
    rows.append(
        {
            "record_type": "modality",
            "feature_order": "",
            "itemid": "__LABS_MODALITY__",
            "feature_name": "All 50 Labs missing in the same admission",
            "dtype_observed": "bool",
            "row_count": total_rows,
            "non_missing_count": total_rows - all_missing_count,
            "missing_count": all_missing_count,
            "missing_rate": all_missing_count / total_rows,
            "unique_non_missing": "",
            "constant_column": "",
            "dtype_anomaly": 0,
            "min": "",
            "q1": "",
            "q3": "",
            "max": "",
            "extreme_rule": "not applicable",
            "extreme_lower_bound": "",
            "extreme_upper_bound": "",
            "extreme_count": "",
            "extreme_rate_among_observed": "",
            "all_missing_row_count": all_missing_count,
            "all_missing_row_rate": all_missing_count / total_rows,
        }
    )

    fieldnames = tuple(rows[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"LAB_FEATURE_ROWS={len(labs)}")
    print(f"COHORT_ROWS={total_rows}")
    print(f"ALL_LABS_MISSING_ROWS={all_missing_count}")
    print(f"CONSTANT_COLUMNS={sum(int(row['constant_column']) for row in rows[:-1])}")
    print(f"DTYPE_ANOMALIES={sum(int(row['dtype_anomaly']) for row in rows[:-1])}")
    print(f"FEATURES_WITH_EXTREMES={sum(int(row['extreme_count']) > 0 for row in rows[:-1])}")


if __name__ == "__main__":
    main()

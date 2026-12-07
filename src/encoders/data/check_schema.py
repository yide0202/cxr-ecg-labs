"""Create the complete step-12 CSV/Parquet schema audit workbook."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


UNIQUE_CAP = 100_000
CHUNK_ROWS = 200_000


def semantic_role(column: str) -> str:
    lower = column.lower()
    if lower == "subject_id":
        return "patient_key"
    if lower == "hadm_id" or lower == "label_hadm_id":
        return "admission_key"
    if lower == "hospital_expire_flag":
        return "primary_mortality_label"
    if lower == "label":
        return "symile_retrieval_label"
    if lower == "split":
        return "split"
    if "path" in lower or lower.endswith("file_name"):
        return "path_or_file_reference"
    return "feature_or_metadata"


def split_role(path: Path) -> str:
    name = path.name.lower()
    return {
        "train.csv": "train",
        "val.csv": "validation",
        "val_retrieval.csv": "validation_retrieval",
        "test.csv": "test_retrieval",
        "symile_mimic_data.csv": "full_cohort_before_split",
        "labevents.csv.gz": "raw_unsplit",
    }.get(name, "not_encoded")


@dataclass
class ColumnState:
    name: str
    position: int
    row_count: int = 0
    null_count: int = 0
    dtypes: set[str] = field(default_factory=set)
    unique_values: set[Any] = field(default_factory=set)
    unique_truncated: bool = False
    samples: list[str] = field(default_factory=list)

    def update(self, series: pd.Series) -> None:
        self.row_count += len(series)
        self.null_count += int(series.isna().sum())
        self.dtypes.add(str(series.dtype))
        non_null = series.dropna()
        if len(self.samples) < 10:
            for value in non_null.unique():
                rendered = str(value)
                if rendered not in self.samples:
                    self.samples.append(rendered)
                if len(self.samples) == 10:
                    break
        if not self.unique_truncated:
            for value in non_null.unique():
                normalized = value.item() if hasattr(value, "item") else value
                self.unique_values.add(normalized)
                if len(self.unique_values) > UNIQUE_CAP:
                    self.unique_truncated = True
                    self.unique_values.clear()
                    break


def discover_tables(raw_root: Path) -> list[Path]:
    tables = [
        path
        for path in raw_root.rglob("*")
        if path.is_file()
        and (path.name.lower().endswith(".csv") or path.name.lower().endswith(".csv.gz"))
    ]
    tables.extend(
        path for path in raw_root.rglob("*.parquet") if path.is_file()
    )
    return sorted(set(tables), key=lambda path: path.relative_to(raw_root).as_posix())


def chunks_for(path: Path):
    if path.suffix.lower() == ".parquet":
        yield pd.read_parquet(path)
        return
    yield from pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False)


def audit_table(path: Path, raw_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    relative_path = path.relative_to(raw_root).as_posix()
    states: dict[str, ColumnState] | None = None
    row_count = 0
    labevent_id_strictly_increasing = True
    previous_labevent_id: int | None = None

    for chunk_index, chunk in enumerate(chunks_for(path), start=1):
        if states is None:
            states = {
                name: ColumnState(name=name, position=position + 1)
                for position, name in enumerate(chunk.columns)
            }
        elif list(chunk.columns) != list(states):
            raise RuntimeError(f"column drift detected in {relative_path}")

        for name, state in states.items():
            state.update(chunk[name])

        if "labevent_id" in chunk.columns:
            values = pd.to_numeric(chunk["labevent_id"], errors="coerce")
            if values.isna().any():
                labevent_id_strictly_increasing = False
            else:
                integers = values.astype("int64")
                if previous_labevent_id is not None and int(integers.iloc[0]) <= previous_labevent_id:
                    labevent_id_strictly_increasing = False
                if not bool((integers.diff().dropna() > 0).all()):
                    labevent_id_strictly_increasing = False
                previous_labevent_id = int(integers.iloc[-1])

        row_count += len(chunk)
        if path.name.lower() == "labevents.csv.gz" and (
            row_count % 10_000_000 < len(chunk)
        ):
            print(f"LABEVENTS_ROWS_SCANNED={row_count}", flush=True)

    if states is None:
        header = pd.read_csv(path, nrows=0) if path.suffix.lower() != ".parquet" else pd.read_parquet(path)
        states = {
            name: ColumnState(name=name, position=position + 1)
            for position, name in enumerate(header.columns)
        }

    column_rows: list[dict[str, Any]] = []
    primary_candidates: list[str] = []
    for state in states.values():
        non_null_count = state.row_count - state.null_count
        unique_exact = not state.unique_truncated
        unique_count: int | None = len(state.unique_values) if unique_exact else None
        unique_lower_bound = (
            len(state.unique_values) if unique_exact else UNIQUE_CAP + 1
        )
        if state.name == "labevent_id" and labevent_id_strictly_increasing:
            unique_exact = True
            unique_count = row_count
            unique_lower_bound = row_count
        primary_candidate = bool(
            row_count > 0
            and state.null_count == 0
            and unique_exact
            and unique_count == row_count
        )
        if primary_candidate:
            primary_candidates.append(state.name)
        column_rows.append(
            {
                "table_path": relative_path,
                "column_position": state.position,
                "column_name": state.name,
                "dtype_observed": " | ".join(sorted(state.dtypes)),
                "row_count": state.row_count,
                "non_null_count": non_null_count,
                "null_count": state.null_count,
                "null_rate": state.null_count / state.row_count if state.row_count else None,
                "unique_count": unique_count,
                "unique_count_is_exact": unique_exact,
                "unique_count_lower_bound": unique_lower_bound,
                "unique_values_sample": json.dumps(state.samples, ensure_ascii=False),
                "primary_key_candidate": primary_candidate,
                "semantic_role": semantic_role(state.name),
            }
        )

    table_row = {
        "table_path": relative_path,
        "format": ".csv.gz" if path.name.lower().endswith(".csv.gz") else path.suffix.lower(),
        "row_count": row_count,
        "column_count": len(states),
        "split_role": split_role(path),
        "primary_key_candidates": ", ".join(primary_candidates),
        "scan_mode": "full table; chunked" if path.name.lower().endswith(".csv.gz") else "full table",
    }
    print(f"TABLE_AUDITED={relative_path} ROWS={row_count} COLUMNS={len(states)}", flush=True)
    return table_row, column_rows


def field_locations(table_rows: list[dict[str, Any]], column_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_column: dict[str, list[str]] = {}
    for row in column_rows:
        by_column.setdefault(row["column_name"], []).append(row["table_path"])
    split_tables = [
        row["table_path"]
        for row in table_rows
        if row["split_role"] in {"train", "validation", "validation_retrieval", "test_retrieval"}
    ]
    path_rows = [
        row
        for row in column_rows
        if row["semantic_role"] == "path_or_file_reference"
    ]
    return [
        {
            "concept": "subject_id",
            "located": bool(by_column.get("subject_id")),
            "column_or_source": "subject_id",
            "locations": "\n".join(by_column.get("subject_id", [])),
            "notes": "patient identifier",
        },
        {
            "concept": "hadm_id",
            "located": bool(by_column.get("hadm_id")),
            "column_or_source": "hadm_id",
            "locations": "\n".join(by_column.get("hadm_id", [])),
            "notes": "hospital-admission identifier",
        },
        {
            "concept": "primary label",
            "located": bool(by_column.get("hospital_expire_flag")),
            "column_or_source": "hospital_expire_flag",
            "locations": "\n".join(by_column.get("hospital_expire_flag", [])),
            "notes": "in-hospital mortality target; retrieval label is a different field",
        },
        {
            "concept": "split",
            "located": bool(split_tables),
            "column_or_source": "encoded by train/val/val_retrieval/test filenames",
            "locations": "\n".join(split_tables),
            "notes": "no literal split column is present",
        },
        {
            "concept": "path fields",
            "located": bool(path_rows),
            "column_or_source": ", ".join(sorted({row["column_name"] for row in path_rows})),
            "locations": "\n".join(sorted({row["table_path"] for row in path_rows})),
            "notes": "CXR and ECG file references",
        },
    ]


def write_workbook(
    output: Path,
    table_rows: list[dict[str, Any]],
    column_rows: list[dict[str, Any]],
) -> None:
    locations = field_locations(table_rows, column_rows)
    methods = [
        {
            "item": "coverage",
            "value": "Every discovered CSV, CSV.GZ, and Parquet file under 00_raw_readonly was fully scanned.",
        },
        {
            "item": "null counts",
            "value": "Exact full-table counts; pandas default NA parsing.",
        },
        {
            "item": "unique counts",
            "value": "Exact through 100,000 distinct non-null values; high-cardinality columns report a lower bound of 100,001. Strictly increasing labevent_id is counted exactly.",
        },
        {
            "item": "primary key candidate",
            "value": "Single column, zero nulls, and exact unique count equal to row count.",
        },
        {
            "item": "chunk size",
            "value": str(CHUNK_ROWS),
        },
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame(table_rows).to_excel(writer, sheet_name="table_summary", index=False)
        pd.DataFrame(column_rows).to_excel(writer, sheet_name="column_audit", index=False)
        pd.DataFrame(locations).to_excel(writer, sheet_name="field_locations", index=False)
        pd.DataFrame(methods).to_excel(writer, sheet_name="methodology", index=False)
        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            for column_cells in worksheet.columns:
                letter = column_cells[0].column_letter
                max_length = max(
                    len(str(cell.value)) if cell.value is not None else 0
                    for cell in column_cells[:200]
                )
                worksheet.column_dimensions[letter].width = min(max(max_length + 2, 12), 60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw_root = args.raw_root.resolve()
    tables = discover_tables(raw_root)
    table_rows: list[dict[str, Any]] = []
    column_rows: list[dict[str, Any]] = []
    for path in tables:
        table_row, columns = audit_table(path, raw_root)
        table_rows.append(table_row)
        column_rows.extend(columns)
    write_workbook(args.output.resolve(), table_rows, column_rows)
    print(f"SCHEMA_TABLE_COUNT={len(table_rows)}")
    print(f"SCHEMA_COLUMN_RECORD_COUNT={len(column_rows)}")


if __name__ == "__main__":
    main()

"""Generate the step-9 recursive inventory for acquired raw files."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path


def full_extension(path: Path) -> str:
    name = path.name.lower()
    for extension in (".tar.gz", ".csv.gz"):
        if name.endswith(extension):
            return extension
    return path.suffix.lower()


def modality_for(relative_path: str) -> str:
    path = relative_path.lower().replace("\\", "/")
    name = Path(path).name
    if name == "labevents.csv.gz" or "labs_" in name or name == "labs_means.json":
        return "labs"
    if name == "mimic-iv-ecg-1.0.tar.gz" or name.startswith("ecg_"):
        return "ecg"
    if name.startswith("cxr_"):
        return "cxr"
    if name.startswith("hadm_id_") or name.startswith("label"):
        return "linkage_label"
    if name in {
        "symile_mimic_data.csv",
        "train.csv",
        "val.csv",
        "val_retrieval.csv",
        "test.csv",
    }:
        return "multimodal_metadata"
    return "supporting"


def generate(raw_root: Path, output_path: Path) -> int:
    files = sorted(
        (path for path in raw_root.rglob("*") if path.is_file()),
        key=lambda path: path.relative_to(raw_root).as_posix().lower(),
    )
    rows: list[dict[str, str | int]] = []
    for path in files:
        relative_path = path.relative_to(raw_root).as_posix()
        stat = path.stat()
        rows.append(
            {
                "relative_path": relative_path,
                "size_bytes": stat.st_size,
                "extension": full_extension(path),
                "modified_time": datetime.fromtimestamp(stat.st_mtime)
                .astimezone()
                .isoformat(),
                "modality": modality_for(relative_path),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "relative_path",
                "size_bytes",
                "extension",
                "modified_time",
                "modality",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    count = generate(args.raw_root.resolve(), args.output.resolve())
    print(f"INVENTORY_FILE_COUNT={count}")


if __name__ == "__main__":
    main()

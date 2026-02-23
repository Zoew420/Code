"""Utilities for normalizing EHR tables into the workflow CSV schema."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, Iterator, Mapping


REQUIRED_FIELDS = ("timestamp", "label", "value", "unit")


def convert_ehr_file(input_path: Path, output_path: Path) -> Path:
    """Normalize ``input_path`` into ``output_path`` CSV."""

    suffix = input_path.suffix.lower()
    if suffix == ".gz" and input_path.name.lower().endswith(".nii.gz"):
        suffix = ".nii.gz"  # guard for edge cases

    if suffix == ".csv":
        if input_path.resolve() == output_path.resolve():
            return output_path
        output_path.write_text(input_path.read_text(encoding="utf-8"), encoding="utf-8")
        return output_path

    if suffix == ".json":
        rows = _rows_from_json_object(json.loads(input_path.read_text(encoding="utf-8")))
    elif suffix == ".jsonl":
        rows = _rows_from_json_lines(input_path)
    elif suffix == ".tsv":
        rows = _rows_from_delimited(input_path, delimiter="\t")
    elif suffix == ".txt":
        rows = _rows_from_delimited(input_path, delimiter=",")
    else:
        msg = f"Unsupported EHR input format: {input_path}"
        raise ValueError(msg)

    _write_csv(rows, output_path)
    return output_path


def _rows_from_json_object(obj: object) -> Iterable[Mapping[str, str]]:
    if isinstance(obj, list):
        return (entry for entry in obj if isinstance(entry, dict))
    if isinstance(obj, dict) and "records" in obj:
        records = obj["records"]
        if isinstance(records, list):
            return (entry for entry in records if isinstance(entry, dict))
    raise ValueError("JSON EHR payload must be a list of objects or contain 'records'.")


def _rows_from_json_lines(path: Path) -> Iterator[Mapping[str, str]]:
    with path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {idx} in {path}") from exc
            if isinstance(payload, dict):
                yield payload


def _rows_from_delimited(path: Path, delimiter: str) -> Iterator[Mapping[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            yield row


def _write_csv(rows: Iterable[Mapping[str, object]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUIRED_FIELDS)
        writer.writeheader()
        for row in rows:
            normalized = {
                "timestamp": str(row.get("timestamp", "")).strip(),
                "label": str(row.get("label", "")).strip(),
                "unit": str(row.get("unit", "")).strip() or "",
            }
            value = row.get("value", "")
            try:
                normalized["value"] = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value in EHR row: {row}") from exc
            writer.writerow(normalized)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Normalize raw EHR data into CSV.")
    parser.add_argument("--input", required=True, type=Path, help="Raw EHR file path")
    parser.add_argument("--output", required=True, type=Path, help="Destination CSV path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    convert_ehr_file(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Data loading utilities for the three core modalities.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import csv
import json

from src.utils.errors import DataValidationError


@dataclass(frozen=True)
class ImageRecord:
    """Metadata describing an image modality entry."""

    path: Path
    modality: str
    study_id: Optional[str]


@dataclass(frozen=True)
class EHRRecord:
    """Representation of a single time-series datapoint."""

    timestamp: str
    label: str
    value: float
    unit: Optional[str]


@dataclass(frozen=True)
class ClinicalNote:
    """Simple container for unstructured note content."""

    author: Optional[str]
    category: Optional[str]
    text: str


def load_image_metadata(path: Optional[Path]) -> Optional[ImageRecord]:
    """Load image metadata from a JSON manifest.

    Parameters
    ----------
    path:
        JSON file describing the image entry.  ``None`` indicates that the
        patient lacks imaging for this encounter, in which case ``None`` is
        returned to signal downstream nodes to bypass visual analysis.

    Returns
    -------
    Optional[ImageRecord]
        ``ImageRecord`` when a valid manifest exists, otherwise ``None``.
    """

    if path is None:
        return None

    if not path.exists():
        raise DataValidationError(f"Image manifest not found: {path}")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataValidationError(f"Invalid image manifest: {exc}") from exc

    required_fields = {"path", "modality"}
    missing = required_fields - payload.keys()
    if missing:
        raise DataValidationError(f"Image manifest missing fields: {missing}")

    image_path = Path(payload["path"]).expanduser()
    if not image_path.exists():
        raise DataValidationError(f"Image file missing: {image_path}")

    return ImageRecord(
        path=image_path,
        modality=payload["modality"],
        study_id=payload.get("study_id"),
    )


def load_ehr_timeseries(path: Optional[Path]) -> List[EHRRecord]:
    """Load time-series EHR data from a CSV file.

    The CSV format keeps MVP tooling simple.  Each row must contain the columns
    ``timestamp``, ``label``, ``value``, and ``unit`` (unit is optional but the
    column should exist to preserve schema alignment).
    """

    if path is None:
        return []

    if not path.exists():
        raise DataValidationError(f"EHR CSV not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    if not rows:
        return []

    value_key = _find_column(fieldnames, "value")
    timestamp_key = _find_column(fieldnames, "timestamp")
    label_key = _find_column(fieldnames, "label")
    unit_key = _find_column(fieldnames, "unit")

    if value_key:
        return _parse_longitudinal_rows(rows, timestamp_key, label_key, value_key, unit_key)

    hours_key = _find_column(fieldnames, "hours")
    if hours_key:
        return _parse_wide_rows(rows, hours_key)

    raise DataValidationError(
        f"EHR CSV must contain either a 'value' column or a 'Hours' time column: {path}"
    )


def _find_column(columns: List[str], target: str) -> Optional[str]:
    """Return the first column whose lowercase name matches ``target``."""

    target = target.lower()
    for name in columns:
        if name and name.lower() == target:
            return name
    return None


def _parse_longitudinal_rows(
    rows: List[dict[str, str]],
    timestamp_key: Optional[str],
    label_key: Optional[str],
    value_key: str,
    unit_key: Optional[str],
) -> List[EHRRecord]:
    records: List[EHRRecord] = []
    for row in rows:
        raw_value = row.get(value_key)
        if raw_value is None or str(raw_value).strip() == "":
            continue

        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue

        records.append(
            EHRRecord(
                timestamp=row.get(timestamp_key or "") or "",
                label=row.get(label_key or "") or "",
                value=value,
                unit=row.get(unit_key or "") if unit_key else None,
            )
        )
    return records


def _parse_wide_rows(rows: List[dict[str, str]], hours_key: str) -> List[EHRRecord]:
    records: List[EHRRecord] = []
    for row in rows:
        timestamp = row.get(hours_key, "")
        for label, value in row.items():
            if label == hours_key or not label:
                continue
            if value is None or str(value).strip() == "":
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            records.append(
                EHRRecord(
                    timestamp=str(timestamp),
                    label=label,
                    value=numeric,
                    unit=None,
                )
            )
    return records


def load_clinical_notes(path: Optional[Path]) -> List[ClinicalNote]:
    """Load note entries from a JSON Lines file.

    JSON Lines keeps serialization simple for MVP testing, while later scenarios
    can introduce streaming ingestion.  Each line is expected to be a JSON
    object with ``text`` plus optional metadata fields.
    """

    if path is None:
        return []

    if not path.exists():
        raise DataValidationError(f"Clinical note file not found: {path}")

    notes: List[ClinicalNote] = []
    with path.open(encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataValidationError(
                    f"Invalid JSON at line {idx} in note file {path}"
                ) from exc

            text = payload.get("text", "").strip()
            if not text:
                raise DataValidationError(
                    f"Empty note text at line {idx} in note file {path}"
                )

            notes.append(
                ClinicalNote(
                    author=payload.get("author"),
                    category=payload.get("category"),
                    text=text,
                )
            )

    return notes

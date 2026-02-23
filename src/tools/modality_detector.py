"""Utilities for detecting patient modalities and generating artifacts."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

from src.tools.ehr_converter import convert_ehr_file
from src.tools.image_manifest import create_image_manifest, infer_modality
from src.tools.notes_converter import convert_txt_to_jsonl


_ARTIFACT_DIR = ".src"
_IMAGE_SUFFIXES = (".dcm", ".nii", ".nii.gz", ".jpg", ".jpeg", ".png", ".bmp")
_EHR_SUFFIXES = (".csv", ".json", ".jsonl", ".tsv", ".txt")
_NOTE_SUFFIXES = (".txt", ".md", ".jsonl")


@dataclass(frozen=True)
class ModalityArtifacts:
    """File references produced by the modality detector."""

    image_manifests: tuple[Path, ...]
    ehr_csvs: tuple[Path, ...]
    notes_jsonl: tuple[Path, ...]


def detect_modalities(patient_dir: Path) -> ModalityArtifacts:
    """Inspect ``patient_dir`` and ensure derived artifacts exist."""

    if not patient_dir.exists():
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")

    patient_dir = patient_dir.expanduser().resolve()

    try:
        images = tuple(_collect_image_manifests(patient_dir))
    except Exception:
        images = ()
    try:
        ehr = tuple(_collect_ehr_csvs(patient_dir))
    except Exception:
        ehr = ()
    try:
        notes = tuple(_collect_notes_jsonl(patient_dir))
    except Exception:
        notes = ()
    return ModalityArtifacts(image_manifests=images, ehr_csvs=ehr, notes_jsonl=notes)


def _collect_image_manifests(base_dir: Path) -> list[Path]:
    manifests: list[Path] = []
    image_dir = base_dir / "images"
    if image_dir.is_dir():
        for image_path in _iter_files(image_dir, _IMAGE_SUFFIXES):
            manifests.append(_create_manifest_for_image(base_dir, image_path))
    else:
        manifest = _ensure_image_manifest(base_dir)
        if manifest:
            manifests.append(manifest)
    return _unique_paths(manifests)


def _collect_ehr_csvs(base_dir: Path) -> list[Path]:
    csvs: list[Path] = []
    timeseries_dir = base_dir / "timeseries"
    if timeseries_dir.is_dir():
        for source in _iter_files(timeseries_dir, _EHR_SUFFIXES):
            if _is_label_file(source):
                continue
            destination = _artifact_path(base_dir, "timeseries", f"{_stable_name(source)}_ehr.csv")
            try:
                convert_ehr_file(source, destination)
            except Exception:
                continue
            csvs.append(destination)
    else:
        csv_path = _ensure_ehr_csv(base_dir)
        if csv_path:
            csvs.append(csv_path)
    return _unique_paths(csvs)


def _collect_notes_jsonl(base_dir: Path) -> list[Path]:
    jsonl_files: list[Path] = []
    notes_dir = base_dir / "notes"
    if notes_dir.is_dir():
        for source in _iter_files(notes_dir, _NOTE_SUFFIXES):
            suffix = source.suffix.lower()
            if suffix == ".jsonl":
                jsonl_files.append(source)
                continue
            destination = _artifact_path(base_dir, "notes", f"{_stable_name(source)}.jsonl")
            try:
                convert_txt_to_jsonl(source, destination)
            except Exception:
                continue
            jsonl_files.append(destination)
    else:
        jsonl = _ensure_notes_jsonl(base_dir)
        if jsonl:
            jsonl_files.append(jsonl)
    return _unique_paths(jsonl_files)


def _ensure_image_manifest(base_dir: Path) -> Optional[Path]:
    manifest = _find_file(
        base_dir,
        ["*image*.json", "*manifest*.json"],
        keywords=("image", "manifest"),
    )
    if manifest:
        return manifest

    image_file = _find_file(
        base_dir,
        ["*.dcm", "*.nii", "*.nii.gz", "*.jpg", "*.jpeg", "*.png", "*.bmp"],
    )
    if image_file is None:
        return None

    base_name = _stable_name(image_file)
    manifest_path = base_dir / f"{base_name}_manifest.json"
    modality = infer_modality(image_file)
    create_image_manifest(image_file, manifest_path, modality=modality, study_id=base_name)
    return manifest_path


def _ensure_ehr_csv(base_dir: Path) -> Optional[Path]:
    csv_file = _find_file(
        base_dir,
        ["*ehr*.csv", "*.csv"],
        keywords=("ehr", "timeseries", "vital"),
    )
    if csv_file and _is_label_file(csv_file):
        csv_file = None
    if csv_file:
        return csv_file

    raw = _find_file(
        base_dir,
        ["*ehr*.json", "*.json", "*ehr*.jsonl", "*.jsonl", "*ehr*.tsv", "*.tsv", "*ehr*.txt", "*.txt"],
        keywords=("ehr", "timeseries", "vital"),
    )
    if raw is None:
        return None

    output = base_dir / "ehr_converted.csv"
    convert_ehr_file(raw, output)
    return output


def _ensure_notes_jsonl(base_dir: Path) -> Optional[Path]:
    jsonl = _find_file(
        base_dir,
        ["*notes*.jsonl", "*.jsonl"],
        keywords=("note", "clinical"),
    )
    if jsonl:
        return jsonl

    text_source = _find_file(
        base_dir,
        ["*notes*.txt", "*.txt", "*notes*.md", "*.md"],
        keywords=("note", "clinical"),
    )
    if text_source is None:
        return None

    output = base_dir / f"{_stable_name(text_source)}.jsonl"
    convert_txt_to_jsonl(text_source, output)
    return output


def _create_manifest_for_image(base_dir: Path, image_file: Path) -> Path:
    base_name = _stable_name(image_file)
    manifest_path = _artifact_path(base_dir, "images", f"{base_name}_manifest.json")
    modality = infer_modality(image_file)
    create_image_manifest(image_file, manifest_path, modality=modality, study_id=base_name)
    return manifest_path


def _find_file(base_dir: Path, patterns: Sequence[str], keywords: tuple[str, ...] | None = None) -> Optional[Path]:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(sorted(p for p in base_dir.glob(pattern) if p.is_file()))
    if keywords:
        filtered = [
            path for path in matches if any(keyword in path.stem.lower() for keyword in keywords)
        ]
        if filtered:
            matches = filtered
    return matches[0] if matches else None


def _stable_name(path: Path) -> str:
    name = path.name
    return name[:-7] if name.lower().endswith(".nii.gz") else path.stem


def _artifact_path(base_dir: Path, *parts: str) -> Path:
    artifact_root = base_dir / _ARTIFACT_DIR
    path = artifact_root.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _iter_files(directory: Path, suffixes: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    for entry in sorted(directory.rglob("*")):
        if entry.is_file() and _matches_suffix(entry, suffixes):
            files.append(entry)
    return files


def _matches_suffix(path: Path, suffixes: Sequence[str]) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in suffixes)


def _is_label_file(path: Path) -> bool:
    """Return True when the candidate looks like a label annotation file."""

    lower_name = path.name.lower()
    return lower_name == "labels.csv" or lower_name == "label.csv"


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect modalities and generate artifacts for a patient.")
    parser.add_argument("--patient_dir", required=True, type=Path, help="Directory containing patient raw files")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    artifacts = detect_modalities(args.patient_dir)
    print("Modality artifacts:")
    print("  image_manifests:", [str(path) for path in artifacts.image_manifests])
    print("  ehr_csvs:", [str(path) for path in artifacts.ehr_csvs])
    print("  notes_jsonl:", [str(path) for path in artifacts.notes_jsonl])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

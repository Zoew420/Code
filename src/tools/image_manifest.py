"""Helpers for creating image manifest JSON files required by the workflow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


_MODALITY_MAP = {
    ".jpg": "CXR",
    ".jpeg": "CXR",
    ".png": "CXR",
    ".dcm": "DICOM",
    ".nii": "CT",
    ".nii.gz": "CT",
    ".mha": "MRI",
    ".mhd": "MRI",
}


def infer_modality(image_path: Path) -> str:
    """Infer modality label from the file suffix."""

    name = image_path.name.lower()
    for suffix, label in _MODALITY_MAP.items():
        if name.endswith(suffix):
            return label
    return "unknown"


def create_image_manifest(
    image_path: Path,
    output_path: Path,
    modality: str | None = None,
    study_id: str | None = None,
) -> Path:
    """Write ``output_path`` manifest referencing ``image_path``."""

    payload = {
        "path": str(image_path.expanduser().resolve()),
        "modality": modality or infer_modality(image_path),
    }
    if study_id:
        payload["study_id"] = study_id
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def _build_parser() -> argparse.ArgumentParser:
    """Return CLI argument parser."""

    parser = argparse.ArgumentParser(description="Create an image manifest JSON file.")
    parser.add_argument("--image", required=True, type=Path, help="Raw image file path")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination manifest JSON path",
    )
    parser.add_argument("--modality", help="Override modality label")
    parser.add_argument("--study-id", help="Optional study identifier metadata")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for standalone execution."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    create_image_manifest(args.image, args.output, args.modality, args.study_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Imaging visualization helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

try:  # Optional dependency for lightweight annotation
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - Pillow not installed in some dev envs
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]

from src.utils.errors import VisualizationError


def export_placeholder_image(source: Path, destination: Path) -> Path:
    """Copy the input image and add a placeholder overlay when Pillow is available."""

    if not source.exists():
        raise VisualizationError(f"Source image not found: {source}")

    if Image is None:
        _copy_bytes(source, destination)
        return destination

    try:
        with Image.open(source) as img:
            annotated = _annotate_placeholder(img)
            annotated.save(destination)
    except Exception:  # pragma: no cover - fallback path on imaging failure
        _copy_bytes(source, destination)

    return destination


def _copy_bytes(source: Path, destination: Path) -> None:
    try:
        destination.write_bytes(source.read_bytes())
    except OSError as exc:  # pragma: no cover - filesystem guard
        raise VisualizationError(
            f"Failed to export image {source} to {destination}: {exc}"
        ) from exc


def _annotate_placeholder(image) -> "Image.Image":  # type: ignore[name-defined]
    annotated = image.copy()
    width, height = annotated.size
    overlay_height = max(int(height * 0.12), 40)

    draw = ImageDraw.Draw(annotated, "RGBA")
    draw.rectangle(
        [(0, height - overlay_height), (width, height)],
        fill=(0, 0, 0, 160),
    )

    text = "Placeholder copy – no saliency overlay"
    font = _safe_font(min(20, max(14, overlay_height // 3)))
    text_width, text_height = draw.textsize(text, font=font)
    text_x = max((width - text_width) // 2, 10)
    text_y = height - overlay_height + (overlay_height - text_height) // 2
    draw.text((text_x, text_y), text, fill="white", font=font)
    return annotated


def _safe_font(size: int) -> Optional["ImageFont.ImageFont"]:
    if ImageFont is None:
        return None
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()

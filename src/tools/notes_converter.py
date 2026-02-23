"""Utility for converting plain-text notes into the workflow JSONL format."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

_DEFAULT_TEMPLATE_MARKERS: tuple[str, ...] = (
    "___",
    "insert template",
    "fill in",
    "to be completed",
    "tbd",
)
_TEMPLATE_SECTION_PREFIXES: tuple[str, ...] = tuple(
    prefix.casefold()
    for prefix in (
        "name:",
        "unit no:",
        "facility:",
        "admission date:",
        "discharge date:",
        "date of birth:",
        "service:",
        "attending:",
        "allergies:",
        "completed by:",
    )
)
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?。！？:])\s+")
_MAX_TEMPLATE_SECTION_LENGTH = 120

_SENSITIVE_TEXT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\(oxycontin, oxycodone, percocet\)", re.IGNORECASE), "(opioid pain medication)"),
    (re.compile(r"refill of narcotic prescriptions", re.IGNORECASE), "medication management"),
)


def _normalize_metadata_value(value: str | None) -> str | None:
    """Treat empty or literal null metadata values as missing."""

    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    if stripped.casefold() == "null":
        return None
    return stripped


def sanitize_medical_text(text: str) -> str:
    """Mask references to controlled substances with generalized terms."""

    sanitized = text
    for pattern, replacement in _SENSITIVE_TEXT_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def _split_sections(text: str) -> Iterable[str]:
    """Yield note sections separated by one-or-more blank lines."""

    buffer: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            buffer.append(stripped)
            continue

        if buffer:
            yield " ".join(buffer)
            buffer.clear()

    if buffer:
        yield " ".join(buffer)


def _normalize_sentence(text: str) -> str:
    """Whitespace-normalized lower-case string for comparisons."""

    return " ".join(text.strip().split()).casefold()


def _load_template_markers(template_file: Path | None) -> tuple[str, ...]:
    """Return template substrings combining defaults and optional file content."""

    markers = [marker for marker in (_normalize_sentence(m) for m in _DEFAULT_TEMPLATE_MARKERS) if marker]
    if template_file:
        extra = [
            marker
            for marker in (_normalize_sentence(line) for line in template_file.read_text(encoding="utf-8").splitlines())
            if marker
        ]
        markers.extend(extra)
    # Preserve order while removing duplicates.
    deduped: list[str] = []
    for marker in markers:
        if marker not in deduped:
            deduped.append(marker)
    return tuple(deduped)


def _split_sentences(section: str) -> list[str]:
    """Split paragraphs into coarse sentences."""

    stripped = section.strip()
    if not stripped:
        return []
    parts = _SENTENCE_SPLIT_PATTERN.split(stripped)
    if not parts:
        return []
    return [part.strip() for part in parts if part.strip()]


def _is_template_sentence(normalized_sentence: str, template_markers: Sequence[str]) -> bool:
    """Return True if the sentence looks like boilerplate template content."""

    if not normalized_sentence:
        return True
    if normalized_sentence.count("_") >= len(normalized_sentence) * 0.25:
        return True
    return any(marker in normalized_sentence for marker in template_markers)


def _is_template_section(section: str) -> bool:
    """Return True if a cleaned section is still administrative boilerplate."""

    stripped = section.strip()
    if not stripped:
        return True
    normalized = stripped.casefold()
    return any(
        normalized.startswith(prefix) and len(stripped) <= _MAX_TEMPLATE_SECTION_LENGTH
        for prefix in _TEMPLATE_SECTION_PREFIXES
    )


def _clean_sections(sections: Iterable[str], template_markers: Sequence[str]) -> list[str]:
    """Deduplicate repeated sentences and drop template content."""

    seen_sentences: set[str] = set()
    cleaned_sections: list[str] = []
    for section in sections:
        deduped_sentences: list[str] = []
        for sentence in _split_sentences(section):
            normalized_sentence = _normalize_sentence(sentence)
            if _is_template_sentence(normalized_sentence, template_markers):
                continue
            if normalized_sentence in seen_sentences:
                continue
            seen_sentences.add(normalized_sentence)
            deduped_sentences.append(sentence.strip())

        if not deduped_sentences:
            continue

        cleaned_section = " ".join(deduped_sentences)
        if _is_template_section(cleaned_section):
            continue
        cleaned_sections.append(cleaned_section)
    return cleaned_sections


def convert_txt_to_jsonl(
    input_path: Path,
    output_path: Path,
    default_author: str | None = None,
    default_category: str | None = None,
    template_file: Path | None = None,
) -> None:
    """Convert ``input_path`` TXT file into ``output_path`` JSONL."""

    text = input_path.read_text(encoding="utf-8")
    sections = list(_split_sections(text))
    if not sections:
        msg = f"No note content found in {input_path}"
        raise ValueError(msg)

    template_markers = _load_template_markers(template_file)
    sections = _clean_sections(sections, template_markers)
    if not sections:
        msg = f"No note content remained after cleaning {input_path}"
        raise ValueError(msg)

    normalized_author = _normalize_metadata_value(default_author)
    normalized_category = _normalize_metadata_value(default_category)

    with output_path.open("w", encoding="utf-8") as handle:
        for section in sections:
            sanitized_text = sanitize_medical_text(section)
            payload: dict[str, str] = {"text": sanitized_text}
            if normalized_author:
                payload["author"] = normalized_author
            if normalized_category:
                payload["category"] = normalized_category
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    """Return the CLI parser."""

    parser = argparse.ArgumentParser(
        description="Convert TXT notes into JSONL compatible with src loaders.",
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to TXT notes file")
    parser.add_argument("--output", required=True, type=Path, help="Destination JSONL path")
    parser.add_argument("--author", help="Optional default author metadata")
    parser.add_argument("--category", help="Optional default note category")
    parser.add_argument(
        "--template-file",
        type=Path,
        help="Optional path to newline-delimited template phrases removed from notes",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for standalone execution."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    convert_txt_to_jsonl(args.input, args.output, args.author, args.category, args.template_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

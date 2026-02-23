"""Command-line interface for running the workflow."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from src.config.settings import (
    AppSettings,
    DataSourceConfig,
    GraphConfig,
    ModelBackendConfig,
)
from src.nodes.workflow import MultiModalWorkflow


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the argument parser with descriptive help messages."""

    parser = argparse.ArgumentParser(description="Run the src workflow")
    parser.add_argument("--patient_id", required=True, help="Patient identifier")
    parser.add_argument(
        "--task",
        required=True,
        choices=["mortality", "longstay", "readmission", "icd"],
        help="Prediction task to execute",
    )
    parser.add_argument(
        "--patient_dir",
        type=Path,
        help="Directory containing raw patient data. "
        "When provided, missing modality manifests will be auto-generated.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output directory")
    parser.add_argument("--image", type=Path, help="Path to image manifest JSON")
    parser.add_argument("--ehr", type=Path, help="Path to EHR CSV file")
    parser.add_argument("--notes", type=Path, help="Path to clinical notes JSONL")
    parser.add_argument(
        "--llm_provider",
        default="mock",
        help="LLM backend provider (default: mock echo client).",
    )
    parser.add_argument("--llm_model", help="Override provider-specific model identifier")
    parser.add_argument("--llm_endpoint", help="Custom LLM endpoint URL")
    parser.add_argument(
        "--llm_temperature",
        type=float,
        help="Temperature for the LLM backend (deepseek only).",
    )
    parser.add_argument(
        "--llm_max_tokens",
        type=int,
        help="Maximum tokens returned by the LLM backend (deepseek only).",
    )
    parser.add_argument(
        "--llm_use_chat_completion",
        action="store_true",
        help="Force chat-completion endpoint for compatible providers (e.g., vLLM).",
    )
    parser.add_argument(
        "--vision_model",
        help="Override the vision-language model used for image and prediction agents.",
    )
    parser.add_argument(
        "--vision_base_url",
        help="Custom base URL for the vision-language model API.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Entry point invoked by ``python -m src.cli`` or the CLI script."""

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    data_sources = _prepare_data_sources(args)

    backend_extra: dict[str, object] = {}
    if args.llm_model:
        backend_extra["model"] = args.llm_model
    if args.llm_temperature is not None:
        backend_extra["temperature"] = args.llm_temperature
    if args.llm_max_tokens is not None:
        backend_extra["max_tokens"] = args.llm_max_tokens
    if args.llm_use_chat_completion:
        backend_extra["use_chat_completion"] = True

    settings = AppSettings(
        model_backend=ModelBackendConfig(
            name=args.llm_provider,
            provider=args.llm_provider,
            endpoint=args.llm_endpoint,
            extra=backend_extra,
        ),
        data_sources=data_sources,
        graph=GraphConfig(neo4j_uri="bolt://localhost:7687", username="neo4j", password="neo4j"),
        output_dir=args.output,
        vision_model=args.vision_model,
        vision_base_url=args.vision_base_url,
    )
    workflow = MultiModalWorkflow(settings)
    result = workflow.run(args.patient_id, args.task)

    return 0


def _prepare_data_sources(args: argparse.Namespace) -> DataSourceConfig:
    """Resolve modality paths by inspecting ``patient_dir`` when needed."""

    image_path = args.image
    ehr_path = args.ehr
    note_path = args.notes

    if args.patient_dir:
        if not image_path and not ehr_path and not note_path:
            print("[auto] Modality detection will run inside the workflow.")

    patient_dir = args.patient_dir.expanduser() if args.patient_dir else None
    return DataSourceConfig(
        image_path=image_path,
        ehr_path=ehr_path,
        note_path=note_path,
        patient_dir=patient_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())

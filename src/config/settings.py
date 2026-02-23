"""Configuration schema and helper utilities for src.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional
import json

from src.utils.errors import ConfigurationError


@dataclass(frozen=True)
class ModelBackendConfig:
    """Describe a model backend (cloud or on-prem) used by a LangGraph node.

    Attributes
    ----------
    name:
        Human-readable identifier shown in logs and reports.
    provider:
        The vendor or project powering the backend (e.g., ``"gpt-4o"`` or
        ``"qwen2.5-vl"``).  This distinction is necessary because each future
        scenario may rely on a different deployment strategy, yet the workflow
        nodes should only depend on the declared capabilities.
    endpoint:
        Optional URL or socket path used to reach the service.  MVP deployments
        can omit it when relying on default SDK behavior, while privacy-focused
        installations will populate it with an internal endpoint.
    extra:
        A flexible map for provider-specific knobs (temperature, retries,
        routing policies).  Keeping them in ``extra`` avoids polluting the core
        schema while still allowing experimentation.
    """

    name: str
    provider: str
    endpoint: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DataSourceConfig:
    """Capture the filesystem locations for each modality."""

    image_path: Optional[Path]
    ehr_path: Optional[Path]
    note_path: Optional[Path]
    patient_dir: Optional[Path] = None


@dataclass(frozen=True)
class GraphConfig:
    """Configuration for knowledge-graph persistence and retrieval."""

    neo4j_uri: str
    username: str
    password: str
    use_medrag: bool = False


@dataclass(frozen=True)
class AppSettings:
    """Aggregate configuration consumed by the CLI and workflow."""

    model_backend: ModelBackendConfig
    data_sources: DataSourceConfig
    graph: GraphConfig
    output_dir: Path
    vision_model: Optional[str] = None
    vision_base_url: Optional[str] = None


def load_settings(path: Path) -> AppSettings:
    """Load configuration from a JSON file with schema validation.

    Parameters
    ----------
    path:
        Location of the JSON configuration.  JSON is chosen for simplicity in
        the MVP, but the loader can be extended to support YAML.  JSON keeps
        bootstrap dependencies minimal while still offering structure.

    Returns
    -------
    AppSettings
        A fully-populated configuration object ready for dependency injection.

    Raises
    ------
    ConfigurationError
        Raised when the file is missing, unreadable, or lacks required keys.
    """

    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive guard
        raise ConfigurationError(f"Invalid JSON configuration: {exc}") from exc

    try:
        model_backend = ModelBackendConfig(**raw["model_backend"])
        data_sources = DataSourceConfig(
            image_path=_optional_path(raw["data_sources"].get("image_path")),
            ehr_path=_optional_path(raw["data_sources"].get("ehr_path")),
            note_path=_optional_path(raw["data_sources"].get("note_path")),
            patient_dir=_optional_path(raw["data_sources"].get("patient_dir")),
        )
        graph = GraphConfig(**raw["graph"])
        output_dir = Path(raw["output_dir"]).expanduser()
    except KeyError as exc:  # pragma: no cover - schema validation
        raise ConfigurationError(f"Missing configuration key: {exc}") from exc

    if not output_dir.exists():
        raise ConfigurationError(f"Output directory does not exist: {output_dir}")

    return AppSettings(
        model_backend=model_backend,
        data_sources=data_sources,
        graph=graph,
        output_dir=output_dir,
        vision_model=raw.get("vision_model"),
        vision_base_url=raw.get("vision_base_url"),
    )


def _optional_path(value: Optional[str]) -> Optional[Path]:
    """Convert an optional string to ``Path`` while handling ``None`` gracefully."""

    return Path(value).expanduser() if value else None

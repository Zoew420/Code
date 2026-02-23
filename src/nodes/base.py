"""Node definitions for the LangGraph-inspired orchestration layer."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from src.data.loaders import ClinicalNote, EHRRecord, ImageRecord
from src.kg.schema import GraphPayload


@dataclass
class PatientState:
    """Central object passed between nodes.

    The MVP scenario focuses on single-patient execution, yet the same state
    object can be batched at a later stage.  The state intentionally carries raw
    modality payloads as well as derived artifacts (findings, graph handles,
    predictions).  This keeps node contracts explicit while remaining flexible
    for future nodes such as Med-RAG retrieval or conflict resolution loops.
    """

    images: list[ImageRecord]
    ehr: list[EHRRecord]
    notes: list[ClinicalNote]
    findings: Dict[str, Dict[str, str]] = field(default_factory=dict)
    graph_handle: Optional[str] = None
    graph_payload: GraphPayload | None = None
    prediction: Optional[str] = None
    token_usage: Dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def add_token_usage(self, step: str, entry: dict[str, Any]) -> None:
        """Append token accounting information for a workflow step."""

        if not step or not entry:
            return
        self.token_usage.setdefault(step, []).append(entry)


class WorkflowNode:
    """Abstract base class for all processing nodes.

    ``run`` implementations receive a mutable ``PatientState`` and either enrich
    it with new information or raise a domain-specific error.  The base class is
    intentionally lightweight so it can be substituted by real LangGraph nodes
    when the orchestration framework is introduced.
    """

    name: str = "node"

    def run(self, state: PatientState) -> PatientState:  # pragma: no cover - interface
        raise NotImplementedError

"""Agent that inspects which modalities exist for the patient."""
from __future__ import annotations

from src.nodes.base import PatientState, WorkflowNode


class ModalityDetectionNode(WorkflowNode):
    """LLM-friendly metadata describing available modalities."""

    name = "modality_detection"

    def run(self, state: PatientState) -> PatientState:
        state.findings[self.name] = {
            "image": "available" if state.images else "missing",
            "ehr": "available" if state.ehr else "missing",
            "notes": "available" if state.notes else "missing",
        }
        return state

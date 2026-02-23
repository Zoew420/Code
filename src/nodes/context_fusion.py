"""Agent that fuses modality findings into a context block."""
from __future__ import annotations

import json
from typing import Dict

from src.nodes.base import PatientState, WorkflowNode


class ContextFusionNode(WorkflowNode):
    """Collect summarized findings and build a reasoning context."""

    name = "context_fusion"
    _SOURCE_KEYS = ("image_analysis", "ehr_processing", "note_extraction", "kg_construction")

    def run(self, state: PatientState) -> PatientState:
        context: Dict[str, Dict[str, str]] = {}
        for key in self._SOURCE_KEYS:
            payload = state.findings.get(key)
            if payload:
                context[key] = payload

        state.findings[self.name] = {
            "context_json": json.dumps(context, ensure_ascii=False),
            "sources": ", ".join(context.keys()) or "none",
        }
        return state

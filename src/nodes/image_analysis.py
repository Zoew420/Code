"""Image analysis node placeholder used in the MVP workflow.
"""
from __future__ import annotations

from typing import Dict

from src.data.loaders import ImageRecord
from src.models.vision import VisionAnalyzer, VisionFinding
from src.nodes.base import PatientState, WorkflowNode
from src.utils.errors import ModelInvocationError


class ImageAnalysisNode(WorkflowNode):
    """Analyze imaging modalities and store salient findings in the state."""

    name = "image_analysis"

    def __init__(self, analyzer: VisionAnalyzer) -> None:
        self._analyzer = analyzer

    def run(self, state: PatientState) -> PatientState:
        """Invoke the analyzer when imaging exists and store textual findings."""

        if not state.images:
            state.findings[self.name] = {"status": "skipped", "reason": "no_image"}
            return state

        summary: Dict[str, str] = {}
        for idx, image in enumerate(state.images, start=1):
            findings = self._invoke_analyzer(image)
            prefix = f"study_{idx}"
            summary[f"{prefix}_source"] = image.path.name
            serialized = _serialize_findings(findings)
            for key, value in serialized.items():
                summary[f"{prefix}_{key}"] = value
            self._record_usage(state, prefix)

        state.findings[self.name] = summary
        return state

    def _invoke_analyzer(self, image: ImageRecord) -> list[VisionFinding]:
        try:
            return self._analyzer.generate_findings(image)
        except ModelInvocationError:
            raise
        except Exception as exc:  # pragma: no cover - fail-safe for debugging
            raise ModelInvocationError(
                f"Unexpected error while analyzing image {image.path}: {exc}"
            ) from exc

    def _record_usage(self, state: PatientState, context_label: str) -> None:
        consumer = getattr(self._analyzer, "consume_last_usage", None)
        if not callable(consumer):
            return
        completion = consumer()
        if completion:
            state.add_token_usage(self.name, completion.to_usage_entry("vlm", context=context_label))


def _serialize_findings(findings: list[VisionFinding]) -> Dict[str, str]:
    """Convert structured findings to a lightweight dict for logging/export."""

    summary: Dict[str, str] = {}
    for idx, finding in enumerate(findings, start=1):
        summary[f"finding_{idx}"] = f"{finding.label}: {finding.severity}"
    if not summary:
        summary["finding_1"] = "No abnormality detected"
    return summary

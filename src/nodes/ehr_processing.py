"""EHR processing node used in the MVP workflow."""
from __future__ import annotations

import json
from statistics import mean

from src.models.llm_clients import LanguageModelClient
from src.nodes.base import PatientState, WorkflowNode


class EHRProcessingNode(WorkflowNode):
    """Compute simple statistics from time-series data as placeholders.

    Real implementations will run anomaly detection and trend analysis.  The
    placeholder focuses on producing deterministic outputs so downstream nodes
    (knowledge-graph builder, prediction prompt) have structured inputs whenever
    EHR measurements are available.
    """

    name = "ehr_processing"

    def __init__(self, client: LanguageModelClient | None = None) -> None:
        self._client = client

    def run(self, state: PatientState) -> PatientState:
        """Return an updated state with aggregated vitals or skip metadata."""

        if not state.ehr:
            state.findings[self.name] = {"status": "skipped", "reason": "no_ehr"}
            return state

        stats = self._aggregate_vitals(state)
        findings: dict[str, str] = stats or {"status": "no_measurements"}

        if self._client:
            summary = self._summarize_with_llm(state, stats)
            if summary:
                findings["llm_summary"] = summary

        state.findings[self.name] = findings
        return state

    def _aggregate_vitals(self, state: PatientState) -> dict[str, str]:
        aggregates: dict[str, list[float]] = {}
        for record in state.ehr:
            aggregates.setdefault(record.label, []).append(record.value)

        return {
            label: f"avg={mean(values):.2f}"
            for label, values in aggregates.items()
            if values
        }

    def _summarize_with_llm(self, state: PatientState, stats: dict[str, str]) -> str | None:
        snippet_lines = [
            f"{record.timestamp} | {record.label} = {record.value} {record.unit or ''}".strip()
            for record in state.ehr[:50]
        ]
        prompt = (
            "You are analyzing ICU EHR time-series data. "
            "Summarize the patient's key physiological trends, outliers, and "
            "potential risks in JSON with keys 'trends', 'risks', and 'alerts'.\n"
            f"Aggregates: {stats}\n"
            "Records:\n"
            + "\n".join(snippet_lines)
        )
        completion = self._client.complete(prompt)
        state.add_token_usage(self.name, completion.to_usage_entry("llm", context="ehr_summary"))
        return _normalize_llm_output(completion.text)


def _normalize_llm_output(text: str) -> str | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, ensure_ascii=False)
    return str(parsed)

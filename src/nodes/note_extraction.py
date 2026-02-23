"""Clinical note extraction node for MVP."""
from __future__ import annotations

import json
from collections import Counter

from src.models.llm_clients import LanguageModelClient
from src.nodes.base import PatientState, WorkflowNode


class NoteExtractionNode(WorkflowNode):
    """Derive coarse-grained keyword frequencies from clinician notes."""

    name = "note_extraction"

    def __init__(self, client: LanguageModelClient | None = None) -> None:
        self._client = client

    def run(self, state: PatientState) -> PatientState:
        """Populate keyword frequencies or mark the modality as missing."""

        if not state.notes:
            state.findings[self.name] = {"status": "skipped", "reason": "no_notes"}
            return state

        counter = Counter()
        for note in state.notes:
            tokens = [token.lower() for token in note.text.split() if len(token) > 3]
            counter.update(tokens)

        most_common = counter.most_common(5)
        findings = {token: str(freq) for token, freq in most_common}

        if self._client:
            summary = self._summarize_notes(state)
            if summary:
                findings["llm_summary"] = summary

        state.findings[self.name] = findings
        return state

    def _summarize_notes(self, state: PatientState) -> str | None:
        snippets = []
        for idx, note in enumerate(state.notes[:10], start=1):
            header = f"Note {idx} ({note.category or 'general'}):"
            snippets.append(f"{header}\n{note.text.strip()}")
        prompt = (
            "You are reviewing ICU clinical notes. Provide a JSON object with "
            "keys 'problems', 'treatments', and 'risk_factors', each containing "
            "concise bullet strings derived from the notes.\n\n"
            + "\n\n".join(snippets)
        )
        completion = self._client.complete(prompt)
        # print(f"[NoteExtractionNode] LLM Output: {completion.text}")
        state.add_token_usage(self.name, completion.to_usage_entry("llm", context="note_summary"))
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

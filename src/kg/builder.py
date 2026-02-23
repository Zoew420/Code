"""Utilities for converting LLM-generated hypergraphs into graph payloads."""
from __future__ import annotations

import json
from typing import Any, Iterable

from src.kg.schema import GraphEntity, GraphPayload, GraphRelation


def build_patient_graph_from_llm(payload: str | dict[str, Any]) -> GraphPayload:
    """Parse an LLM-generated hypergraph JSON into ``GraphPayload``."""

    if isinstance(payload, str):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive guard
            raise ValueError(f"Invalid JSON from LLM: {exc}") from exc
    else:
        data = payload

    entities_data = data.get("entities", []) or data.get("nodes", [])
    relations_data = data.get("hyperedges", []) or data.get("relations", [])

    entities: list[GraphEntity] = []
    for idx, raw in enumerate(entities_data, start=1):
        entities.append(_parse_entity(raw, idx))

    relations: list[GraphRelation] = []
    for idx, raw in enumerate(relations_data, start=1):
        relations.extend(_parse_relation(raw, idx))

    return GraphPayload(entities=entities, relations=relations)


def _parse_entity(raw: dict[str, Any], fallback_idx: int) -> GraphEntity:
    entity_id = str(
        raw.get("id") or raw.get("entity_id") or raw.get("name") or f"entity_{fallback_idx}"
    )
    display_name = str(raw.get("name") or raw.get("label") or entity_id)
    entity_type = str(raw.get("type") or raw.get("entity_type") or "unknown")
    attributes = dict(raw.get("attributes") or {})
    modalities = raw.get("modality") or raw.get("modalities") or raw.get("sources") or []
    if isinstance(modalities, str):
        modalities = [modalities]
    attributes["modalities"] = ",".join(modalities)
    attributes["name"] = display_name
    label = display_name or entity_id
    properties = {str(k): str(v) for k, v in attributes.items()}
    return GraphEntity(label=label, entity_type=entity_type, properties=properties)


def _parse_relation(raw: dict[str, Any], fallback_idx: int) -> list[GraphRelation]:
    participants = raw.get("entities") or raw.get("participants") or raw.get("nodes") or []
    if isinstance(participants, str):
        participants = [participants]
    if len(participants) < 2:
        return []

    relation_id = str(raw.get("id") or raw.get("relation_id") or f"relation_{fallback_idx}")
    relation_type = str(raw.get("type") or raw.get("relation_type") or relation_id)
    modalities = raw.get("modality") or raw.get("modalities") or raw.get("sources") or []
    if isinstance(modalities, str):
        modalities = [modalities]

    relations: list[GraphRelation] = []
    source = participants[0]
    for target in participants[1:]:
        relations.append(
            GraphRelation(
                source=str(source),
                target=str(target),
                relation_type=relation_type,
                properties={
                    "relation_id": relation_id,
                    "participants": ",".join(str(p) for p in participants),
                    "modalities": ",".join(modalities),
                },
            )
        )
    return relations

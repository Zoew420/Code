"""Schema definitions for the patient-specific knowledge graph."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class GraphEntity:
    """Entity node stored in the patient-specific knowledge graph."""

    label: str
    entity_type: str
    properties: dict[str, str]


@dataclass(frozen=True)
class GraphRelation:
    """Relationship between two ``GraphEntity`` nodes."""

    source: str
    target: str
    relation_type: str
    properties: dict[str, str]


@dataclass(frozen=True)
class GraphPayload:
    """Container for entities and relations prior to persistence."""

    entities: List[GraphEntity]
    relations: List[GraphRelation]

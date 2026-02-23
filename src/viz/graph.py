"""Visualization helpers for knowledge graphs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

from src.kg.schema import GraphPayload
from src.utils.errors import VisualizationError


def export_graph(payload: GraphPayload, output_path: Path) -> Path:
    """Persist a textual representation of the graph for debugging."""

    try:
        lines = ["[Entities]"]
        for entity in payload.entities:
            lines.append(f"- {entity.label} ({entity.entity_type}) {entity.properties}")
        lines.append("[Relations]")
        for relation in payload.relations:
            lines.append(
                f"- {relation.source} -[{relation.relation_type}]-> {relation.target}"
                f" {relation.properties}"
            )
        output_path.write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - filesystem guard
        raise VisualizationError(f"Failed to export graph to {output_path}: {exc}") from exc

    return output_path


def export_graph_image(payload: GraphPayload, output_path: Path) -> Path:
    """Render the knowledge graph into an image file."""

    try:
        graph = nx.DiGraph()
        for entity in payload.entities:
            graph.add_node(entity.label, type=entity.entity_type, properties=entity.properties)
        for relation in payload.relations:
            graph.add_edge(
                relation.source,
                relation.target,
                relation_type=relation.relation_type,
                modalities=relation.properties.get("modalities"),
                relation_id=relation.properties.get("relation_id"),
            )

        plt.figure(figsize=(12, 10))
        pos = nx.spring_layout(graph, seed=42, k=0.7)
        nx.draw_networkx_nodes(graph, pos, node_color="#8ecae6", node_size=1100)
        labels = {
            node: _format_node_label(node, data) for node, data in graph.nodes(data=True)
        }
        nx.draw_networkx_labels(graph, pos, labels=labels, font_size=8)
        nx.draw_networkx_edges(graph, pos, arrows=True, arrowstyle="-|>", arrowsize=14, width=1.2)

        edge_labels = {}
        for u, v, data in graph.edges(data=True):
            label = data.get("relation_type", "")
            modalities = data.get("modalities")
            if modalities:
                label += f"\n[{modalities}]"
            edge_labels[(u, v)] = label
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, label_pos=0.5)

        plt.axis("off")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.tight_layout()
        plt.savefig(output_path, format=output_path.suffix.lstrip("."), dpi=200)
        plt.close()
    except Exception as exc:  # pragma: no cover - rendering guard
        raise VisualizationError(f"Failed to render graph image: {exc}") from exc

    return output_path


def _format_node_label(node: str, data: dict[str, object]) -> str:
    node_type = data.get("type", "")
    props = data.get("properties", {}) or {}
    display_name = props.get("name") or node
    summary_parts = []
    ignore_keys = {"modalities", "name"}
    for key, value in props.items():
        if key in ignore_keys or value in (None, ""):
            continue
        summary_parts.append(f"{key}: {value}")
        if len(summary_parts) >= 4:
            break
    summary_text = "\n".join(summary_parts)
    label = f"{display_name}\n({node_type})"
    if summary_text:
        label += f"\n{summary_text}"
    return label
    summary_keys = ["name", "metric", "value", "summary", "token", "severity"]
    summary_parts = []

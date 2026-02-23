"""Workflow composition utilities for the MVP scenario."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict

from langgraph.graph import END, START, StateGraph

from src.config.settings import AppSettings, ModelBackendConfig
from src.data.loaders import (
    ClinicalNote,
    EHRRecord,
    load_clinical_notes,
    load_ehr_timeseries,
    load_image_metadata,
)
from src.kg.schema import GraphPayload
from src.models.llm_clients import EchoLanguageModel, LanguageModel, LanguageModelClient, VLLMLanguageModel
from src.models.vision import LangChainVisionAgent
from src.nodes.base import PatientState, WorkflowNode
from src.nodes.ehr_processing import EHRProcessingNode
from src.nodes.image_analysis import ImageAnalysisNode
from src.nodes.kg_construction import KnowledgeGraphNode
from src.nodes.modality_detection import ModalityDetectionNode
from src.nodes.note_extraction import NoteExtractionNode
from src.nodes.prediction import PredictionNode, build_prediction_nodes
from src.tools.modality_detector import ModalityArtifacts, detect_modalities
from src.viz.graph import export_graph, export_graph_image

_MAX_EHR_RECORDS = 512
_MAX_NOTE_RECORDS = 64


@dataclass
class WorkflowResult:
    """Aggregate outputs produced by the workflow run."""

    state: PatientState
    graph_artifact: Path | None
    image_artifact: Path | None


class MultiModalWorkflow:
    """High-level orchestrator that runs the five MVP nodes in sequence."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings
        self._modality_node = ModalityDetectionNode()
        vision_model = settings.vision_model or "gpt-4o-mini"
        vision_base_url = settings.vision_base_url or "https://www.dmxapi.cn/v1"
        self._vision_node = ImageAnalysisNode(LangChainVisionAgent(model=vision_model, base_url=vision_base_url))
        self._ehr_client = self._build_language_model(settings.model_backend, role="ehr_processing")
        self._note_client = self._build_language_model(settings.model_backend, role="note_extraction")
        self._kg_client = self._build_language_model(settings.model_backend, role="kg_construction")
        self._ehr_node = EHRProcessingNode(self._ehr_client)
        self._note_node = NoteExtractionNode(self._note_client)
        self._kg_node = KnowledgeGraphNode(self._kg_client)

        def _prediction_client_factory(task: str) -> LanguageModelClient:
            return self._build_language_model(settings.model_backend, role=f"prediction:{task}")

        self._prediction_nodes: Dict[str, PredictionNode] = build_prediction_nodes(
            client_factory=_prediction_client_factory,
            vision_model_name=vision_model,
            vision_base_url=vision_base_url,
        )
        self._step_log_path: Path | None = None
        self._graph = self._build_graph()
        self._artifact_dir: Path | None = None

    def run(self, patient_id: str, task: str) -> WorkflowResult:
        """Execute the nodes for a single patient and export artifacts."""

        state = self._create_initial_state(patient_id)
        meta = state.findings.setdefault("meta", {})
        meta["patient_id"] = patient_id
        meta["task"] = task
        modalities_queue = self._available_modalities(state)
        state.findings["modalities"] = {
            "image": "present" if "image" in modalities_queue else "missing",
            "ehr": "present" if "ehr" in modalities_queue else "missing",
            "notes": "present" if "notes" in modalities_queue else "missing",
        }

        self._artifact_dir = self._ensure_artifact_dir(patient_id, task)

        self._initialize_step_log(patient_id)
        self._log_step("raw_inputs", state)

        graph_state = self._graph.invoke({"patient": state, "remaining_modalities": modalities_queue})
        state = self._extract_patient(graph_state)

        graph_payload = state.graph_payload
        if graph_payload is None:
            graph_payload = GraphPayload(entities=[], relations=[])
        graph_artifact = self._export_graph(patient_id, graph_payload)
        image_artifact = self._export_image(patient_id, state)
        self._log_step(
            "artifacts",
            state,
            extra={
                "graph_artifact": str(graph_artifact) if graph_artifact else None,
                "image_artifact": str(image_artifact) if image_artifact else None,
            },
        )

        return WorkflowResult(
            state=state,
            graph_artifact=graph_artifact,
            image_artifact=image_artifact,
        )

    def _build_graph(self):
        graph = StateGraph(dict)
        graph.add_node(self._modality_node.name, self._wrap_node(self._modality_node))
        graph.add_node(self._vision_node.name, self._wrap_node(self._vision_node))
        graph.add_node(self._ehr_node.name, self._wrap_node(self._ehr_node))
        graph.add_node(self._note_node.name, self._wrap_node(self._note_node))
        graph.add_node(self._kg_node.name, self._wrap_node(self._kg_node))
        graph.add_node("prediction", self._prediction_runner)

        routing_targets = {
            "image": self._vision_node.name,
            "ehr": self._ehr_node.name,
            "notes": self._note_node.name,
            "kg": self._kg_node.name,
        }

        graph.add_edge(START, self._modality_node.name)
        graph.add_conditional_edges(
            self._modality_node.name, lambda state: self._route_modalities(state, current=None), routing_targets
        )
        graph.add_conditional_edges(
            self._vision_node.name, lambda state: self._route_modalities(state, current="image"), routing_targets
        )
        graph.add_conditional_edges(
            self._ehr_node.name, lambda state: self._route_modalities(state, current="ehr"), routing_targets
        )
        graph.add_conditional_edges(
            self._note_node.name, lambda state: self._route_modalities(state, current="notes"), routing_targets
        )
        graph.add_edge(self._kg_node.name, "prediction")
        graph.add_edge("prediction", END)
        return graph.compile()

    def _build_language_model(self, config: ModelBackendConfig, role: str | None = None) -> LanguageModelClient:
        provider = config.provider.lower()
        extra = config.extra or {}
        if provider == "mock":
            return EchoLanguageModel()
        if provider == "vllm":
            endpoint = config.endpoint or extra.get("endpoint") or "http://localhost:8000"
            return VLLMLanguageModel(
                endpoint=endpoint,
                model=extra.get("model") or "gpt-4o-mini",
                api_key=extra.get("api_key"),
                temperature=extra.get("temperature", 0.2),
                max_tokens=extra.get("max_tokens", 16000),
                timeout=extra.get("timeout", 60),
                chat_template=extra.get("chat_template"),
                extra_params=extra.get("params") or {},
                use_chat_completion=extra.get("use_chat_completion", bool(extra.get("chat_template"))),
            )
        kwargs = {
            "api_key": extra.get("api_key"),
            "model": extra.get("model") or "grok-4",
            "temperature": extra.get("temperature", 0.2),
            "max_tokens": extra.get("max_tokens", 16000),
        }
        base_url = config.endpoint or extra.get("endpoint") or extra.get("base_url")
        if base_url:
            kwargs["base_url"] = base_url
        return LanguageModel(**kwargs)

    def _create_initial_state(self, patient_id: str) -> PatientState:
        """Construct the initial ``PatientState`` by loading raw modalities."""

        artifacts = self._run_modality_detection()

        image_paths = []
        if self._settings.data_sources.image_path:
            image_paths.append(self._settings.data_sources.image_path)
        else:
            image_paths.extend(artifacts.image_manifests)

        ehr_paths = []
        if self._settings.data_sources.ehr_path:
            ehr_paths.append(self._settings.data_sources.ehr_path)
        else:
            ehr_paths.extend(artifacts.ehr_csvs)

        note_paths = []
        if self._settings.data_sources.note_path:
            note_paths.append(self._settings.data_sources.note_path)
        else:
            note_paths.extend(artifacts.notes_jsonl)

        images = []
        for path in image_paths:
            record = load_image_metadata(path)
            if record:
                images.append(record)

        ehr: list = []
        for path in ehr_paths:
            try:
                ehr.extend(load_ehr_timeseries(path))
            except Exception:
                continue

        notes: list = []
        for path in note_paths:
            notes.extend(load_clinical_notes(path))

        state = PatientState(images=images, ehr=ehr, notes=notes)
        ehr_serialized = self._serialize_ehr_records(ehr, limit=_MAX_EHR_RECORDS)
        notes_serialized = self._serialize_notes(notes, limit=_MAX_NOTE_RECORDS)
        state.findings["raw_inputs"] = {
            "patient_dir": str(self._settings.data_sources.patient_dir)
            if self._settings.data_sources.patient_dir
            else None,
            "image_manifests": [str(path) for path in image_paths],
            "ehr_csv_files": [str(path) for path in ehr_paths],
            "notes_jsonl_files": [str(path) for path in note_paths],
            "ehr_records": ehr_serialized,
            "ehr_record_total": len(ehr),
            "ehr_record_included": len(ehr_serialized),
            "notes_records": notes_serialized,
            "notes_record_total": len(notes),
            "notes_record_included": len(notes_serialized),
        }
        return state

    def _run_modality_detection(self) -> ModalityArtifacts:
        patient_dir = self._settings.data_sources.patient_dir
        if patient_dir is None:
            raise ValueError("patient_dir must be provided for modality detection.")
        return detect_modalities(patient_dir)

    def _select_prediction_node(self, task: str) -> PredictionNode:
        """Return the prediction node corresponding to ``task`` or raise."""

        try:
            return self._prediction_nodes[task]
        except KeyError as exc:
            raise ValueError(f"Unsupported prediction task: {task}") from exc

    def _export_graph(self, patient_id: str, payload: GraphPayload) -> Path | None:
        """Write a textual graph artifact to disk for traceability."""

        destination = self._artifact_dir or self._settings.output_dir
        output_path = destination / f"{patient_id}_graph.txt"
        return export_graph(payload, output_path)

    def _export_image(self, patient_id: str, state: PatientState) -> Path | None:
        """Copy the raw study into the output folder if the modality exists."""

        if state.graph_payload is None:
            return None
        destination = (self._artifact_dir or self._settings.output_dir) / f"{patient_id}_graph.jpg"
        return export_graph_image(state.graph_payload, destination)

    def _wrap_node(self, node: WorkflowNode) -> Callable[[dict], dict]:
        def runner(state: dict) -> dict:
            patient = self._extract_patient(state)
            new_patient = node.run(patient)
            self._log_step(node.name, new_patient)
            updated = dict(state)
            updated["patient"] = new_patient
            queue = list(updated.get("remaining_modalities", []))
            modality = self._node_to_modality(node.name)
            if modality and queue and queue[0] == modality:
                queue.pop(0)
            updated["remaining_modalities"] = queue
            return updated

        return runner

    def _prediction_runner(self, state: dict) -> dict:
        patient = self._extract_patient(state)
        task = patient.findings.get("meta", {}).get("task")
        if not task:
            raise ValueError("Prediction task missing from state metadata.")
        prediction_node = self._select_prediction_node(task)

        new_patient = prediction_node.run(patient)
        self._log_step(prediction_node.name, new_patient)
        updated = dict(state)
        updated["patient"] = new_patient
        return updated
    
    def _extract_patient(self, state: dict) -> PatientState:
        patient = state.get("patient")
        if not isinstance(patient, PatientState):
            raise TypeError("Graph state missing 'patient' record.")
        return patient

    def _initialize_step_log(self, patient_id: str) -> None:
        destination = self._artifact_dir or self._settings.output_dir
        self._step_log_path = destination / f"{patient_id}_steps.jsonl"
        self._step_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._step_log_path.write_text("", encoding="utf-8")

    def _log_step(self, step: str, state: PatientState, extra: dict[str, Any] | None = None) -> None:
        if self._step_log_path is None:
            return

        entry: dict[str, Any] = {
            "step": step,
            "patient_id": state.findings.get("meta", {}).get("patient_id"),
        }
        findings = state.findings.get(step)
        if findings:
            entry["findings"] = findings
        if state.prediction and step == "prediction":
            entry["prediction"] = state.prediction
        if extra:
            entry["details"] = extra
        usage_entries = state.token_usage.pop(step, None)
        if usage_entries:
            entry["token_usage"] = usage_entries

        with self._step_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _available_modalities(self, state: PatientState) -> list[str]:
        available: list[str] = []
        if state.images:
            available.append("image")
        if state.ehr:
            available.append("ehr")
        if state.notes:
            available.append("notes")
        return available

    def _serialize_ehr_records(self, records: list[EHRRecord], limit: int | None = None) -> list[dict[str, object]]:
        """Return a truncated list of EHR records for prompt construction."""

        subset = records if limit is None or len(records) <= limit else records[:limit]
        serialized: list[dict[str, object]] = []
        for record in subset:
            serialized.append(
                {
                    "timestamp": record.timestamp,
                    "label": record.label,
                    "value": record.value,
                    "unit": record.unit,
                }
            )
        return serialized

    def _serialize_notes(self, notes: list[ClinicalNote], limit: int | None = None) -> list[dict[str, object]]:
        """Return a truncated list of clinical notes for prompt construction."""

        subset = notes if limit is None or len(notes) <= limit else notes[:limit]
        serialized: list[dict[str, object]] = []
        for note in subset:
            entry: dict[str, object] = {"text": note.text}
            if note.author is not None:
                entry["author"] = note.author
            if note.category is not None:
                entry["category"] = note.category
            serialized.append(entry)
        return serialized

    def _ensure_artifact_dir(self, patient_id: str, task: str) -> Path:
        base = self._settings.output_dir
        if base.name == patient_id:
            target = base
        elif base.name == task:
            target = base / patient_id
        else:
            target = base / task / patient_id
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _route_modalities(self, state: dict, current: str | None) -> str:
        queue = list(state.get("remaining_modalities", []))
        if current is not None and queue and queue[0] == current:
            queue = queue[1:]
        state["remaining_modalities"] = queue
        if queue:
            return queue[0]
        return "kg"

    def _node_to_modality(self, node_name: str) -> str | None:
        mapping = {
            self._vision_node.name: "image",
            self._ehr_node.name: "ehr",
            self._note_node.name: "notes",
        }
        return mapping.get(node_name)

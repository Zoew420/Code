"""Knowledge-graph construction node (Fixed: Dataclass & Relation Matching)."""
from __future__ import annotations

import hashlib
import json
import time
import dataclasses
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 假设这些是你项目中的原有依赖
from src.kg.schema import GraphPayload, GraphEntity, GraphRelation
from src.models.llm_clients import LanguageModelClient
from src.nodes.base import PatientState, WorkflowNode
from src.utils.errors import ModelInvocationError

# --- Prompts & Constraints ---

COMMON_CONSTRAINTS = """
**Constraint Checklist:**
1. [CRITICAL] Do NOT extract entities for normal lab values unless explicitly clinically significant.
2. [CRITICAL] Keep 'label' concise (max 15 words).
3. Output strictly valid JSON.
"""

ENTITY_EXTRACTION_PROMPT = f"""
You are a specialist in medical knowledge graph construction.
Your GOAL is to extract structured ENTITIES from the provided multi-modal patient summary.

**Entity Definitions:**
- DISEASE/DIAGNOSIS
- SYMPTOM/SIGN
- EXAM/TEST
- TREATMENT/MEDICATION
- ANATOMICAL_SITE
- NUMERICAL_RESULT (e.g., "BP 120/80", "HbA1c 6.5%")
- TEMPORAL_STATUS (e.g., "History of", "Current", "2023-10-12")
- PATIENT_CONTEXT

**Extraction Rules:**
1. Extract canonical names as 'label'.
2. Assign 'entity_type' from the list above.
3. Put additional context (certainty, severity, original_text, modalities) into a 'properties' dictionary.
{COMMON_CONSTRAINTS}

**Output Format:**
Return a JSON object with a single key: 'entities' (a list of objects with keys: label, entity_type, properties).
"""

RELATION_EXTRACTION_PROMPT = f"""
You are a specialist in medical knowledge graph construction.
Your GOAL is to extract BINARY RELATIONS connecting the provided entities.

**Input Context:**
I will provide you with the patient findings and the list of VALID ENTITIES.

**CRITICAL RULE - EXACT MATCHING:**
You must use the EXACT 'label' strings provided in the entity list for 'source' and 'target'.
- NO abbreviations (e.g., if entity is "Type 2 Diabetes", DO NOT use "Diabetes").
- NO synonyms.
- If an entity is not in the list, DO NOT create a relation for it.

**Relation Rules:**
1. 'source': The driver, cause, or subject.
2. 'target': The outcome, effect, or object.
3. 'relation_type': Use descriptive clinical phrases (e.g., CAUSES, INDICATES, TREATED_WITH, LOCATED_AT, HAS_FINDING).
4. Put metadata (strength, significance) into 'properties'.
{COMMON_CONSTRAINTS}

**Output Format:**
Return a JSON object with a single key: 'relations' (a list of objects with keys: source, target, relation_type, properties).
"""

MAX_RETRIES = 3
DEFAULT_CACHE_DIR = Path(".cache/kg")

class KnowledgeGraphNode(WorkflowNode):
    """Transform accumulated findings into a graph payload via a Two-Stage LLM pipeline."""

    name = "kg_construction"

    def __init__(
        self,
        client: LanguageModelClient,
        *,
        cache_dir: Path | None = None,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        self._client = client
        self._cache_dir = cache_dir or DEFAULT_CACHE_DIR
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._max_retries = max(1, max_retries)

    def run(self, state: PatientState) -> PatientState:
        summary = self._assemble_multimodal_summary(state)
        if not summary:
            self._set_empty_state(state, "no_modalities")
            return state

        patient_id = state.findings.get("meta", {}).get("patient_id", "unknown")
        cache_key = self._build_cache_key(patient_id, summary)
        
        # Try to read from cache
        if cache_key:
            cached_payload = self._read_cache_payload(cache_key)
            if cached_payload:
                print(f"[kg_construction] Cache hit for {patient_id}.")
                state.graph_payload = cached_payload
                state.findings[self.name] = self._summarize_payload(cached_payload, source="cache")
                return state

        print(f"[kg_construction] Starting 2-Stage Extraction for {patient_id}...")
        
        try:
            # --- Stage 1: Entity Extraction ---
            entities_json, lat1 = self._execute_stage(
                stage_name="Entity Extraction",
                system_prompt=ENTITY_EXTRACTION_PROMPT,
                user_content=f"Patient Findings:{summary}",
                expected_key="entities",
                state=state,
                usage_context="entity_extraction",
            )
            raw_entities = entities_json.get("entities", [])
            print(f"[kg_construction] Extracted {len(raw_entities)} raw entities.")

            graph_entities: List[GraphEntity] = []
            entity_labels_set = set() # Used for fast lookup
            
            for e in raw_entities:
                label = e.get("label") or e.get("name")
                if label:
                    # Clean label string
                    label = str(label).strip()
                    props = {k: str(v) for k, v in e.get("properties", {}).items()}
                    
                    graph_entities.append(GraphEntity(
                        label=label,
                        entity_type=e.get("entity_type", "UNKNOWN"),
                        properties=props
                    ))
                    entity_labels_set.add(label)

            # --- Stage 2: Relation Extraction ---
            # Explicitly list entities for the LLM to copy
            entities_list_str = json.dumps(list(entity_labels_set), ensure_ascii=False, indent=1)
            
            relations_json, lat2 = self._execute_stage(
                stage_name="Relation Extraction",
                system_prompt=RELATION_EXTRACTION_PROMPT,
                user_content=f"Patient Findings:{summary}VALID ENTITIES LIST (Use EXACTLY these names):{entities_list_str}",
                expected_key="relations",
                state=state,
                usage_context="relation_extraction",
            )
            raw_relations = relations_json.get("relations", [])
            print(f"[kg_construction] Raw relations from LLM: {len(raw_relations)}")

            graph_relations: List[GraphRelation] = []
            
            # --- Robust Matching Logic ---
            # Create a normalized map for fallback matching (lowercase -> original label)
            normalized_map = {lbl.lower(): lbl for lbl in entity_labels_set}

            for r in raw_relations:
                src = r.get("source", "").strip()
                tgt = r.get("target", "").strip()
                
                final_src = None
                final_tgt = None

                # 1. Exact Match Check
                if src in entity_labels_set:
                    final_src = src
                elif src.lower() in normalized_map:
                    final_src = normalized_map[src.lower()] # Auto-correct case

                # 2. Target Match Check
                if tgt in entity_labels_set:
                    final_tgt = tgt
                elif tgt.lower() in normalized_map:
                    final_tgt = normalized_map[tgt.lower()] # Auto-correct case

                if final_src and final_tgt:
                    props = {k: str(v) for k, v in r.get("properties", {}).items()}
                    graph_relations.append(GraphRelation(
                        source=final_src,
                        target=final_tgt,
                        relation_type=r.get("relation_type", "RELATED_TO"),
                        properties=props
                    ))
                else:
                    # Debug print to see why relations are dropped
                    if not final_src:
                        print(f"[kg_construction] Dropped relation: Source '{src}' not in entities.")
                    if not final_tgt:
                        print(f"[kg_construction] Dropped relation: Target '{tgt}' not in entities.")
            
            print(f"[kg_construction] Final Validated Relations: {len(graph_relations)}")

            # --- Build Payload ---
            payload = GraphPayload(entities=graph_entities, relations=graph_relations)
            
            # Cache the result
            if cache_key:
                self._write_cache_payload(cache_key, payload)

            state.graph_payload = payload
            state.findings[self.name] = self._summarize_payload(
                payload, source="live_2stage", latency_ms=lat1 + lat2
            )

        except ModelInvocationError as exc:
            print(f"[kg_construction] Pipeline failed: {exc}")
            self._set_empty_state(state, f"error: {str(exc)}")

        return state

    def _execute_stage(
        self,
        stage_name: str,
        system_prompt: str,
        user_content: str,
        expected_key: str,
        *,
        state: PatientState | None,
        usage_context: str,
    ) -> Tuple[Dict, int]:
        """Helper to execute a single LLM stage with retries."""
        prompt = f"{system_prompt}{user_content}Respond with a JSON object containing key '{expected_key}'."
        
        last_error = None
        for attempt in range(1, self._max_retries + 1):
            try:
                start = time.monotonic()
                completion = self._client.complete(prompt, response_format={"type": "json_object"})
                latency = int((time.monotonic() - start) * 1000)
                if state is not None:
                    state.add_token_usage(self.name, completion.to_usage_entry("llm", context=usage_context))
                
                cleaned = _extract_json_blob(completion.text)
                if not cleaned:
                     raise ModelInvocationError("Empty JSON response")

                parsed = json.loads(cleaned)
                
                # Loose key matching
                if expected_key not in parsed:
                    if expected_key == "relations" and "hyperedges" in parsed:
                         parsed["relations"] = parsed["hyperedges"]
                    elif attempt == self._max_retries:
                         parsed[expected_key] = []
                    else:
                         continue # Retry
                    
                return parsed, latency
                
            except (json.JSONDecodeError, ModelInvocationError) as exc:
                last_error = exc
                print(f"[{stage_name}] Attempt {attempt} failed: {exc}")
                if attempt == self._max_retries:
                    break
        
        raise ModelInvocationError(f"{stage_name} failed after {self._max_retries} retries: {last_error}")

    def _assemble_multimodal_summary(self, state: PatientState) -> str:
        sections: List[str] = []
        findings = state.findings
        
        if "image_analysis" in findings and findings["image_analysis"]:
            sections.append(f"Image Findings:{json.dumps(findings['image_analysis'], ensure_ascii=False)}")
        
        if "note_extraction" in findings and findings["note_extraction"]:
            sections.append(f"Clinical Notes:{json.dumps(findings['note_extraction'], ensure_ascii=False)}")

        if "ehr_processing" in findings and findings["ehr_processing"]:
            ehr = findings["ehr_processing"]
            sections.append(f"EHR Analysis:{json.dumps(ehr, ensure_ascii=False)}")
            
        return "".join(sections)

    def _summarize_payload(self, payload: GraphPayload, *, source: str, latency_ms: int | None = None) -> dict[str, object]:
        summary: dict[str, object] = {
            "entity_count": str(len(payload.entities)),
            "relation_count": str(len(payload.relations)),
            "source": source,
            "entity_preview": [entity.label for entity in payload.entities[:5]],
            "relation_preview": [
                {
                    "source": relation.source,
                    "relation_type": relation.relation_type,
                    "target": relation.target,
                }
                for relation in payload.relations[:5]
            ],
        }
        if latency_ms is not None:
            summary["latency_ms"] = str(latency_ms)
        return summary

    def _set_empty_state(self, state: PatientState, reason: str):
        state.graph_payload = GraphPayload(entities=[], relations=[])
        state.findings[self.name] = {"status": "failed", "reason": reason}

    # --- Caching Logic (Fixed) ---
    
    def _build_cache_key(self, patient_id: str | None, summary: str | None) -> str | None:
        if not summary:
            return None
        digest = hashlib.sha256(summary.encode("utf-8")).hexdigest()
        safe_patient = (patient_id or "unknown").replace("/", "_")
        return f"{safe_patient}_{digest}_v4.json"

    def _cache_path(self, cache_key: str) -> Path:
        return self._cache_dir / cache_key

    def _read_cache_payload(self, cache_key: str) -> GraphPayload | None:
        path = self._cache_path(cache_key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            entities = [GraphEntity(**e) for e in data.get("entities", [])]
            relations = [GraphRelation(**r) for r in data.get("relations", [])]
            return GraphPayload(entities=entities, relations=relations)
        except Exception as exc:
            print(f"[kg_construction] Cache read error: {exc}")
            return None

    def _write_cache_payload(self, cache_key: str, payload: GraphPayload) -> None:
        path = self._cache_path(cache_key)
        try:
            # FIX: 使用 dataclasses.asdict 替代 .dict()
            data = dataclasses.asdict(payload)
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
             print(f"[kg_construction] Cache write error: {exc}")


def _extract_json_blob(text: str) -> str:
    stripped = text.strip()
    if not stripped: return ""
    if stripped.startswith("```"):
        first_newline = stripped.find("")
        if first_newline != -1:
            stripped = stripped[first_newline:].strip()
        stripped = stripped.rstrip("`").strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        return stripped[start : end + 1]
    return stripped

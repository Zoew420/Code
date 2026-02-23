"""Prediction node that interacts with a language (and optional vision) model."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from typing import Any, Callable, Dict
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.models.llm_clients import CompletionResult, LanguageModelClient
from src.nodes.base import PatientState, WorkflowNode
from src.reasoning.prompts import PredictionPrompt, default_prompts
from src.utils.errors import ModelInvocationError


class PredictionNode(WorkflowNode):
    """Compose the final reasoning prompt and capture the model response."""

    name = "prediction"

    def __init__(
        self,
        client: LanguageModelClient,
        prompt: PredictionPrompt,
        vision_model_name: str = "GLM-4.1V-Thinking-Flash",
        vision_base_url: str = "https://www.dmxapi.cn/v1",
        vision_temperature: float = 0.2,
        vision_max_tokens: int = 4096,
    ) -> None:
        self._client = client
        self._prompt = prompt
        # 如果vision_base_url包含:8000/v1，则api_key为"dummy-key"
        if re.search(r':8000/v1', vision_base_url):
            api_key = "dummy-key"
        else:
            api_key = os.getenv("VLM_API_KEY") or os.getenv("DMX_VLM_API_KEY") or os.getenv("QWEN_VLM_API_KEY")
        self._vision_llm = (
            ChatOpenAI(
                model=vision_model_name,
                base_url=vision_base_url,
                api_key=api_key,
                temperature=vision_temperature,
                max_tokens=vision_max_tokens,
            )
            if api_key
            else None
        )

    def run(self, state: PatientState) -> PatientState:
        """Send the composed prompt to the language (or vision) model."""

        context_payload = self._collect_prompt_context(state)
        prompt_text = self._prompt.template.format(
            findings=json.dumps(context_payload, ensure_ascii=False, indent=2)
        )
        # _record_prediction_input(prompt_text, context_payload)

        try:
            if self._vision_llm:
                completion = self._invoke_vision_model(state, prompt_text)
            else:
                completion = self._client.complete(prompt_text)
        except ModelInvocationError:
            raise
        except Exception as exc:  # pragma: no cover - defensive fall-through
            raise ModelInvocationError(f"Prediction node failure: {exc}") from exc

        call_type = "vlm" if self._vision_llm else "llm"
        state.add_token_usage(self.name, completion.to_usage_entry(call_type, context=self._prompt.task))

        state.prediction = completion.text
        state.findings[self.name] = {
            "task": self._prompt.task,
            "prompt_text": prompt_text,
        }
        return state

    def _collect_prompt_context(self, state: PatientState) -> dict[str, Any]:
        findings = state.findings
        payload: Dict[str, Any] = {}
        for key in ["raw_inputs", "kg_construction"]:
            if key in findings:
                payload[key] = findings[key]
        return payload or {"raw_inputs": findings.get("raw_inputs", {})}

    def _invoke_vision_model(self, state: PatientState, prompt_text: str) -> CompletionResult:
        if self._vision_llm is None:
            raise ModelInvocationError("Vision model client is not configured.")

        content: list[dict[str, str]] = [{"type": "text", "text": prompt_text}]
        for image in state.images:
            if not image.path.exists():
                continue
            encoded_image = base64.b64encode(image.path.read_bytes()).decode("utf-8")
            mime_type = _guess_mime_type(image.path)
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{encoded_image}"}})

        system_prompt = (
            "You are a clinical reasoning assistant. Combine the structured findings (and image if provided) "
            "to produce the requested prediction."
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=content),
        ]
        response = self._vision_llm.invoke(messages)
        text = _extract_text(response)
        metadata = getattr(response, "response_metadata", None) or {}
        usage = metadata.get("token_usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
        total_tokens = usage.get("total_tokens")
        return CompletionResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=getattr(self._vision_llm, "model_name", None) if self._vision_llm else None,
        )


def _guess_mime_type(path: Path) -> str:
    media_type, _ = mimetypes.guess_type(path.name)
    return media_type or "application/octet-stream"


def _extract_text(response) -> str:
    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
            return " ".join(part.strip() for part in parts if part)
    return str(response).strip()


def build_prediction_nodes(
    client_factory: Callable[[str], LanguageModelClient],
    vision_model_name: str,
    vision_base_url: str,
) -> dict[str, "PredictionNode"]:
    prompts = default_prompts()
    nodes: dict[str, PredictionNode] = {}
    for task, prompt in prompts.items():
        client = client_factory(task)
        nodes[task] = PredictionNode(
            client=client,
            prompt=prompt,
            vision_model_name=vision_model_name,
            vision_base_url=vision_base_url,
        )
    return nodes


def _record_prediction_input(prompt_text: str, context_payload: dict[str, Any]) -> None:
    """Write the actual prompt payload used by the prediction node to disk."""

    debug_path = Path("tests/bug.json")
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug_payload = {
        "prompt_text": prompt_text,
        "context_payload": context_payload,
    }
    debug_path.write_text(json.dumps(debug_payload, ensure_ascii=False, indent=2), encoding="utf-8")

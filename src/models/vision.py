"""Vision model abstraction used by the image analysis node."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List, Sequence

import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.data.loaders import ImageRecord
from src.models.llm_clients import CompletionResult
from src.utils.errors import ModelInvocationError


@dataclass(frozen=True)
class VisionFinding:
    """Describe an imaging finding with optional severity and location."""

    label: str
    severity: str
    location: str | None = None


class VisionAnalyzer:
    """Interface for any module that produces ``VisionFinding`` objects."""

    def generate_findings(self, image: ImageRecord) -> List[VisionFinding]:
        """Return structured findings for ``image`` or raise ``ModelInvocationError``."""

        raise NotImplementedError


class MockVisionAnalyzer(VisionAnalyzer):
    """Deterministic analyzer used for MVP scaffolding and tests.

    The class does not perform real image processing.  Instead, it generates a
    trivial finding if the filename contains keywords such as "edema".  This
    strategy keeps the workflow executable in developer environments without GPU
    dependencies while preserving the interface contract required by future
    MedSAM or GPT-4V integrations.
    """

    def generate_findings(self, image: ImageRecord) -> List[VisionFinding]:
        """Generate findings based on filename keywords for deterministic testing."""

        path_lower = image.path.name.lower()
        if "edema" in path_lower:
            return [
                VisionFinding(
                    label="Pulmonary edema",
                    severity="moderate",
                    location="bilateral",
                )
            ]
        if "effusion" in path_lower:
            return [
                VisionFinding(
                    label="Pleural effusion",
                    severity="mild",
                    location="right",
                )
            ]
        return [
            VisionFinding(
                label=f"No acute abnormality detected ({image.modality})",
                severity="none",
            )
        ]


class VLVisionAnalyzer(VisionAnalyzer):
    """Vision analyzer backed by the DMX Qwen-VL OpenAI-compatible API."""

    _DEFAULT_ENDPOINT = "https://www.dmxapi.cn/v1/chat/completions"
    _DEFAULT_PROMPT = (
        "You are an expert radiology assistant. Look at the study and return a JSON "
        "array of findings, where each entry contains 'label', 'severity', and an "
        "optional 'location'. If the study is normal, provide a single entry noting "
        "the absence of acute disease."
    )

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "GLM-4.1V-Thinking-Flash",
        endpoint: str = _DEFAULT_ENDPOINT,
        prompt: str = _DEFAULT_PROMPT,
        timeout: int = 60,
    ) -> None:
        self._api_key = api_key or os.getenv("VLM_API_KEY")
        self._model = model
        self._endpoint = endpoint
        self._prompt = prompt
        self._timeout = timeout

    def generate_findings(self, image: ImageRecord) -> List[VisionFinding]:
        """Send the study to VL (DMX) and parse its JSON findings."""

        if not self._api_key:
            raise ModelInvocationError("Missing VLM_API_KEY for Qwen-VL analyzer")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Return structured findings as specified.",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                # Base64 格式的图片数据
                                "url": f"data:image/png;base64,{self._encode_image(image.path)}"
                            }
                        },
                    ],
                },
            ],
        }

        try:
            print("正在向 DMX API 发送图片分析请求...")
            response = requests.post(
                self._endpoint,
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ModelInvocationError(f"VL request failed: {exc}") from exc

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (KeyError, ValueError, TypeError) as exc:
            raise ModelInvocationError(f"Unexpected Qwen-VL response schema: {exc}") from exc

        text_segments: list[str] = []
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                    text_segments.append(str(part.get("text", "")).strip())
        elif isinstance(content, str):
            text_segments.append(content.strip())
        combined = " ".join(segment for segment in text_segments if segment)

        findings = _parse_findings_payload(combined) if combined else []
        if not findings:
            raise ModelInvocationError("Qwen-VL returned no findings")
        return findings

    def _encode_image(self, path: Path) -> str:
        """Return base64-encoded bytes expected by the DMX API."""

        return base64.b64encode(path.read_bytes()).decode("utf-8")

    def _guess_mime_type(self, path: Path) -> str:
        media_type, _ = mimetypes.guess_type(path.name)
        return media_type or "application/octet-stream"

def _parse_findings_payload(payload: str) -> List[VisionFinding]:
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return [VisionFinding(label=payload, severity="unknown")]

    if not isinstance(parsed, list):
        return [VisionFinding(label=str(parsed), severity="unknown")]

    findings: List[VisionFinding] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        label = str(entry.get("label", "")).strip()
        severity = str(entry.get("severity", "unknown")).strip() or "unknown"
        location = entry.get("location")
        if label:
            findings.append(VisionFinding(label=label, severity=severity, location=location))
    return findings


class LangChainVisionAgent(VisionAnalyzer):
    """LangChain-powered agent that uses ChatOpenAI to summarize imaging findings."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = "https://www.dmxapi.cn/v1",
        model: str = "GLM-4.1V-Thinking-Flash",
        temperature: float = 0.2,
        max_output: int = 800,
        encode_image: bool = False,
    ) -> None:
        token = api_key or os.getenv("VLM_API_KEY") or os.getenv("DMX_VLM_API_KEY")
        if not token:
            raise ModelInvocationError("Missing VLM_API_KEY/DMX_VLM_API_KEY for LangChain vision agent")
        self._llm = ChatOpenAI(
            model=model,
            base_url=base_url,
            api_key=token,
            temperature=temperature,
            max_tokens=max_output,
        )
        self._encode_image = encode_image
        self._last_completion: CompletionResult | None = None

    def generate_findings(self, image: ImageRecord) -> List[VisionFinding]:
        context = self._build_context()
        try:
            content = self._invoke_llm(context, image)
        except Exception as exc:  # pragma: no cover
            raise ModelInvocationError(f"LangChain vision agent failed: {exc}") from exc

        if not content:
            raise ModelInvocationError("LangChain vision agent returned empty response")
        findings = _parse_findings_payload(content)
        if not findings:
            raise ModelInvocationError("LangChain vision agent produced no structured findings")
        return findings

    def _build_context(self) -> str:
        _DEFAULT_PROMPT = (
            "You are an expert radiology assistant. Look at the study and return a JSON "
            "array of findings, where each entry contains 'label', 'severity', and an "
            "optional 'location'. If the study is normal, provide a single entry noting "
            "the absence of acute disease."
        )
        return _DEFAULT_PROMPT

    def _invoke_llm(self, context: str, image: ImageRecord) -> str:
        path = image.path
        if not path.exists():
            raise ModelInvocationError(f"Image file not found: {path}")

        data = base64.b64encode(path.read_bytes()).decode("utf-8")
        mime_type = self._guess_mime_type(path)
        message = HumanMessage(
            content=[
                {"type": "text", "text": context},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{data}"}},
            ]
        )
        response = self._llm.invoke([SystemMessage(content=self._system_prompt()), message])
        text = self._extract_text(response)
        self._record_usage(response, text)
        return text

    def _system_prompt(self) -> str:
        return (
            "You are a radiology assistant agent. Summarize the key findings from the imaging study "
            "in JSON format with 'label', 'severity', and optional 'location'."
        )

    def _guess_mime_type(self, path: Path) -> str:
        media_type, _ = mimetypes.guess_type(path.name)
        return media_type or "application/octet-stream"

    def consume_last_usage(self) -> CompletionResult | None:
        """Return and clear the most recent completion metadata."""

        completion = self._last_completion
        self._last_completion = None
        return completion

    def _extract_text(self, response: Any) -> str:
        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
            return " ".join(part.strip() for part in parts if part)
        return str(response).strip()

    def _record_usage(self, response: Any, text: str) -> None:
        metadata = getattr(response, "response_metadata", None) or {}
        usage = metadata.get("token_usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
        completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
        total_tokens = usage.get("total_tokens")
        self._last_completion = CompletionResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=getattr(self._llm, "model_name", None),
        )

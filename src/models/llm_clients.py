"""LLM client abstractions used by reasoning components."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional
import requests
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.utils.errors import ModelInvocationError


@dataclass
class CompletionResult:
    """Container holding the text output and token usage for a model call."""

    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    model: str | None = None

    def to_usage_entry(self, call_type: str, context: str | None = None) -> dict[str, Any]:
        """Return a JSON-serializable payload describing the token usage."""

        entry: dict[str, Any] = {"type": call_type}
        if context:
            entry["context"] = context
        if self.model:
            entry["model"] = self.model
        if self.prompt_tokens is not None:
            entry["prompt_tokens"] = self.prompt_tokens
        if self.completion_tokens is not None:
            entry["completion_tokens"] = self.completion_tokens
        if self.total_tokens is not None:
            entry["total_tokens"] = self.total_tokens
        return entry


class LanguageModelClient(ABC):
    """Abstract class describing the subset of LLM functionality we need."""

    @abstractmethod
    def complete(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> CompletionResult:
        """Return a completion payload that includes token accounting."""

    def complete_json(self, prompt: str) -> CompletionResult:
        """Request JSON-formatted output when supported by the backend."""

        return self.complete(prompt, response_format={"type": "json_object"})


@dataclass
class EchoLanguageModel(LanguageModelClient):
    """Deterministic client for scaffolding, echoing prompts as responses."""

    def complete(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> CompletionResult:
        """Return a mock prediction string while validating non-empty prompts."""

        if not prompt:
            raise ModelInvocationError("Prompt must be non-empty for completion")
        text = f"MockPrediction: {prompt[:200]}"
        return CompletionResult(text=text, model="echo-mock", prompt_tokens=len(prompt.split()))


@dataclass
class LanguageModel(LanguageModelClient):
    """Client that dispatches prompts via the OpenAI-compatible API."""

    api_key: Optional[str] = None
    model: str = "grok-4"
    base_url: str = "https://www.dmxapi.cn/v1"
    temperature: float = 0.2
    max_tokens: int = 16000

    def __post_init__(self) -> None:
        token = self.api_key or os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        if not token:
            raise ModelInvocationError(
                "LLM API key missing. Set LLM_API_KEY/DASHSCOPE_API_KEY or pass api_key explicitly."
            )
        self._client = ChatOpenAI(
            model=self.model,
            base_url=self.base_url,
            api_key=token,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

    def complete(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> CompletionResult:
        if not prompt:
            raise ModelInvocationError("Prompt must be non-empty for completion")

        try:
            client = self._client.bind(response_format=response_format) if response_format else self._client
            response = client.invoke(
                [
                    SystemMessage(
                        content="You are a clinical reasoning assistant. Provide concise, well-structured outputs."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
        except Exception as exc:
            raise ModelInvocationError(f"LLM API request failed: {exc}") from exc

        text = _extract_text(response)
        prompt_tokens, completion_tokens, total_tokens = _extract_token_usage(response)
        return CompletionResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            model=self.model,
        )


@dataclass
class VLLMLanguageModel(LanguageModelClient):
    """Direct HTTP client that targets a self-hosted vLLM OpenAI-compatible server."""

    endpoint: str
    model: str
    api_key: Optional[str] = None
    temperature: float = 0.2
    max_tokens: int = 8192
    timeout: int = 60
    chat_template: str | None = None
    extra_params: dict[str, Any] | None = None
    use_chat_completion: bool = False
    _chat_unavailable: bool = field(init=False, default=False)
    _endpoint_chat_blocklist: ClassVar[dict[str, bool]] = {}

    def complete(self, prompt: str, *, response_format: dict[str, Any] | None = None) -> CompletionResult:
        if not self.endpoint:
            raise ModelInvocationError("VLLM endpoint is not configured.")
        if not prompt:
            raise ModelInvocationError("Prompt must be non-empty for completion")

        if (self.use_chat_completion or self.chat_template) and not self._chat_unavailable:
            try:
                return self._complete_with_chat(prompt, response_format)
            except ModelInvocationError:
                if not self.chat_template:
                    self._disable_chat_for_endpoint()
                    return self._complete_with_prompt(prompt, response_format)
                raise
        try:
            return self._complete_with_prompt(prompt, response_format)
        except ModelInvocationError:
            # Some vLLM deployments only implement chat completions. Fall back automatically.
            try:
                return self._complete_with_chat(prompt, response_format)
            except ModelInvocationError:
                raise

    def __post_init__(self) -> None:
        endpoint_key = self._normalize_endpoint()
        self._chat_unavailable = self._endpoint_chat_blocklist.get(endpoint_key, False)

    def _normalize_endpoint(self) -> str:
        return (self.endpoint or "").rstrip("/")

    def _disable_chat_for_endpoint(self) -> None:
        self._chat_unavailable = True
        endpoint_key = self._normalize_endpoint()
        if endpoint_key:
            self._endpoint_chat_blocklist[endpoint_key] = True

    def _complete_with_chat(self, prompt: str, response_format: dict[str, Any] | None) -> CompletionResult:
        url = self._resolve_url(chat_endpoint=True)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a clinical reasoning assistant. Provide concise, well-structured outputs.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if response_format:
            payload["response_format"] = response_format
        if self.chat_template:
            payload["apply_chat_template"] = True
            payload["chat_template"] = self.chat_template
        if self.extra_params:
            payload.update(self.extra_params)

        data = self._post(url, payload)
        text = _extract_chat_response(data)
        usage = data.get("usage") or {}
        return CompletionResult(
            text=text,
            prompt_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
            completion_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            model=self.model,
        )

    def _complete_with_prompt(self, prompt: str, response_format: dict[str, Any] | None) -> CompletionResult:
        url = self._resolve_url(chat_endpoint=False)
        augmented_prompt = self._render_prompt(self._inject_response_format(prompt, response_format))
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": augmented_prompt,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if self.extra_params:
            payload.update(self.extra_params)

        data = self._post(url, payload)
        text = _extract_completion_text(data)
        usage = data.get("usage") or {}
        return CompletionResult(
            text=text,
            prompt_tokens=usage.get("prompt_tokens") or usage.get("input_tokens"),
            completion_tokens=usage.get("completion_tokens") or usage.get("output_tokens"),
            total_tokens=usage.get("total_tokens"),
            model=self.model,
        )

    def _inject_response_format(self, prompt: str, response_format: dict[str, Any] | None) -> str:
        if not response_format:
            return prompt
        if response_format.get("type") == "json_object":
            return f"{prompt}\n\nRespond with a single valid JSON object and no additional text."
        return prompt

    def _render_prompt(self, user_prompt: str) -> str:
        system_prompt = "You are a clinical reasoning assistant. Provide concise, well-structured outputs."
        return f"{system_prompt}\n\nUser:\n{user_prompt}\n\nAssistant:"

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
        except requests.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else ""
            status = exc.response.status_code if exc.response is not None else "?"
            raise ModelInvocationError(f"VLLM request failed ({status}): {detail}") from exc
        except requests.RequestException as exc:
            raise ModelInvocationError(f"VLLM request failed: {exc}") from exc
        try:
            return resp.json()
        except ValueError as exc:
            raise ModelInvocationError(f"Invalid JSON from VLLM: {exc}") from exc

    def _resolve_url(self, *, chat_endpoint: bool) -> str:
        base = self.endpoint.rstrip("/")
        if chat_endpoint:
            if base.endswith("/chat/completions"):
                return base
            if base.endswith("/completions"):
                return f"{base}/chat/completions"
            if base.endswith("/v1"):
                return f"{base}/chat/completions"
            return f"{base}/v1/chat/completions"
        if base.endswith("/completions"):
            return base
        if base.endswith("/chat/completions"):
            return base.rsplit("/chat", 1)[0] + "/completions"
        if base.endswith("/v1"):
            return f"{base}/completions"
        return f"{base}/v1/completions"


def _extract_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
        return " ".join(part.strip() for part in parts if part)
    return str(response).strip()


def _extract_token_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    metadata = getattr(response, "response_metadata", None) or {}
    usage = metadata.get("token_usage") or {}
    prompt_tokens = usage.get("prompt_tokens") or usage.get("input_tokens")
    completion_tokens = usage.get("completion_tokens") or usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")
    return prompt_tokens, completion_tokens, total_tokens


def _extract_chat_response(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
            return " ".join(part.strip() for part in parts if part)
    text = choice.get("text")
    return str(text or "").strip()


def _extract_completion_text(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    text = choice.get("text")
    if isinstance(text, str):
        return text.strip()
    message = choice.get("message")
    if isinstance(message, dict):
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [part.get("text", "") if isinstance(part, dict) else str(part) for part in content]
            return " ".join(part.strip() for part in parts if part)
    return ""

"""OpenAI-compatible Chat Completions client with tool calling."""

from __future__ import annotations

import json
from typing import Any

import httpx

from llm.base import LLMClient, LLMError, LLMResponse, ToolCall


class OpenAICompatibleClient(LLMClient):
    """Client for any OpenAI-compatible /v1/chat/completions endpoint."""

    provider_name = "openai"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        timeout: float = 60.0,
    ) -> None:
        if not base_url:
            raise LLMError("LLM_BASE_URL is required for 'openai' provider.")
        if not model:
            raise LLMError("LLM_MODEL is required for 'openai' provider.")
        if not api_key:
            raise LLMError("LLM_API_KEY is required for 'openai' provider.")

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, headers=headers, json=payload)
        except Exception as exc:
            raise LLMError(f"OpenAI-compatible request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMError(
                f"OpenAI-compatible endpoint returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except Exception as exc:
            raise LLMError(f"Unexpected OpenAI-compatible response format: {exc}") from exc

        content = msg.get("content") or ""
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"Model returned invalid JSON arguments for tool '{fn.get('name')}': {exc}"
                    ) from exc
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}

            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args,
                )
            )

        return LLMResponse(content=content, tool_calls=parsed_calls, raw=data)

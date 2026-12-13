"""Local Ollama /api/chat client with tool calling support."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from llm.base import LLMClient, LLMError, LLMResponse, ToolCall


class OllamaClient(LLMClient):
    """Client for a local Ollama server via /api/chat."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1",
        timeout: float = 120.0,
    ) -> None:
        if not model:
            raise LLMError("LLM_MODEL is required for 'ollama' provider.")
        self.base_url = (base_url or "http://localhost:11434").rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        url = f"{self.base_url}/api/chat"
        ollama_msgs = []
        for m in messages:
            msg_copy = {"role": m["role"], "content": m.get("content") or ""}
            if "tool_calls" in m:
                msg_copy["tool_calls"] = m["tool_calls"]
            ollama_msgs.append(msg_copy)

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": ollama_msgs,
            "stream": False,
            "options": {"temperature": 0.0},
        }
        if tools:
            payload["tools"] = tools

        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload)
        except Exception as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc

        if resp.status_code >= 400:
            raise LLMError(
                f"Ollama returned HTTP {resp.status_code}: {resp.text[:300]}"
            )

        try:
            data = resp.json()
            msg = data["message"]
        except Exception as exc:
            raise LLMError(f"Unexpected Ollama response format: {exc}") from exc

        content = msg.get("content") or ""
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            parsed_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"ollama_call_{idx}"),
                    name=str(fn.get("name", "")),
                    arguments=args,
                )
            )

        # Fallback: parse inline JSON tool call if a local model emits JSON text instead of structured tool_calls.
        if not parsed_calls and content.strip().startswith("{"):
            match = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if match:
                try:
                    obj = json.loads(match.group(0))
                    if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                        parsed_calls.append(
                            ToolCall(
                                id="ollama_fallback_0",
                                name=str(obj["name"]),
                                arguments=dict(obj["arguments"] or {}),
                            )
                        )
                        content = ""
                except json.JSONDecodeError:
                    pass

        return LLMResponse(content=content, tool_calls=parsed_calls, raw=data)

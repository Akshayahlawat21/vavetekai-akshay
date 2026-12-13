"""Tests for bounded retries on simulated tool and LLM failures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.agent import NavigationAgent
from agent.models import ToolExecutionError, validate_result_against_schema
from llm.base import LLMClient, LLMError, LLMResponse
from llm.stub_client import StubLLMClient


def test_transient_tool_failure_recovers_within_3_retries(tmp_path: Path) -> None:
    calls = {"generate_routes": 0}

    def flaky_interceptor(name: str, args: dict[str, Any]) -> None:
        if name == "generate_routes":
            calls["generate_routes"] += 1
            if calls["generate_routes"] <= 2:
                raise ToolExecutionError("Simulated transient planner timeout")

    log_path = tmp_path / "retry_ok.jsonl"
    agent = NavigationAgent(
        llm_client=StubLLMClient(),
        log_path=log_path,
        max_tool_retries=3,
        tool_interceptor=flaky_interceptor,
    )
    res = agent.run("datasets/case_a.json", "Find three routes and recommend the shortest.")
    validate_result_against_schema(res)
    assert res["status"] == "ok"

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    retries = [e for e in events if e["event"] == "tool_retry"]
    assert len(retries) == 2


def test_persistent_tool_failure_stops_after_3_retries(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def always_fail(name: str, args: dict[str, Any]) -> None:
        if name == "generate_routes":
            attempts["count"] += 1
            raise ToolExecutionError("Persistent simulator crash")

    log_path = tmp_path / "retry_fail.jsonl"
    agent = NavigationAgent(
        llm_client=StubLLMClient(),
        log_path=log_path,
        max_tool_retries=3,
        tool_interceptor=always_fail,
    )
    res = agent.run("datasets/case_a.json", "Find three routes and recommend the shortest.")
    validate_result_against_schema(res)
    assert res["status"] == "error"
    assert res["error"]["code"] == "TOOL_FAILURE"
    assert attempts["count"] == 4  # 1 initial call + 3 retries

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    retries = [e for e in events if e["event"] == "tool_retry"]
    assert len(retries) == 3


class _AlwaysFailingLLM(LLMClient):
    provider_name = "failing-llm"

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.calls += 1
        raise LLMError("Simulated upstream 503 error")


def test_persistent_llm_failure_bounded_retries(tmp_path: Path) -> None:
    failing_llm = _AlwaysFailingLLM()
    agent = NavigationAgent(
        llm_client=failing_llm,
        log_path=tmp_path / "llm_fail.jsonl",
        max_llm_retries=3,
    )
    res = agent.run("datasets/case_a.json", "Find three routes.")
    validate_result_against_schema(res)
    assert res["status"] == "error"
    assert res["error"]["code"] == "LLM_FAILURE"
    assert failing_llm.calls == 4  # 1 initial + 3 retries

"""Tests for proven infeasibility vs unproved budget exhaustion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent.agent import NavigationAgent
from agent.models import validate_result_against_schema
from llm.base import LLMClient, LLMResponse, ToolCall
from llm.stub_client import StubLLMClient


def test_case_c_proven_infeasible(tmp_path: Path) -> None:
    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "c.jsonl")
    res = agent.run("datasets/case_c.json", "Find three routes and recommend the shortest.")
    validate_result_against_schema(res)

    assert res["status"] == "infeasible"
    assert res["routes"] == []
    assert res["recommended_route_id"] is None
    assert res["shortfall"]["kind"] == "proven"
    assert res["shortfall"]["code"] == "WALL_SEPARATES_START_GOAL"


def test_start_inside_clearance_proven_infeasible(tmp_path: Path) -> None:
    scene = {
        "id": "BAD_START",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
        "start": [4.2, 5, 2],  # Inside obstacle O1
        "goal": [9, 5, 2],
        "max_altitude": 9,
        "max_distance": 30,
        "clearance": 0.5,
        "obstacles": [{"id": "O1", "min": [4, 3, 0], "max": [6, 7, 5]}],
        "preference": "shortest",
    }
    p = tmp_path / "bad_start.json"
    p.write_text(json.dumps(scene), encoding="utf-8")

    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "bs.jsonl")
    res = agent.run(p, "Find three routes.")
    validate_result_against_schema(res)
    assert res["status"] == "infeasible"
    assert res["shortfall"]["kind"] == "proven"
    assert res["shortfall"]["code"] == "START_OR_GOAL_INVALID"


def test_distance_limit_shorter_than_straight_line(tmp_path: Path) -> None:
    scene = {
        "id": "SHORT_DIST",
        "bounds": {"min": [0, 0, 0], "max": [10, 10, 10]},
        "start": [1, 5, 2],
        "goal": [9, 5, 2],
        "max_altitude": 9,
        "max_distance": 5.0,  # Straight line is 8.0 m
        "clearance": 0.5,
        "obstacles": [],
        "preference": "shortest",
    }
    p = tmp_path / "short_dist.json"
    p.write_text(json.dumps(scene), encoding="utf-8")

    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "sd.jsonl")
    res = agent.run(p, "Find three routes.")
    validate_result_against_schema(res)
    assert res["status"] == "infeasible"
    assert res["shortfall"]["kind"] == "proven"
    assert res["shortfall"]["code"] == "DISTANCE_LIMIT"


class _ExhaustingDirectOnlyStub(LLMClient):
    """Calls 'direct' 12 times on Case A without proving infeasibility -> must return not_found."""

    provider_name = "stub-exhaust"

    def __init__(self) -> None:
        self.turn = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.turn += 1
        if self.turn <= 24:
            if self.turn % 2 == 1:
                return LLMResponse(
                    tool_calls=[ToolCall(f"g{self.turn}", "generate_routes", {"strategy": "direct"})]
                )
            return LLMResponse(tool_calls=[ToolCall(f"v{self.turn}", "validate_routes", {})])
        return LLMResponse(content="Could not find valid routes within budget.")


def test_honesty_rule_not_found_when_unproven(tmp_path: Path) -> None:
    agent = NavigationAgent(
        llm_client=_ExhaustingDirectOnlyStub(), log_path=tmp_path / "nf.jsonl"
    )
    res = agent.run("datasets/case_a.json", "Find three routes.")
    validate_result_against_schema(res)
    assert res["status"] == "not_found"
    assert res["attempts"] == 12
    assert res["shortfall"]["kind"] == "budget_exhausted"

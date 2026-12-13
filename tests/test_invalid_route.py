"""Tests for deterministic segment-level validation and invalid-route retry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.agent import NavigationAgent
from agent.models import validate_result_against_schema
from llm.base import LLMClient, LLMResponse, ToolCall
from tools.geometry import routes_are_distinct
from tools.route_validator import validate_route
from tools.scene_loader import load_scene_file


def test_segment_through_obstacle_rejected() -> None:
    scene = load_scene_file("datasets/case_a.json")
    # Start and goal are both outside O1, but direct segment passes right through O1.
    outcome = validate_route([[1, 5, 2], [9, 5, 2]], scene)
    assert not outcome.valid
    assert "obstacle_clearance" in outcome.failed_checks


def test_clearance_tolerance_boundary() -> None:
    scene = load_scene_file("datasets/case_a.json")
    # O1 is y=[3, 7], x=[4, 6], z=[0, 5], clearance=0.5.
    # Path at y=7.5 has exact distance 0.500000 to O1 -> valid!
    exact = validate_route(
        [[1, 5, 2], [3.0, 7.5, 2], [7.0, 7.5, 2], [9, 5, 2]], scene
    )
    assert exact.valid
    assert exact.min_clearance_m == 0.5

    # Within 1e-6 tolerance (0.5 - 5e-7) -> valid!
    within_tol = validate_route(
        [[1, 5, 2], [3.0, 7.5 - 5e-7, 2], [7.0, 7.5 - 5e-7, 2], [9, 5, 2]], scene
    )
    assert within_tol.valid

    # Violates beyond 1e-6 tolerance (0.5 - 5e-6) -> invalid!
    violates = validate_route(
        [[1, 5, 2], [3.0, 7.5 - 5e-6, 2], [7.0, 7.5 - 5e-6, 2], [9, 5, 2]], scene
    )
    assert not violates.valid
    assert "obstacle_clearance" in violates.failed_checks


def test_altitude_bounds_distance_and_max_waypoints() -> None:
    scene = load_scene_file("datasets/case_b.json")  # max_altitude = 4

    # Altitude violation
    high = validate_route([[1, 5, 2], [5, 8.5, 4.5], [9, 5, 2]], scene)
    assert not high.valid
    assert "altitude" in high.failed_checks

    # Bounds violation
    oob = validate_route([[1, 5, 2], [5, 10.5, 2], [9, 5, 2]], scene)
    assert not oob.valid
    assert "bounds" in oob.failed_checks

    # Distance violation (> 30 m)
    too_long = validate_route(
        [[1, 5, 2], [1, 10, 2], [9, 10, 2], [9, 0.5, 2], [1, 0.5, 2], [1, 10, 2], [9, 5, 2]],
        scene,
    )
    assert not too_long.valid
    assert "distance" in too_long.failed_checks

    # > 30 waypoints rejected
    many_wps = [[1 + i * (8 / 30), 8.5, 2] for i in range(31)]
    many_wps[0] = [1, 5, 2]
    many_wps[-1] = [9, 5, 2]
    over_30 = validate_route(many_wps, scene)
    assert not over_30.valid


def test_distinctness_002m_sampling() -> None:
    r1 = [[1, 5, 2], [3.4, 7.6, 2], [6.6, 7.6, 2], [9, 5, 2]]
    wiggle = [[1, 5, 2], [3.4, 8.2, 2], [6.6, 8.2, 2], [9, 5, 2]]  # 0.6 m offset -> NOT distinct
    far = [[1, 5, 2], [3.4, 2.2, 2], [6.6, 2.2, 2], [9, 5, 2]]  # > 5 m offset -> distinct

    assert not routes_are_distinct(r1, wiggle, threshold=1.5, step=0.02)
    assert routes_are_distinct(r1, far, threshold=1.5, step=0.02)


class _RetryAfterInvalidStubLLM(LLMClient):
    """Stub that first forces a 'direct' attempt (rejected), then switches to visibility_graph."""

    provider_name = "stub-retry"

    def __init__(self) -> None:
        self.step = 0

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.step += 1
        if self.step == 1:
            return LLMResponse(tool_calls=[ToolCall("c1", "generate_routes", {"strategy": "direct"})])
        if self.step == 2:
            return LLMResponse(tool_calls=[ToolCall("c2", "validate_routes", {})])
        if self.step == 3:
            return LLMResponse(
                tool_calls=[
                    ToolCall("c3", "generate_routes", {"strategy": "visibility_graph", "max_candidates": 3})
                ]
            )
        if self.step == 4:
            return LLMResponse(tool_calls=[ToolCall("c4", "validate_routes", {})])
        if self.step == 5:
            return LLMResponse(tool_calls=[ToolCall("c5", "rank_routes", {})])
        return LLMResponse(content="R1 is recommended after rejecting direct route X1.")


def test_agent_rejects_invalid_route_and_retries(tmp_path: Path) -> None:
    agent = NavigationAgent(
        llm_client=_RetryAfterInvalidStubLLM(),
        log_path=tmp_path / "events.jsonl",
    )
    res = agent.run("datasets/case_a.json", "Find three routes and recommend the shortest.")
    validate_result_against_schema(res)
    assert res["status"] == "ok"
    assert len(res["rejected_routes"]) >= 1
    assert "obstacle_clearance" in res["rejected_routes"][0]["failed_checks"]
    assert res["attempts"] == 2

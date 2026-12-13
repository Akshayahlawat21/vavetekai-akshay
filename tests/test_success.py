"""Tests for successful 3D navigation, multi-turn sessions, ranking, and provider config."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.agent import NavigationAgent
from agent.models import ValidatedRoute, validate_result_against_schema
from llm.factory import create_llm_client
from llm.ollama_client import OllamaClient
from llm.openai_client import OpenAICompatibleClient
from llm.stub_client import StubLLMClient
from run import main as cli_main
from tools.geometry import routes_are_distinct
from tools.route_ranker import rank_routes
from tools.route_validator import validate_route
from tools.scene_loader import load_scene_file


def test_case_a_end_to_end_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    out_file = tmp_path / "result_A.json"
    log_file = tmp_path / "events.jsonl"

    exit_code = cli_main(
        [
            "--scene",
            "datasets/case_a.json",
            "--request",
            "Find three routes and recommend the shortest.",
            "--out",
            str(out_file),
            "--log",
            str(log_file),
        ]
    )
    assert exit_code == 0
    assert out_file.exists()

    result = json.loads(out_file.read_text(encoding="utf-8"))
    validate_result_against_schema(result)

    assert result["status"] == "ok"
    assert result["preference"] == "shortest"
    assert len(result["routes"]) == 3
    assert result["recommended_route_id"] == "R1"
    assert 1 <= result["attempts"] <= 12
    assert result["rejected_routes"]  # Direct route through O1 rejected on attempt 1

    scene = load_scene_file("datasets/case_a.json")
    for r in result["routes"]:
        assert validate_route(r["waypoints"], scene).valid

    # Verify pairwise >= 1.5 m distinctness
    wps = [r["waypoints"] for r in result["routes"]]
    assert routes_are_distinct(wps[0], wps[1], threshold=1.5, step=0.02)
    assert routes_are_distinct(wps[0], wps[2], threshold=1.5, step=0.02)
    assert routes_are_distinct(wps[1], wps[2], threshold=1.5, step=0.02)

    # Shortest ranked first
    assert result["routes"][0]["length_m"] <= result["routes"][1]["length_m"] + 0.001


def test_case_b_multi_turn_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    session_file = tmp_path / "session.json"
    log_file = tmp_path / "events.jsonl"
    out_a = tmp_path / "res_a.json"
    out_b = tmp_path / "res_b.json"
    out_b_clr = tmp_path / "res_b_clr.json"

    # Turn 1: Case A
    assert (
        cli_main(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Find three routes and recommend the shortest.",
                "--out",
                str(out_a),
                "--session",
                str(session_file),
                "--log",
                str(log_file),
            ]
        )
        == 0
    )

    # Turn 2: Switch to Case B obstacles + altitude 4 m, retain distance/clearance/preference
    assert (
        cli_main(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Use case B obstacles and limit altitude to 4 m.",
                "--out",
                str(out_b),
                "--session",
                str(session_file),
                "--log",
                str(log_file),
            ]
        )
        == 0
    )
    res_b = json.loads(out_b.read_text(encoding="utf-8"))
    validate_result_against_schema(res_b)
    assert res_b["status"] in ("ok", "partial")
    assert res_b["preference"] == "shortest"
    assert res_b["constraints_applied"]["max_altitude"] == 4.0
    assert res_b["constraints_applied"]["max_distance"] == 30.0
    assert res_b["constraints_applied"]["clearance"] == 0.5
    assert res_b["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]

    scene_b = load_scene_file("datasets/case_b.json")
    for r in res_b["routes"]:
        assert validate_route(r["waypoints"], scene_b).valid

    # Turn 3: Switch preference to greatest clearance while keeping Case B constraints
    assert (
        cli_main(
            [
                "--scene",
                "datasets/case_a.json",
                "--request",
                "Now find the route with the greatest clearance among the feasible routes.",
                "--out",
                str(out_b_clr),
                "--session",
                str(session_file),
                "--log",
                str(log_file),
            ]
        )
        == 0
    )
    res_b_clr = json.loads(out_b_clr.read_text(encoding="utf-8"))
    validate_result_against_schema(res_b_clr)
    assert res_b_clr["status"] in ("ok", "partial")
    assert res_b_clr["preference"] == "clearance"
    assert res_b_clr["constraints_applied"]["max_altitude"] == 4.0
    assert res_b_clr["constraints_applied"]["obstacle_ids"] == ["O1", "O2"]
    assert res_b_clr["routes"][0]["min_clearance_m"] >= 2.0


def test_arbitrary_custom_scene_not_hardcoded(tmp_path: Path) -> None:
    custom_scene = {
        "id": "CUSTOM_1",
        "bounds": {"min": [0, 0, 0], "max": [12, 12, 8]},
        "start": [1, 6, 3],
        "goal": [11, 6, 3],
        "max_altitude": 7.5,
        "max_distance": 35,
        "clearance": 0.4,
        "obstacles": [
            {"id": "B1", "min": [4, 4, 0], "max": [5.5, 8, 5]},
            {"id": "B2", "min": [7, 2, 1], "max": [8.5, 6, 7]},
        ],
        "preference": "shortest",
    }
    scene_file = tmp_path / "custom.json"
    scene_file.write_text(json.dumps(custom_scene), encoding="utf-8")

    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "log.jsonl")
    res = agent.run(scene_path=scene_file, request="Find three routes and recommend the shortest.")
    validate_result_against_schema(res)
    assert res["status"] in ("ok", "partial")
    assert len(res["routes"]) >= 1
    parsed = load_scene_file(scene_file)
    for r in res["routes"]:
        assert validate_route(r["waypoints"], parsed).valid


def test_ranking_tie_breakers() -> None:
    r_a = ValidatedRoute(
        id="A",
        rank=1,
        waypoints=[[0, 0, 0], [5, 1, 0], [10, 0, 0]],
        length_m=10.0005,
        min_clearance_m=1.0,
    )
    r_b = ValidatedRoute(
        id="B",
        rank=1,
        waypoints=[[0, 0, 0], [5, 2, 0], [10, 0, 0]],
        length_m=10.0000,
        min_clearance_m=1.5,
    )
    ranked = rank_routes([r_a, r_b], preference="shortest")
    # Length diff is 0.0005 <= 0.001 m tie -> higher clearance wins!
    assert ranked[0].min_clearance_m == 1.5


def test_provider_selection_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    assert isinstance(create_llm_client(), StubLLMClient)

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_API_KEY", "test-key-placeholder")
    assert isinstance(create_llm_client(), OpenAICompatibleClient)

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("LLM_MODEL", "llama3.1")
    assert isinstance(create_llm_client(), OllamaClient)

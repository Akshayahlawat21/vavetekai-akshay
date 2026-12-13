"""Tests for graceful handling of malformed scene files and bad inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.agent import NavigationAgent
from agent.models import validate_result_against_schema
from llm.stub_client import StubLLMClient
from run import main as cli_main


def test_missing_scene_file_returns_error_and_exit_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "stub")
    out_file = tmp_path / "err_missing.json"
    code = cli_main(
        [
            "--scene",
            str(tmp_path / "does_not_exist.json"),
            "--request",
            "Find three routes.",
            "--out",
            str(out_file),
            "--log",
            str(tmp_path / "log.jsonl"),
        ]
    )
    assert code == 0
    res = json.loads(out_file.read_text(encoding="utf-8"))
    validate_result_against_schema(res)
    assert res["status"] == "error"
    assert res["error"]["code"] == "MALFORMED_INPUT"
    assert res["routes"] == []
    assert res["recommended_route_id"] is None


def test_corrupted_json_and_invalid_fields(tmp_path: Path) -> None:
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "log.jsonl")
    res1 = agent.run(bad_json, "Find routes.")
    validate_result_against_schema(res1)
    assert res1["status"] == "error"
    assert res1["error"]["code"] == "MALFORMED_INPUT"

    # Invalid bounds & negative clearance
    bad_schema = tmp_path / "bad_bounds.json"
    bad_schema.write_text(
        json.dumps(
            {
                "id": "BAD",
                "bounds": {"min": [10, 0, 0], "max": [5, 10, 10]},
                "start": [1, 5, 2],
                "goal": [9, 5, 2],
                "max_altitude": 9,
                "max_distance": 30,
                "clearance": -0.5,
                "obstacles": [],
            }
        ),
        encoding="utf-8",
    )
    res2 = agent.run(bad_schema, "Find routes.")
    validate_result_against_schema(res2)
    assert res2["status"] == "error"
    assert res2["error"]["code"] == "MALFORMED_INPUT"


def test_empty_request_returns_malformed_input(tmp_path: Path) -> None:
    agent = NavigationAgent(llm_client=StubLLMClient(), log_path=tmp_path / "log.jsonl")
    res = agent.run("datasets/case_a.json", "   ")
    validate_result_against_schema(res)
    assert res["status"] == "error"
    assert res["error"]["code"] == "MALFORMED_INPUT"

"""Data models and JSON schema validation for the 3D navigation agent."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal, Optional

import jsonschema

Point3D = list[float]
PreferenceType = Literal["shortest", "clearance"]
StatusType = Literal["ok", "partial", "infeasible", "not_found", "error"]


class MalformedInputError(Exception):
    """Raised when a scene file, constraint update, or request is invalid."""


class ToolExecutionError(Exception):
    """Raised when a deterministic tool encounters an execution failure."""


@dataclass(frozen=True)
class Bounds3D:
    min: Point3D
    max: Point3D

    def to_dict(self) -> dict[str, Point3D]:
        return {"min": list(self.min), "max": list(self.max)}


@dataclass(frozen=True)
class Obstacle:
    id: str
    min: Point3D
    max: Point3D

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "min": list(self.min), "max": list(self.max)}


@dataclass
class SceneConstraints:
    scene_id: str
    bounds: Bounds3D
    start: Point3D
    goal: Point3D
    max_altitude: float
    max_distance: float
    clearance: float
    obstacles: list[Obstacle]
    preference: PreferenceType = "shortest"

    def to_constraints_applied(self) -> dict[str, Any]:
        return {
            "start": [round(float(x), 6) for x in self.start],
            "goal": [round(float(x), 6) for x in self.goal],
            "max_altitude": float(self.max_altitude),
            "max_distance": float(self.max_distance),
            "clearance": float(self.clearance),
            "obstacle_ids": [obs.id for obs in self.obstacles],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.scene_id,
            "bounds": self.bounds.to_dict(),
            "start": list(self.start),
            "goal": list(self.goal),
            "max_altitude": float(self.max_altitude),
            "max_distance": float(self.max_distance),
            "clearance": float(self.clearance),
            "obstacles": [obs.to_dict() for obs in self.obstacles],
            "preference": self.preference,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneConstraints":
        return cls(
            scene_id=str(data["id"]),
            bounds=Bounds3D(
                min=[float(v) for v in data["bounds"]["min"]],
                max=[float(v) for v in data["bounds"]["max"]],
            ),
            start=[float(v) for v in data["start"]],
            goal=[float(v) for v in data["goal"]],
            max_altitude=float(data["max_altitude"]),
            max_distance=float(data["max_distance"]),
            clearance=float(data["clearance"]),
            obstacles=[
                Obstacle(
                    id=str(obs["id"]),
                    min=[float(v) for v in obs["min"]],
                    max=[float(v) for v in obs["max"]],
                )
                for obs in data["obstacles"]
            ],
            preference=data.get("preference", "shortest"),
        )


@dataclass
class ValidatedRoute:
    id: str
    rank: int
    waypoints: list[Point3D]
    length_m: float
    min_clearance_m: float
    validation: dict[str, Any] = field(
        default_factory=lambda: {
            "status": "valid",
            "checks": {
                "obstacle_clearance": True,
                "bounds": True,
                "altitude": True,
                "distance": True,
            },
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "rank": int(self.rank),
            "waypoints": [[round(float(c), 4) for c in wp] for wp in self.waypoints],
            "length_m": round(float(self.length_m), 3),
            "min_clearance_m": round(float(self.min_clearance_m), 3),
            "validation": self.validation,
        }


@dataclass
class RejectedRoute:
    id: str
    waypoints: list[Point3D]
    failed_checks: list[str]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "waypoints": [[round(float(c), 4) for c in wp] for wp in self.waypoints],
            "failed_checks": list(self.failed_checks),
        }


@dataclass
class Shortfall:
    kind: Literal["proven", "budget_exhausted"]
    code: Literal[
        "WALL_SEPARATES_START_GOAL",
        "START_OR_GOAL_INVALID",
        "DISTANCE_LIMIT",
        "FEWER_DISTINCT_ROUTES_EXIST",
        "SEARCH_BUDGET_EXHAUSTED",
        "OTHER",
    ]
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "code": self.code, "reason": self.reason}


@dataclass
class ErrorInfo:
    code: Literal["MALFORMED_INPUT", "TOOL_FAILURE", "LLM_FAILURE", "OTHER"]
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


def validate_result_against_schema(
    result: dict[str, Any], schema_path: Optional[Path] = None
) -> None:
    """Validate a result dictionary against schema/result.schema.json."""
    if schema_path is None:
        schema_path = Path(__file__).resolve().parent.parent / "schema" / "result.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=result, schema=schema)

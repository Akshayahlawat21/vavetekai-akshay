"""Scene JSON loader, validator, and case name resolver."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from agent.models import Bounds3D, MalformedInputError, Obstacle, SceneConstraints


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _parse_point3d(val: Any, field_name: str) -> list[float]:
    if not isinstance(val, list) or len(val) != 3:
        raise MalformedInputError(f"Field '{field_name}' must be a 3-element coordinate list.")
    coords: list[float] = []
    for idx, item in enumerate(val):
        if not _is_real_number(item):
            raise MalformedInputError(
                f"Coordinate '{field_name}[{idx}]' must be a finite number."
            )
        coords.append(float(item))
    return coords


def validate_and_parse_scene(data: Any) -> SceneConstraints:
    """Validate raw scene JSON dict and return SceneConstraints."""
    if not isinstance(data, dict):
        raise MalformedInputError("Scene JSON root must be an object.")

    required = [
        "id",
        "bounds",
        "start",
        "goal",
        "max_altitude",
        "max_distance",
        "clearance",
        "obstacles",
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise MalformedInputError(f"Missing required scene fields: {', '.join(missing)}.")

    scene_id = data["id"]
    if not isinstance(scene_id, str) or not scene_id.strip():
        raise MalformedInputError("Field 'id' must be a non-empty string.")

    bounds_raw = data["bounds"]
    if not isinstance(bounds_raw, dict) or "min" not in bounds_raw or "max" not in bounds_raw:
        raise MalformedInputError("Field 'bounds' must be an object with 'min' and 'max'.")
    bmin = _parse_point3d(bounds_raw["min"], "bounds.min")
    bmax = _parse_point3d(bounds_raw["max"], "bounds.max")
    for axis in range(3):
        if bmin[axis] > bmax[axis]:
            raise MalformedInputError(
                f"Invalid bounds: bounds.min[{axis}] ({bmin[axis]}) > bounds.max[{axis}] ({bmax[axis]})."
            )

    start = _parse_point3d(data["start"], "start")
    goal = _parse_point3d(data["goal"], "goal")

    for num_field in ("max_altitude", "max_distance", "clearance"):
        if not _is_real_number(data[num_field]):
            raise MalformedInputError(f"Field '{num_field}' must be a finite number.")

    max_altitude = float(data["max_altitude"])
    max_distance = float(data["max_distance"])
    clearance = float(data["clearance"])

    if max_distance <= 0:
        raise MalformedInputError("Field 'max_distance' must be greater than 0.")
    if clearance < 0:
        raise MalformedInputError("Field 'clearance' must be >= 0.")

    obstacles_raw = data["obstacles"]
    if not isinstance(obstacles_raw, list):
        raise MalformedInputError("Field 'obstacles' must be a list.")

    obstacles: list[Obstacle] = []
    for idx, obs in enumerate(obstacles_raw):
        if not isinstance(obs, dict):
            raise MalformedInputError(f"Obstacle at index {idx} must be an object.")
        obs_id = obs.get("id")
        if not isinstance(obs_id, str) or not obs_id.strip():
            raise MalformedInputError(f"Obstacle at index {idx} must have a non-empty 'id'.")
        if "min" not in obs or "max" not in obs:
            raise MalformedInputError(f"Obstacle '{obs_id}' must define 'min' and 'max'.")
        omin = _parse_point3d(obs["min"], f"obstacles[{idx}].min")
        omax = _parse_point3d(obs["max"], f"obstacles[{idx}].max")
        for axis in range(3):
            if omin[axis] > omax[axis]:
                raise MalformedInputError(
                    f"Obstacle '{obs_id}' has min[{axis}] > max[{axis}]."
                )
        obstacles.append(Obstacle(id=obs_id, min=omin, max=omax))

    preference = data.get("preference", "shortest")
    if preference not in ("shortest", "clearance"):
        raise MalformedInputError("Field 'preference' must be 'shortest' or 'clearance'.")

    return SceneConstraints(
        scene_id=scene_id,
        bounds=Bounds3D(min=bmin, max=bmax),
        start=start,
        goal=goal,
        max_altitude=max_altitude,
        max_distance=max_distance,
        clearance=clearance,
        obstacles=obstacles,
        preference=preference,
    )


def load_scene_file(scene_path: str | Path) -> SceneConstraints:
    """Load and validate a scene JSON file from disk."""
    path = Path(scene_path)
    if not path.exists() or not path.is_file():
        raise MalformedInputError(f"Scene file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MalformedInputError(f"Malformed JSON in scene file '{path}': {exc}") from exc
    return validate_and_parse_scene(raw)


def resolve_case_reference(case_ref: str, base_scene_path: str | Path) -> Path:
    """Resolve a named case like 'Case B' or 'case_b.json' relative to base_scene_path."""
    base_dir = Path(base_scene_path).resolve().parent
    cleaned = case_ref.strip()

    direct = base_dir / cleaned
    if direct.exists() and direct.is_file():
        return direct

    match = re.search(r"case[\s_-]*([a-z0-9]+)", cleaned, flags=re.IGNORECASE)
    if match:
        suffix = match.group(1).lower()
        candidate = base_dir / f"case_{suffix}.json"
        if candidate.exists() and candidate.is_file():
            return candidate

    if not cleaned.lower().endswith(".json"):
        with_ext = base_dir / f"{cleaned.lower().replace(' ', '_')}.json"
        if with_ext.exists() and with_ext.is_file():
            return with_ext

    raise MalformedInputError(
        f"Could not resolve case reference '{case_ref}' in '{base_dir}'."
    )

"""Persistent task and constraint state manager across CLI session calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from agent.models import (
    Bounds3D,
    MalformedInputError,
    Obstacle,
    PreferenceType,
    RejectedRoute,
    SceneConstraints,
    ValidatedRoute,
)
from tools.scene_loader import load_scene_file, resolve_case_reference


class StateManager:
    """Maintains structured planning state across single or multi-turn sessions."""

    def __init__(
        self,
        scene: SceneConstraints,
        base_scene_path: Path,
        session_path: Optional[Path] = None,
    ) -> None:
        self.scene = scene
        self.base_scene_path = base_scene_path
        self.session_path = session_path
        self.valid_routes: list[ValidatedRoute] = []
        self.rejected_routes: list[RejectedRoute] = []
        self.attempts: int = 0
        self.max_attempts: int = 12
        self.history: list[dict[str, Any]] = []
        self.constraints_changed: bool = False

    @classmethod
    def initialize(
        cls,
        scene_path: str | Path,
        session_path: Optional[str | Path] = None,
    ) -> "StateManager":
        """Load initial scene or restore an existing session state."""
        s_path = Path(scene_path)
        sess_path = Path(session_path) if session_path else None

        if sess_path is not None and sess_path.exists():
            try:
                raw = json.loads(sess_path.read_text(encoding="utf-8"))
                scene = SceneConstraints.from_dict(raw["scene"])
                mgr = cls(
                    scene=scene,
                    base_scene_path=Path(raw.get("base_scene_path", str(s_path))),
                    session_path=sess_path,
                )
                mgr.history = list(raw.get("history", []))
                return mgr
            except Exception as exc:
                raise MalformedInputError(
                    f"Malformed session file '{sess_path}': {exc}"
                ) from exc

        scene = load_scene_file(s_path)
        return cls(scene=scene, base_scene_path=s_path, session_path=sess_path)

    def apply_constraint_updates(
        self,
        *,
        case_ref: Optional[str] = None,
        obstacles_from_case: Optional[str] = None,
        preference: Optional[PreferenceType] = None,
        max_altitude: Optional[float] = None,
        max_distance: Optional[float] = None,
        clearance: Optional[float] = None,
        add_obstacles: Optional[list[dict[str, Any]]] = None,
        remove_obstacle_ids: Optional[list[str]] = None,
        start: Optional[list[float]] = None,
        goal: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        """Update only the specified constraints while preserving everything else."""
        changed: list[str] = []

        if case_ref:
            resolved = resolve_case_reference(case_ref, self.base_scene_path)
            loaded = load_scene_file(resolved)
            self.scene.scene_id = loaded.scene_id
            self.scene.obstacles = loaded.obstacles
            self.scene.bounds = loaded.bounds
            self.scene.start = loaded.start
            self.scene.goal = loaded.goal
            changed.append(f"case={case_ref}")

        if obstacles_from_case:
            resolved = resolve_case_reference(obstacles_from_case, self.base_scene_path)
            loaded = load_scene_file(resolved)
            self.scene.scene_id = loaded.scene_id
            self.scene.obstacles = loaded.obstacles
            changed.append(f"obstacles={obstacles_from_case}")

        if preference is not None:
            if preference not in ("shortest", "clearance"):
                raise MalformedInputError(f"Invalid preference '{preference}'.")
            self.scene.preference = preference
            changed.append(f"preference={preference}")

        if max_altitude is not None:
            self.scene.max_altitude = float(max_altitude)
            changed.append(f"max_altitude={self.scene.max_altitude}")

        if max_distance is not None:
            val = float(max_distance)
            if val <= 0:
                raise MalformedInputError("max_distance must be > 0.")
            self.scene.max_distance = val
            changed.append(f"max_distance={self.scene.max_distance}")

        if clearance is not None:
            val = float(clearance)
            if val < 0:
                raise MalformedInputError("clearance must be >= 0.")
            self.scene.clearance = val
            changed.append(f"clearance={self.scene.clearance}")

        if start is not None:
            if len(start) != 3:
                raise MalformedInputError("start must have 3 coordinates.")
            self.scene.start = [float(v) for v in start]
            changed.append(f"start={self.scene.start}")

        if goal is not None:
            if len(goal) != 3:
                raise MalformedInputError("goal must have 3 coordinates.")
            self.scene.goal = [float(v) for v in goal]
            changed.append(f"goal={self.scene.goal}")

        if add_obstacles:
            for obs in add_obstacles:
                omin = [float(v) for v in obs["min"]]
                omax = [float(v) for v in obs["max"]]
                for axis in range(3):
                    if omin[axis] > omax[axis]:
                        raise MalformedInputError(
                            f"Obstacle '{obs.get('id', '?')}' has min[{axis}] > max[{axis}]."
                        )
                self.scene.obstacles.append(
                    Obstacle(id=str(obs["id"]), min=omin, max=omax)
                )
            changed.append(f"added_obstacles={len(add_obstacles)}")

        if remove_obstacle_ids:
            rem = set(remove_obstacle_ids)
            self.scene.obstacles = [o for o in self.scene.obstacles if o.id not in rem]
            changed.append(f"removed_obstacles={sorted(rem)}")

        if changed:
            self.constraints_changed = True

        return {
            "updated": changed,
            "current_constraints": self.scene.to_constraints_applied(),
            "preference": self.scene.preference,
            "scene_id": self.scene.scene_id,
        }

    def save_session(self, last_result: dict[str, Any]) -> None:
        """Persist current structured state to --session file if configured."""
        if self.session_path is None:
            return
        self.session_path.parent.mkdir(parents=True, exist_ok=True)
        self.history.append(
            {
                "request": last_result.get("request"),
                "status": last_result.get("status"),
                "preference": last_result.get("preference"),
                "recommended_route_id": last_result.get("recommended_route_id"),
                "valid_route_count": len(last_result.get("routes", [])),
                "attempts": last_result.get("attempts"),
            }
        )
        payload = {
            "base_scene_path": str(self.base_scene_path),
            "scene": self.scene.to_dict(),
            "last_result": last_result,
            "history": self.history[-20:],
        }
        self.session_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

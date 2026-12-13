"""Deterministic segment-level 3D route validator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

from agent.models import RejectedRoute, SceneConstraints, ValidatedRoute
from tools.geometry import (
    TOL,
    euclidean_distance,
    min_route_clearance,
    point_in_bounds,
    route_length,
    segment_to_box_distance,
)


@dataclass
class ValidationOutcome:
    valid: bool
    checks: dict[str, bool]
    failed_checks: list[str]
    length_m: float
    min_clearance_m: float
    reasons: list[str]


def _is_valid_point(pt: Any) -> bool:
    if not isinstance(pt, (list, tuple)) or len(pt) != 3:
        return False
    return all(
        isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c))
        for c in pt
    )


def validate_route(
    waypoints: Sequence[Sequence[float]], scene: SceneConstraints
) -> ValidationOutcome:
    """Validate an entire route (waypoints and continuous straight segments)."""
    reasons: list[str] = []
    checks = {
        "obstacle_clearance": True,
        "bounds": True,
        "altitude": True,
        "distance": True,
    }

    if not isinstance(waypoints, (list, tuple)) or len(waypoints) < 2 or len(waypoints) > 30:
        reasons.append(
            f"Waypoint count must be between 2 and 30 (got {len(waypoints) if isinstance(waypoints, (list, tuple)) else 'invalid'})."
        )
        checks["bounds"] = False
        return ValidationOutcome(
            valid=False,
            checks=checks,
            failed_checks=["bounds"],
            length_m=0.0,
            min_clearance_m=0.0,
            reasons=reasons,
        )

    for idx, wp in enumerate(waypoints):
        if not _is_valid_point(wp):
            reasons.append(f"Waypoint {idx} is not a valid 3D coordinate.")
            checks["bounds"] = False
            return ValidationOutcome(
                valid=False,
                checks=checks,
                failed_checks=["bounds"],
                length_m=0.0,
                min_clearance_m=0.0,
                reasons=reasons,
            )

    pts = [[float(c) for c in wp] for wp in waypoints]

    if euclidean_distance(pts[0], scene.start) > TOL:
        checks["bounds"] = False
        reasons.append(
            f"First waypoint {pts[0]} does not match start {scene.start}."
        )
    if euclidean_distance(pts[-1], scene.goal) > TOL:
        checks["bounds"] = False
        reasons.append(
            f"Last waypoint {pts[-1]} does not match goal {scene.goal}."
        )

    # Bounds and altitude are convex constraints, so checking all vertices checks all segments.
    for idx, wp in enumerate(pts):
        if not point_in_bounds(wp, scene.bounds.min, scene.bounds.max, tol=TOL):
            checks["bounds"] = False
            reasons.append(
                f"Waypoint {idx} {wp} lies outside bounds {scene.bounds.min}..{scene.bounds.max}."
            )
        if wp[2] > scene.max_altitude + TOL:
            checks["altitude"] = False
            reasons.append(
                f"Waypoint {idx} altitude z={wp[2]:.4f} exceeds max_altitude={scene.max_altitude}."
            )

    length = route_length(pts)
    if length > scene.max_distance + TOL:
        checks["distance"] = False
        reasons.append(
            f"Total route length {length:.3f} m exceeds max_distance={scene.max_distance} m."
        )

    # Exact segment-level obstacle clearance check.
    obs_pairs = [(obs.min, obs.max) for obs in scene.obstacles]
    min_clr = float("inf")
    if obs_pairs:
        for seg_idx in range(len(pts) - 1):
            p1, p2 = pts[seg_idx], pts[seg_idx + 1]
            for obs in scene.obstacles:
                dist = segment_to_box_distance(p1, p2, obs.min, obs.max)
                if dist < min_clr:
                    min_clr = dist
                if dist < scene.clearance - TOL:
                    checks["obstacle_clearance"] = False
                    reasons.append(
                        f"Segment {seg_idx} ({p1} -> {p2}) passes within {dist:.4f} m of obstacle '{obs.id}' (< {scene.clearance} m)."
                    )
    else:
        min_clr = min_route_clearance(pts, [], scene.bounds.min, scene.bounds.max)

    failed = [name for name, passed in checks.items() if not passed]
    return ValidationOutcome(
        valid=len(failed) == 0,
        checks=checks,
        failed_checks=failed,
        length_m=round(length, 3),
        min_clearance_m=round(min_clr, 3) if math.isfinite(min_clr) else 0.0,
        reasons=reasons,
    )


def build_validated_or_rejected(
    route_id: str,
    waypoints: list[list[float]],
    scene: SceneConstraints,
) -> tuple[ValidatedRoute | None, RejectedRoute | None, ValidationOutcome]:
    """Validate candidate waypoints and construct either ValidatedRoute or RejectedRoute."""
    outcome = validate_route(waypoints, scene)
    if outcome.valid:
        route = ValidatedRoute(
            id=route_id,
            rank=1,
            waypoints=[[round(float(c), 4) for c in wp] for wp in waypoints],
            length_m=outcome.length_m,
            min_clearance_m=outcome.min_clearance_m,
            validation={"status": "valid", "checks": outcome.checks},
        )
        return route, None, outcome

    rejected = RejectedRoute(
        id=route_id,
        waypoints=[[round(float(c), 4) for c in wp] for wp in waypoints],
        failed_checks=outcome.failed_checks,
        reason="; ".join(outcome.reasons),
    )
    return None, rejected, outcome

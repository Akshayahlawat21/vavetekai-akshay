"""Mathematical infeasibility prover using exact convex cell decomposition."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

from agent.models import SceneConstraints
from tools.geometry import (
    TOL,
    euclidean_distance,
    point_in_bounds,
    point_to_box_distance,
)


@dataclass
class FeasibilityResult:
    proven_infeasible: bool
    code: Optional[str] = None
    reason: Optional[str] = None


def _box_corners(bmin: list[float], bmax: list[float]) -> list[list[float]]:
    return [
        [x, y, z]
        for x in (bmin[0], bmax[0])
        for y in (bmin[1], bmax[1])
        for z in (bmin[2], bmax[2])
    ]


def _box_strictly_blocked_by_obstacle(
    cmin: list[float], cmax: list[float], scene: SceneConstraints
) -> Optional[str]:
    """Return obstacle ID if EVERY point in closed box [cmin, cmax] violates clearance.

    Because distance to a convex box is convex, its maximum over [cmin, cmax]
    is attained at one of the 8 corners. If all 8 corners are strictly closer
    than `clearance - TOL` to a single obstacle, no valid point exists anywhere
    inside the closed cell.
    """
    corners = _box_corners(cmin, cmax)
    for obs in scene.obstacles:
        if all(
            point_to_box_distance(corner, obs.min, obs.max) < scene.clearance - TOL
            for corner in corners
        ):
            return obs.id
    return None


def _box_exceeds_distance_limit(
    cmin: list[float], cmax: list[float], scene: SceneConstraints
) -> bool:
    """Return True if any path visiting [cmin, cmax] must exceed max_distance."""
    d_start = point_to_box_distance(scene.start, cmin, cmax)
    d_goal = point_to_box_distance(scene.goal, cmin, cmax)
    return (d_start + d_goal) > scene.max_distance + TOL


def _unique_sorted(vals: list[float], lo: float, hi: float) -> list[float]:
    clamped = [min(hi, max(lo, v)) for v in vals] + [lo, hi]
    clamped.sort()
    out = [clamped[0]]
    for v in clamped[1:]:
        if v - out[-1] > 1e-7:
            out.append(v)
    if out[-1] < hi:
        out[-1] = hi
    return out


def check_feasibility(scene: SceneConstraints) -> FeasibilityResult:
    """Determine whether the scene is provably infeasible.

    Never claims infeasibility unless mathematically proven:
      1. Start or goal violates bounds, altitude, or obstacle clearance.
      2. Straight-line distance between start and goal exceeds max_distance.
      3. An exact rectilinear decomposition of the allowed volume shows no
         connected sequence of potentially-valid cells connects start to goal.
    """
    # 1. Start / Goal validity
    for label, pt in (("Start", scene.start), ("Goal", scene.goal)):
        if not point_in_bounds(pt, scene.bounds.min, scene.bounds.max, tol=TOL):
            return FeasibilityResult(
                proven_infeasible=True,
                code="START_OR_GOAL_INVALID",
                reason=f"{label} point {pt} lies outside scene bounds {scene.bounds.min} to {scene.bounds.max}.",
            )
        if pt[2] > scene.max_altitude + TOL:
            return FeasibilityResult(
                proven_infeasible=True,
                code="START_OR_GOAL_INVALID",
                reason=f"{label} point {pt} altitude z={pt[2]} exceeds max_altitude={scene.max_altitude}.",
            )
        for obs in scene.obstacles:
            dist = point_to_box_distance(pt, obs.min, obs.max)
            if dist < scene.clearance - TOL:
                return FeasibilityResult(
                    proven_infeasible=True,
                    code="START_OR_GOAL_INVALID",
                    reason=(
                        f"{label} point {pt} is at distance {dist:.4f} m from obstacle "
                        f"'{obs.id}', violating required clearance {scene.clearance} m."
                    ),
                )

    # 2. Straight-line distance lower bound
    direct_dist = euclidean_distance(scene.start, scene.goal)
    if direct_dist > scene.max_distance + TOL:
        return FeasibilityResult(
            proven_infeasible=True,
            code="DISTANCE_LIMIT",
            reason=(
                f"Straight-line distance between start and goal is {direct_dist:.3f} m, "
                f"which exceeds max_distance={scene.max_distance} m."
            ),
        )

    allowed_min = list(scene.bounds.min)
    allowed_max = [
        scene.bounds.max[0],
        scene.bounds.max[1],
        min(scene.bounds.max[2], scene.max_altitude),
    ]
    if allowed_min[2] > allowed_max[2] + TOL:
        return FeasibilityResult(
            proven_infeasible=True,
            code="START_OR_GOAL_INVALID",
            reason=(
                f"Allowed altitude range [{allowed_min[2]}, {allowed_max[2]}] is empty "
                f"(bounds.min[2]={scene.bounds.min[2]}, max_altitude={scene.max_altitude})."
            ),
        )

    if not scene.obstacles:
        return FeasibilityResult(proven_infeasible=False)

    # 3. Exact hyperplane cell decomposition
    c = scene.clearance
    c_diag = c / math.sqrt(3.0)
    axis_splits: list[list[float]] = []
    for axis in range(3):
        vals = [scene.start[axis], scene.goal[axis]]
        for obs in scene.obstacles:
            vals.extend(
                [
                    obs.min[axis],
                    obs.max[axis],
                    obs.min[axis] - c,
                    obs.max[axis] + c,
                    obs.min[axis] - c_diag,
                    obs.max[axis] + c_diag,
                ]
            )
        axis_splits.append(_unique_sorted(vals, allowed_min[axis], allowed_max[axis]))

    xs, ys, zs = axis_splits
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    if nx <= 0 or ny <= 0 or nz <= 0:
        return FeasibilityResult(proven_infeasible=False)

    blocked = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    blocking_obs: set[str] = set()
    blocked_by_dist = False

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cmin = [xs[i], ys[j], zs[k]]
                cmax = [xs[i + 1], ys[j + 1], zs[k + 1]]
                obs_id = _box_strictly_blocked_by_obstacle(cmin, cmax, scene)
                if obs_id is not None:
                    blocked[i][j][k] = True
                    blocking_obs.add(obs_id)
                elif _box_exceeds_distance_limit(cmin, cmax, scene):
                    blocked[i][j][k] = True
                    blocked_by_dist = True

    def _cells_containing(pt: list[float]) -> list[tuple[int, int, int]]:
        is_ = [i for i in range(nx) if xs[i] - TOL <= pt[0] <= xs[i + 1] + TOL]
        js_ = [j for j in range(ny) if ys[j] - TOL <= pt[1] <= ys[j + 1] + TOL]
        ks_ = [k for k in range(nz) if zs[k] - TOL <= pt[2] <= zs[k + 1] + TOL]
        return [(i, j, k) for i in is_ for j in js_ for k in ks_ if not blocked[i][j][k]]

    start_cells = _cells_containing(scene.start)
    goal_cells = set(_cells_containing(scene.goal))

    if not start_cells or not goal_cells:
        return FeasibilityResult(
            proven_infeasible=True,
            code="START_OR_GOAL_INVALID",
            reason="Start or goal cell is completely blocked by clearance or distance constraints.",
        )

    visited = set(start_cells)
    queue: deque[tuple[int, int, int]] = deque(start_cells)

    while queue:
        ci, cj, ck = queue.popleft()
        if (ci, cj, ck) in goal_cells:
            return FeasibilityResult(proven_infeasible=False)

        for di in (-1, 0, 1):
            ni = ci + di
            if not (0 <= ni < nx):
                continue
            for dj in (-1, 0, 1):
                nj = cj + dj
                if not (0 <= nj < ny):
                    continue
                for dk in (-1, 0, 1):
                    if di == 0 and dj == 0 and dk == 0:
                        continue
                    nk = ck + dk
                    if not (0 <= nk < nz) or blocked[ni][nj][nk] or (ni, nj, nk) in visited:
                        continue

                    # Intersection of two adjacent cells: must itself not be strictly blocked.
                    imin = [max(xs[ci], xs[ni]), max(ys[cj], ys[nj]), max(zs[ck], zs[nk])]
                    imax = [
                        min(xs[ci + 1], xs[ni + 1]),
                        min(ys[cj + 1], ys[nj + 1]),
                        min(zs[ck + 1], zs[nk + 1]),
                    ]
                    if _box_strictly_blocked_by_obstacle(imin, imax, scene) is not None:
                        continue
                    if _box_exceeds_distance_limit(imin, imax, scene):
                        continue

                    visited.add((ni, nj, nk))
                    queue.append((ni, nj, nk))

    obs_desc = ", ".join(sorted(blocking_obs)) if blocking_obs else "obstacles"
    if blocked_by_dist and not blocking_obs:
        return FeasibilityResult(
            proven_infeasible=True,
            code="DISTANCE_LIMIT",
            reason=(
                f"No feasible path within max_distance={scene.max_distance} m exists "
                f"from start {scene.start} to goal {scene.goal}."
            ),
        )
    return FeasibilityResult(
        proven_infeasible=True,
        code="WALL_SEPARATES_START_GOAL",
        reason=(
            f"Obstacles ({obs_desc}) inflated by clearance {scene.clearance} m within bounds "
            f"{allowed_min}..{allowed_max} completely disconnect start {scene.start} from goal {scene.goal}."
        ),
    )

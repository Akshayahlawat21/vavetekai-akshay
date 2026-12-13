"""Exact 3D Euclidean geometry, segment-to-box clearance, and route distinctness."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

TOL = 1e-6


def euclidean_distance(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Return exact 3D Euclidean distance between two points."""
    return math.sqrt(
        (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2
    )


def route_length(waypoints: Sequence[Sequence[float]]) -> float:
    """Return total Euclidean path length across consecutive waypoints."""
    if len(waypoints) < 2:
        return 0.0
    total = 0.0
    for i in range(len(waypoints) - 1):
        total += euclidean_distance(waypoints[i], waypoints[i + 1])
    return total


def point_to_box_distance(
    point: Sequence[float], box_min: Sequence[float], box_max: Sequence[float]
) -> float:
    """Return exact Euclidean distance from a 3D point to an axis-aligned box."""
    sq_dist = 0.0
    for i in range(3):
        if point[i] < box_min[i]:
            d = box_min[i] - point[i]
            sq_dist += d * d
        elif point[i] > box_max[i]:
            d = point[i] - box_max[i]
            sq_dist += d * d
    return math.sqrt(sq_dist)


def segment_to_box_distance(
    p1: Sequence[float],
    p2: Sequence[float],
    box_min: Sequence[float],
    box_max: Sequence[float],
) -> float:
    """Return exact minimum Euclidean distance from segment [p1, p2] to an AABB.

    Uses exact convex piecewise-quadratic minimization over t in [0, 1].
    Because f(t) = dist(p1 + t*(p2 - p1), box)^2 is piecewise quadratic and convex
    with breakpoints only where p(t)[axis] crosses box_min[axis] or box_max[axis],
    minimizing each quadratic piece analytically on its sub-interval gives the
    exact global minimum to machine precision.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dz = p2[2] - p1[2]
    d = (dx, dy, dz)

    if dx * dx + dy * dy + dz * dz < 1e-24:
        return point_to_box_distance(p1, box_min, box_max)

    breakpoints = [0.0, 1.0]
    for axis in range(3):
        da = d[axis]
        if abs(da) > 1e-15:
            for bound in (box_min[axis], box_max[axis]):
                t = (bound - p1[axis]) / da
                if 0.0 < t < 1.0:
                    breakpoints.append(t)

    breakpoints.sort()
    # Deduplicate close breakpoints while keeping 0.0 and 1.0 exact.
    ts = [breakpoints[0]]
    for t in breakpoints[1:]:
        if t - ts[-1] > 1e-13:
            ts.append(t)
    if ts[-1] < 1.0:
        ts[-1] = 1.0

    min_sq = min(
        _point_box_sq(p1, box_min, box_max),
        _point_box_sq(p2, box_min, box_max),
    )
    if min_sq == 0.0:
        return 0.0

    for k in range(len(ts) - 1):
        t0 = ts[k]
        t1 = ts[k + 1]
        tm = 0.5 * (t0 + t1)

        # Accumulate quadratic coefficients: q2 * t^2 + q1 * t + q0
        q2 = 0.0
        q1 = 0.0
        q0 = 0.0
        for axis in range(3):
            mid_val = p1[axis] + tm * d[axis]
            if mid_val < box_min[axis]:
                c0 = p1[axis] - box_min[axis]
                c1 = d[axis]
            elif mid_val > box_max[axis]:
                c0 = p1[axis] - box_max[axis]
                c1 = d[axis]
            else:
                continue
            q2 += c1 * c1
            q1 += 2.0 * c0 * c1
            q0 += c0 * c0

        if q2 > 1e-18:
            t_star = -q1 / (2.0 * q2)
            if t0 < t_star < t1:
                val = q2 * t_star * t_star + q1 * t_star + q0
                if val < min_sq:
                    min_sq = val

        for te in (t0, t1):
            val = q2 * te * te + q1 * te + q0
            if val < min_sq:
                min_sq = val

        if min_sq <= 0.0:
            return 0.0

    return math.sqrt(max(0.0, min_sq))


def _point_box_sq(
    point: Sequence[float], box_min: Sequence[float], box_max: Sequence[float]
) -> float:
    sq = 0.0
    for i in range(3):
        if point[i] < box_min[i]:
            d = box_min[i] - point[i]
            sq += d * d
        elif point[i] > box_max[i]:
            d = point[i] - box_max[i]
            sq += d * d
    return sq


def sample_route(
    waypoints: Sequence[Sequence[float]], step: float = 0.02
) -> np.ndarray:
    """Sample points along every route segment at intervals of at most `step` metres."""
    if not waypoints:
        return np.empty((0, 3), dtype=np.float64)
    if len(waypoints) == 1:
        return np.asarray([waypoints[0]], dtype=np.float64)

    chunks: list[np.ndarray] = []
    for i in range(len(waypoints) - 1):
        a = np.asarray(waypoints[i], dtype=np.float64)
        b = np.asarray(waypoints[i + 1], dtype=np.float64)
        seg_len = float(np.linalg.norm(b - a))
        n_steps = max(1, int(math.ceil(seg_len / step)))
        ts = np.linspace(0.0, 1.0, n_steps, endpoint=(i == len(waypoints) - 2))
        pts = a[None, :] + ts[:, None] * (b - a)[None, :]
        chunks.append(pts)
    return np.vstack(chunks)


def directed_hausdorff_sampled(
    pts_a: np.ndarray, pts_b: np.ndarray, chunk_size: int = 256
) -> float:
    """Compute max_{p in pts_a} min_{q in pts_b} ||p - q||_2."""
    if len(pts_a) == 0 or len(pts_b) == 0:
        return 0.0
    max_min_dist_sq = 0.0
    b_sq = np.sum(pts_b * pts_b, axis=1)[None, :]
    for start in range(0, len(pts_a), chunk_size):
        chunk = pts_a[start : start + chunk_size]
        a_sq = np.sum(chunk * chunk, axis=1)[:, None]
        dist_sq = np.maximum(0.0, a_sq + b_sq - 2.0 * (chunk @ pts_b.T))
        min_sq = np.min(dist_sq, axis=1)
        local_max = float(np.max(min_sq))
        if local_max > max_min_dist_sq:
            max_min_dist_sq = local_max
    return math.sqrt(max_min_dist_sq)


def route_distinctness_distance(
    wp1: Sequence[Sequence[float]],
    wp2: Sequence[Sequence[float]],
    step: float = 0.02,
) -> tuple[float, float]:
    """Return (max_min_dist_1_to_2, max_min_dist_2_to_1) sampled every `step` m."""
    s1 = sample_route(wp1, step=step)
    s2 = sample_route(wp2, step=step)
    d12 = directed_hausdorff_sampled(s1, s2)
    d21 = directed_hausdorff_sampled(s2, s1)
    return d12, d21


def routes_are_distinct(
    wp1: Sequence[Sequence[float]],
    wp2: Sequence[Sequence[float]],
    threshold: float = 1.5,
    step: float = 0.02,
) -> bool:
    """Return True iff each route has a point >= threshold away from the other."""
    d12, d21 = route_distinctness_distance(wp1, wp2, step=step)
    return min(d12, d21) >= threshold - TOL


def point_in_bounds(
    point: Sequence[float],
    bounds_min: Sequence[float],
    bounds_max: Sequence[float],
    tol: float = TOL,
) -> bool:
    return all(
        bounds_min[i] - tol <= point[i] <= bounds_max[i] + tol for i in range(3)
    )


def min_route_clearance(
    waypoints: Sequence[Sequence[float]],
    obstacles: Iterable[tuple[Sequence[float], Sequence[float]]],
    bounds_min: Sequence[float] | None = None,
    bounds_max: Sequence[float] | None = None,
) -> float:
    """Compute exact minimum Euclidean distance from the route to any obstacle box.

    If there are no obstacles, falls back to minimum distance to scene bounds
    (or inf if bounds are omitted).
    """
    obs_list = list(obstacles)
    if not obs_list:
        if bounds_min is None or bounds_max is None:
            return float("inf")
        best = float("inf")
        for wp in waypoints:
            for i in range(3):
                best = min(best, abs(wp[i] - bounds_min[i]), abs(bounds_max[i] - wp[i]))
        return max(0.0, best)

    min_dist = float("inf")
    for i in range(len(waypoints) - 1):
        p1 = waypoints[i]
        p2 = waypoints[i + 1]
        for obs_min, obs_max in obs_list:
            d = segment_to_box_distance(p1, p2, obs_min, obs_max)
            if d < min_dist:
                min_dist = d
                if min_dist == 0.0:
                    return 0.0
    return min_dist

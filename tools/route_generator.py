"""Multi-strategy deterministic 3D route generator."""

from __future__ import annotations

import heapq
import math
from typing import Any, Literal, Optional, Sequence

import numpy as np

from agent.models import SceneConstraints
from tools.geometry import (
    TOL,
    euclidean_distance,
    point_in_bounds,
    point_to_box_distance,
    route_length,
    routes_are_distinct,
    sample_route,
    segment_to_box_distance,
)

StrategyName = Literal[
    "direct",
    "visibility_graph",
    "directional_bias",
    "grid_astar",
    "penalized_diverse",
]


def _segment_clearance(
    p1: Sequence[float], p2: Sequence[float], scene: SceneConstraints
) -> float:
    if not scene.obstacles:
        return float("inf")
    best = float("inf")
    for obs in scene.obstacles:
        d = segment_to_box_distance(p1, p2, obs.min, obs.max)
        if d < best:
            best = d
    return best


def _segment_valid(
    p1: Sequence[float],
    p2: Sequence[float],
    scene: SceneConstraints,
    min_clearance: Optional[float] = None,
) -> tuple[bool, float]:
    req_clr = scene.clearance if min_clearance is None else min_clearance
    if not point_in_bounds(p1, scene.bounds.min, scene.bounds.max, tol=0.0):
        return False, 0.0
    if not point_in_bounds(p2, scene.bounds.min, scene.bounds.max, tol=0.0):
        return False, 0.0
    if p1[2] > scene.max_altitude + 1e-9 or p2[2] > scene.max_altitude + 1e-9:
        return False, 0.0
    clr = _segment_clearance(p1, p2, scene)
    return clr >= req_clr - 1e-7, clr


def _point_valid(
    pt: Sequence[float], scene: SceneConstraints, min_clearance: Optional[float] = None
) -> bool:
    req_clr = scene.clearance if min_clearance is None else min_clearance
    if not point_in_bounds(pt, scene.bounds.min, scene.bounds.max, tol=0.0):
        return False
    if pt[2] > scene.max_altitude + 1e-9:
        return False
    for obs in scene.obstacles:
        if point_to_box_distance(pt, obs.min, obs.max) < req_clr - 1e-7:
            return False
    return True


def _shortcut_waypoints(
    waypoints: list[list[float]],
    scene: SceneConstraints,
    preserve_clearance: Optional[float] = None,
) -> list[list[float]]:
    """Greedily remove unnecessary intermediate waypoints while preserving validity."""
    if len(waypoints) <= 2:
        return waypoints

    req_clr = scene.clearance if preserve_clearance is None else preserve_clearance
    pts = [list(wp) for wp in waypoints]
    changed = True
    while changed and len(pts) > 2:
        changed = False
        i = 0
        new_pts = [pts[0]]
        while i < len(pts) - 1:
            jumped = False
            for j in range(len(pts) - 1, i + 1, -1):
                ok, _ = _segment_valid(pts[i], pts[j], scene, min_clearance=req_clr)
                if ok:
                    new_pts.append(pts[j])
                    i = j
                    jumped = True
                    changed = True
                    break
            if not jumped:
                new_pts.append(pts[i + 1])
                i += 1
        pts = new_pts

    # Enforce <= 30 waypoints if a dense path couldn't shortcut enough.
    if len(pts) > 30:
        indices = np.linspace(0, len(pts) - 1, 30, dtype=int)
        pts = [pts[int(idx)] for idx in indices]
        pts[0] = list(scene.start)
        pts[-1] = list(scene.goal)
    return pts


def _extract_avoid_interior(
    avoid_routes: Sequence[Sequence[Sequence[float]]],
    start: Sequence[float],
    goal: Sequence[float],
    end_margin: float = 2.2,
) -> Optional[np.ndarray]:
    """Sample interior points of existing routes outside `end_margin` of start/goal."""
    chunks: list[np.ndarray] = []
    s_arr = np.asarray(start, dtype=np.float64)
    g_arr = np.asarray(goal, dtype=np.float64)
    for route in avoid_routes:
        if len(route) < 2:
            continue
        pts = sample_route(route, step=0.15)
        ds = np.linalg.norm(pts - s_arr[None, :], axis=1)
        dg = np.linalg.norm(pts - g_arr[None, :], axis=1)
        mask = (ds >= end_margin) & (dg >= end_margin)
        if np.any(mask):
            chunks.append(pts[mask])
    if not chunks:
        return None
    return np.vstack(chunks)


def _min_dist_to_points(pt: Sequence[float], pts: Optional[np.ndarray]) -> float:
    if pts is None or len(pts) == 0:
        return float("inf")
    p = np.asarray(pt, dtype=np.float64)
    dists = np.linalg.norm(pts - p[None, :], axis=1)
    return float(np.min(dists))


def _segment_min_dist_to_points(
    p1: Sequence[float], p2: Sequence[float], pts: Optional[np.ndarray]
) -> float:
    if pts is None or len(pts) == 0:
        return float("inf")
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    seg_len = float(np.linalg.norm(b - a))
    n = max(2, int(math.ceil(seg_len / 0.25)) + 1)
    ts = np.linspace(0.0, 1.0, n)[:, None]
    samples = a[None, :] + ts * (b - a)[None, :]
    d_mat = np.linalg.norm(samples[:, None, :] - pts[None, :, :], axis=2)
    return float(np.min(d_mat))


def _build_roadmap_nodes(scene: SceneConstraints) -> list[list[float]]:
    """Construct general 3D candidate waypoints around obstacles, gaps, and bounds."""
    bmin = scene.bounds.min
    bmax = [scene.bounds.max[0], scene.bounds.max[1], min(scene.bounds.max[2], scene.max_altitude)]
    c = scene.clearance

    nodes: list[list[float]] = [list(scene.start), list(scene.goal)]
    z_levels = sorted(
        {
            round(v, 4)
            for v in (
                scene.start[2],
                scene.goal[2],
                bmin[2],
                bmax[2],
                0.5 * (bmin[2] + bmax[2]),
            )
            if bmin[2] <= v <= bmax[2]
        }
    )

    # Gap midplanes between obstacle faces and bounds along each axis.
    x_planes = [bmin[0], scene.start[0], scene.goal[0], bmax[0]]
    y_planes = [bmin[1], scene.start[1], scene.goal[1], bmax[1]]
    z_planes = list(z_levels)

    for obs in scene.obstacles:
        x_planes.extend([obs.min[0], obs.max[0]])
        y_planes.extend([obs.min[1], obs.max[1]])
        z_planes.extend([obs.min[2], obs.max[2]])

    def _midpoints(vals: list[float], lo: float, hi: float) -> list[float]:
        s = sorted({round(min(hi, max(lo, v)), 4) for v in vals})
        mids = list(s)
        for i in range(len(s) - 1):
            if s[i + 1] - s[i] > 1e-4:
                mids.append(round(0.5 * (s[i] + s[i + 1]), 4))
        return mids

    x_cands = _midpoints(x_planes, bmin[0], bmax[0])
    y_cands = _midpoints(y_planes, bmin[1], bmax[1])
    z_cands = _midpoints(z_planes, bmin[2], bmax[2])

    # Add clearance-offset points around every obstacle (tight + wide margins).
    margins = [c + 0.05, c + 0.35, c + 1.5]
    for obs in scene.obstacles:
        ox_mid = 0.5 * (obs.min[0] + obs.max[0])
        oy_mid = 0.5 * (obs.min[1] + obs.max[1])
        oz_mid = 0.5 * (obs.min[2] + obs.max[2])
        for m in margins:
            xs = [obs.min[0] - m, obs.max[0] + m]
            ys = [obs.min[1] - m, obs.max[1] + m]
            zs = [obs.min[2] - m, obs.max[2] + m]

            for x in xs:
                for y in ys:
                    for z in (scene.start[2], scene.goal[2], oz_mid):
                        nodes.append([x, y, z])
            for x in (obs.min[0] - m, obs.max[0] + m):
                for z in zs:
                    for y in (scene.start[1], scene.goal[1], oy_mid):
                        nodes.append([x, y, z])
            for y in ys:
                for z in (scene.start[2], bmax[2]):
                    nodes.append([ox_mid, y, z])
            for z in zs:
                nodes.append([ox_mid, oy_mid, z])

    # Add mid-corridor and boundary-extreme points for tight gaps and wide clearances.
    for x in x_cands:
        for y in (bmin[1], bmax[1], scene.start[1], scene.goal[1]):
            for z in (scene.start[2], bmax[2]):
                nodes.append([x, y, z])
    for x in (0.5 * (bmin[0] + bmax[0]), scene.start[0], scene.goal[0]):
        for y in y_cands:
            for z in (bmin[2], scene.start[2], bmax[2]):
                nodes.append([x, y, z])
    for obs in scene.obstacles:
        for x in (obs.min[0] - (c + 0.05), obs.max[0] + (c + 0.05)):
            for y in y_cands:
                nodes.append([x, y, scene.start[2]])

    # Deduplicate and filter valid nodes.
    seen: set[tuple[float, float, float]] = set()
    valid_nodes: list[list[float]] = []
    for pt in nodes:
        clamped = [
            round(min(bmax[0], max(bmin[0], pt[0])), 4),
            round(min(bmax[1], max(bmin[1], pt[1])), 4),
            round(min(bmax[2], max(bmin[2], pt[2])), 4),
        ]
        key = (clamped[0], clamped[1], clamped[2])
        if key in seen:
            continue
        if _point_valid(clamped, scene):
            seen.add(key)
            valid_nodes.append(clamped)

    # Ensure exact start and goal at indices 0 and 1.
    if valid_nodes and valid_nodes[0] != [round(c, 4) for c in scene.start]:
        valid_nodes.insert(0, list(scene.start))
    else:
        valid_nodes[0] = list(scene.start)
    goal_rounded = [round(c, 4) for c in scene.goal]
    if goal_rounded in valid_nodes:
        idx = valid_nodes.index(goal_rounded)
        if idx != 1:
            valid_nodes[idx], valid_nodes[1] = valid_nodes[1], valid_nodes[idx]
            valid_nodes[1] = list(scene.goal)
    else:
        valid_nodes.insert(1, list(scene.goal))

    return valid_nodes


def _run_roadmap_dijkstra(
    nodes: list[list[float]],
    scene: SceneConstraints,
    mode: str = "shortest",
    avoid_pts: Optional[np.ndarray] = None,
    exclusion_radius: float = 1.75,
    node_penalty_fn: Any = None,
    min_clearance: Optional[float] = None,
) -> Optional[list[list[float]]]:
    n = len(nodes)
    if n < 2:
        return None

    # Pre-filter nodes that enter the exclusion zone of already-accepted routes.
    allowed_node = [True] * n
    if avoid_pts is not None:
        for idx in range(2, n):
            if _min_dist_to_points(nodes[idx], avoid_pts) < exclusion_radius:
                allowed_node[idx] = False

    # Lazy adjacency using Dijkstra so we don't compute all O(n^2) segment checks unnecessarily.
    if mode == "clearance":
        # State: (-min_bottleneck_clearance, total_length)
        best_cost: list[tuple[float, float]] = [(float("inf"), float("inf"))] * n
        best_cost[0] = (-float("inf"), 0.0)
        pq: list[tuple[float, float, int]] = [(-float("inf"), 0.0, 0)]
    else:
        best_dist = [float("inf")] * n
        best_dist[0] = 0.0
        pq_s: list[tuple[float, int]] = [(0.0, 0)]

    parent = [-1] * n
    visited = [False] * n

    while (pq if mode == "clearance" else pq_s):
        if mode == "clearance":
            neg_clr, cur_len, u = heapq.heappop(pq)
            if visited[u]:
                continue
            visited[u] = True
            if u == 1:
                break
            cur_clr = -neg_clr
            for v in range(n):
                if v == u or visited[v] or not allowed_node[v]:
                    continue
                step_len = euclidean_distance(nodes[u], nodes[v])
                if cur_len + step_len > scene.max_distance + 1.0:
                    continue
                ok, seg_clr = _segment_valid(
                    nodes[u], nodes[v], scene, min_clearance=min_clearance
                )
                if not ok:
                    continue
                if avoid_pts is not None and (u >= 2 or v >= 2):
                    if _segment_min_dist_to_points(nodes[u], nodes[v], avoid_pts) < exclusion_radius:
                        continue
                new_clr = min(cur_clr, seg_clr)
                new_len = cur_len + step_len
                penalty = node_penalty_fn(nodes[v]) if node_penalty_fn else 0.0
                cand = (-new_clr + penalty, new_len)
                if cand < best_cost[v]:
                    best_cost[v] = cand
                    parent[v] = u
                    heapq.heappush(pq, (cand[0], cand[1], v))
        else:
            cur_cost, u = heapq.heappop(pq_s)
            if visited[u]:
                continue
            visited[u] = True
            if u == 1:
                break
            for v in range(n):
                if v == u or visited[v] or not allowed_node[v]:
                    continue
                step_len = euclidean_distance(nodes[u], nodes[v])
                if cur_cost + step_len > scene.max_distance + 10.0:
                    continue
                ok, _ = _segment_valid(
                    nodes[u], nodes[v], scene, min_clearance=min_clearance
                )
                if not ok:
                    continue
                if avoid_pts is not None and (u >= 2 or v >= 2):
                    if _segment_min_dist_to_points(nodes[u], nodes[v], avoid_pts) < exclusion_radius:
                        continue
                penalty = node_penalty_fn(nodes[v]) if node_penalty_fn else 0.0
                new_cost = cur_cost + step_len + penalty
                if new_cost < best_dist[v]:
                    best_dist[v] = new_cost
                    parent[v] = u
                    heapq.heappush(pq_s, (new_cost, v))

    if parent[1] == -1:
        return None

    path: list[list[float]] = []
    cur = 1
    while cur != -1:
        path.append(list(nodes[cur]))
        cur = parent[cur]
    path.reverse()
    path[0] = list(scene.start)
    path[-1] = list(scene.goal)

    preserve_clr = None
    if mode == "clearance":
        preserve_clr = max(scene.clearance, _route_min_clr(path, scene) - 1e-4)
    elif min_clearance is not None:
        preserve_clr = min_clearance
    return _shortcut_waypoints(path, scene, preserve_clearance=preserve_clr)


def _route_min_clr(waypoints: list[list[float]], scene: SceneConstraints) -> float:
    if not scene.obstacles:
        return float("inf")
    best = float("inf")
    for i in range(len(waypoints) - 1):
        best = min(best, _segment_clearance(waypoints[i], waypoints[i + 1], scene))
    return best


def _grid_astar(
    scene: SceneConstraints,
    mode: str = "shortest",
    target_clearance: Optional[float] = None,
    avoid_pts: Optional[np.ndarray] = None,
    exclusion_radius: float = 1.75,
    bias_fn: Any = None,
) -> Optional[list[list[float]]]:
    """Adaptive 3D grid A* with obstacle-gap slices and clearance/diversity support."""
    bmin = scene.bounds.min
    bmax = [scene.bounds.max[0], scene.bounds.max[1], min(scene.bounds.max[2], scene.max_altitude)]
    req_clr = scene.clearance if target_clearance is None else max(scene.clearance, target_clearance)

    if not _point_valid(scene.start, scene, min_clearance=req_clr) or not _point_valid(
        scene.goal, scene, min_clearance=req_clr
    ):
        # Allow start/goal at scene.clearance while interior uses req_clr.
        pass

    def _axis_ticks(axis: int) -> list[float]:
        lo, hi = bmin[axis], bmax[axis]
        span = max(0.0, hi - lo)
        step = min(0.5, max(0.25, span / 20.0)) if span > 0 else 1.0
        n_steps = max(1, int(round(span / step))) if span > 0 else 0
        vals = [lo + (hi - lo) * i / n_steps for i in range(n_steps + 1)] if n_steps > 0 else [lo]
        vals.extend([scene.start[axis], scene.goal[axis]])
        # Include midplanes between obstacle faces and bounds so tight gaps (like y=2.5) are exact!
        planes = [lo, hi]
        for obs in scene.obstacles:
            planes.extend([obs.min[axis], obs.max[axis]])
        planes = sorted({round(min(hi, max(lo, p)), 4) for p in planes})
        for i in range(len(planes) - 1):
            vals.append(0.5 * (planes[i] + planes[i + 1]))
        vals.sort()
        dedup = [vals[0]]
        for v in vals[1:]:
            if v - dedup[-1] > 0.05:
                dedup.append(v)
        if abs(dedup[-1] - hi) > 1e-6:
            if hi - dedup[-1] <= 0.05 and len(dedup) > 1:
                dedup[-1] = hi
            else:
                dedup.append(hi)
        # Ensure exact start/goal coords exist as grid slices.
        for special in (scene.start[axis], scene.goal[axis]):
            if all(abs(v - special) > 1e-4 for v in dedup):
                dedup.append(special)
        dedup.sort()
        return dedup

    xs = _axis_ticks(0)
    ys = _axis_ticks(1)
    zs = _axis_ticks(2)

    def _nearest_idx(ticks: list[float], val: float) -> int:
        return min(range(len(ticks)), key=lambda i: abs(ticks[i] - val))

    start_idx = (
        _nearest_idx(xs, scene.start[0]),
        _nearest_idx(ys, scene.start[1]),
        _nearest_idx(zs, scene.start[2]),
    )
    goal_idx = (
        _nearest_idx(xs, scene.goal[0]),
        _nearest_idx(ys, scene.goal[1]),
        _nearest_idx(zs, scene.goal[2]),
    )

    nx, ny, nz = len(xs), len(ys), len(zs)
    valid_grid = [[[False] * nz for _ in range(ny)] for _ in range(nx)]
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                pt = [x, y, z]
                is_endpoint = (i, j, k) in (start_idx, goal_idx)
                clr_needed = scene.clearance if is_endpoint else req_clr
                if not _point_valid(pt, scene, min_clearance=clr_needed):
                    continue
                if not is_endpoint and avoid_pts is not None:
                    if _min_dist_to_points(pt, avoid_pts) < exclusion_radius:
                        continue
                valid_grid[i][j][k] = True

    valid_grid[start_idx[0]][start_idx[1]][start_idx[2]] = True
    valid_grid[goal_idx[0]][goal_idx[1]][goal_idx[2]] = True

    g_score: dict[tuple[int, int, int], float] = {start_idx: 0.0}
    parent: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    h0 = euclidean_distance(scene.start, scene.goal)
    pq: list[tuple[float, float, tuple[int, int, int]]] = [(h0, 0.0, start_idx)]
    closed: set[tuple[int, int, int]] = set()

    neighbors_26 = [
        (di, dj, dk)
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        for dk in (-1, 0, 1)
        if not (di == 0 and dj == 0 and dk == 0)
    ]

    found = False
    while pq:
        _, cur_g, u = heapq.heappop(pq)
        if u in closed:
            continue
        closed.add(u)
        if u == goal_idx:
            found = True
            break

        pu = [xs[u[0]], ys[u[1]], zs[u[2]]]
        for di, dj, dk in neighbors_26:
            vi, vj, vk = u[0] + di, u[1] + dj, u[2] + dk
            if not (0 <= vi < nx and 0 <= vj < ny and 0 <= vk < nz):
                continue
            v = (vi, vj, vk)
            if v in closed or not valid_grid[vi][vj][vk]:
                continue
            pv = [xs[vi], ys[vj], zs[vk]]
            edge_clr = (
                scene.clearance
                if (u == start_idx or v == goal_idx)
                else req_clr
            )
            ok, seg_clr = _segment_valid(pu, pv, scene, min_clearance=edge_clr)
            if not ok:
                continue
            step_len = euclidean_distance(pu, pv)
            bias = bias_fn(pv) if bias_fn else 0.0
            if mode == "clearance":
                # Encourage high clearance while keeping paths reasonable.
                clr_bonus = 1.0 / max(0.05, seg_clr)
                cost_inc = step_len * (0.2 + clr_bonus) + bias
            else:
                cost_inc = step_len + bias
            tentative_g = cur_g + cost_inc
            if tentative_g < g_score.get(v, float("inf")):
                g_score[v] = tentative_g
                parent[v] = u
                h = euclidean_distance(pv, scene.goal)
                heapq.heappush(pq, (tentative_g + h, tentative_g, v))

    if not found:
        return None

    path: list[list[float]] = []
    cur: Optional[tuple[int, int, int]] = goal_idx
    while cur is not None:
        path.append([xs[cur[0]], ys[cur[1]], zs[cur[2]]])
        cur = parent.get(cur)
    path.reverse()
    path[0] = list(scene.start)
    path[-1] = list(scene.goal)
    return _shortcut_waypoints(path, scene, preserve_clearance=scene.clearance)


def _add_if_distinct(
    candidate: Optional[list[list[float]]],
    candidates: list[list[list[float]]],
    existing_routes: Sequence[Sequence[Sequence[float]]],
    distinct_threshold: float = 1.65,
) -> None:
    if candidate is None or len(candidate) < 2:
        return
    for prev in list(existing_routes) + candidates:
        if not routes_are_distinct(candidate, prev, threshold=distinct_threshold, step=0.04):
            return
    candidates.append(candidate)


def generate_candidate_routes(
    scene: SceneConstraints,
    strategy: str = "visibility_graph",
    preference: str = "shortest",
    avoid_routes: Sequence[Sequence[Sequence[float]]] = (),
    direction: Optional[str] = None,
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    """Generate candidate routes using the requested deterministic strategy.

    Returns a list of dicts: {"waypoints": [...], "strategy": ..., "note": ...}.
    """
    avoid_pts = _extract_avoid_interior(avoid_routes, scene.start, scene.goal)
    results: list[list[list[float]]] = []
    notes: list[str] = []

    if strategy == "direct":
        wp = [list(scene.start), list(scene.goal)]
        return [
            {
                "waypoints": wp,
                "strategy": "direct",
                "note": "Direct straight-line path from start to goal.",
            }
        ]

    if strategy == "visibility_graph":
        nodes = _build_roadmap_nodes(scene)
        mode = "clearance" if preference == "clearance" else "shortest"
        # First pass: primary preference
        r1 = _run_roadmap_dijkstra(
            nodes, scene, mode=mode, avoid_pts=avoid_pts, exclusion_radius=1.75
        )
        if r1 is not None:
            _add_if_distinct(r1, results, avoid_routes, distinct_threshold=1.6)
            notes.append(f"3D visibility roadmap ({mode}).")

        # Additional diverse passes on the same roadmap using exclusion tubes
        for _ in range(max_candidates * 2):
            if len(results) >= max_candidates:
                break
            comb_avoid = _extract_avoid_interior(
                list(avoid_routes) + results, scene.start, scene.goal
            )
            r_next = _run_roadmap_dijkstra(
                nodes, scene, mode=mode, avoid_pts=comb_avoid, exclusion_radius=1.8
            )
            if r_next is None:
                # Try alternate mode (e.g. wide clearance vs shortest) to uncover another corridor.
                alt_mode = "shortest" if mode == "clearance" else "clearance"
                r_next = _run_roadmap_dijkstra(
                    nodes, scene, mode=alt_mode, avoid_pts=comb_avoid, exclusion_radius=1.7
                )
            if r_next is not None:
                before = len(results)
                _add_if_distinct(r_next, results, avoid_routes, distinct_threshold=1.6)
                if len(results) > before:
                    notes.append("Visibility roadmap with route-exclusion tube.")
                    continue
            break

    elif strategy == "directional_bias":
        nodes = _build_roadmap_nodes(scene)
        mid_y = 0.5 * (scene.start[1] + scene.goal[1])
        mid_z = 0.5 * (scene.start[2] + scene.goal[2])
        dir_list = [direction] if direction else ["+y", "-y", "+z", "-z", "wide"]

        for dir_tag in dir_list:
            if len(results) >= max_candidates:
                break
            comb_avoid = _extract_avoid_interior(
                list(avoid_routes) + results, scene.start, scene.goal
            )

            def _make_penalty(tag: str) -> Any:
                def _pen(pt: list[float]) -> float:
                    if tag == "+y":
                        return 25.0 if pt[1] < mid_y - 0.1 else 0.0
                    if tag == "-y":
                        return 25.0 if pt[1] > mid_y + 0.1 else 0.0
                    if tag == "+z":
                        return 25.0 if pt[2] < mid_z + 0.3 else 0.0
                    if tag == "-z":
                        return 25.0 if pt[2] > mid_z - 0.3 else 0.0
                    if tag == "wide":
                        d_sg = math.hypot(pt[1] - mid_y, pt[2] - mid_z)
                        return max(0.0, 4.0 - d_sg) * 2.0
                    return 0.0

                return _pen

            mode = "clearance" if dir_tag == "wide" or preference == "clearance" else "shortest"
            cand = _run_roadmap_dijkstra(
                nodes,
                scene,
                mode=mode,
                avoid_pts=comb_avoid,
                exclusion_radius=1.7,
                node_penalty_fn=_make_penalty(dir_tag),
            )
            if cand is not None:
                before = len(results)
                _add_if_distinct(cand, results, avoid_routes, distinct_threshold=1.6)
                if len(results) > before:
                    notes.append(f"Directional corridor bias ({dir_tag}).")

    elif strategy == "grid_astar":
        mode = "clearance" if preference == "clearance" else "shortest"
        clearances = (
            [scene.clearance + 2.0, scene.clearance + 1.0, scene.clearance + 0.3, scene.clearance]
            if preference == "clearance"
            else [scene.clearance, scene.clearance + 0.5, scene.clearance + 1.5]
        )
        for req_clr in clearances:
            if len(results) >= max_candidates:
                break
            comb_avoid = _extract_avoid_interior(
                list(avoid_routes) + results, scene.start, scene.goal
            )
            cand = _grid_astar(
                scene,
                mode=mode,
                target_clearance=req_clr,
                avoid_pts=comb_avoid,
                exclusion_radius=1.75,
            )
            if cand is not None:
                before = len(results)
                _add_if_distinct(cand, results, avoid_routes, distinct_threshold=1.6)
                if len(results) > before:
                    notes.append(f"Adaptive 3D grid A* (target_clearance={req_clr:.2f} m).")

    elif strategy == "penalized_diverse":
        # Combines grid A* and roadmap at progressive offsets & clearances to discover any remaining distinct route.
        nodes = _build_roadmap_nodes(scene)
        for rad in (2.2, 1.8, 1.65):
            for mode in (
                ["clearance", "shortest"]
                if preference == "clearance"
                else ["shortest", "clearance"]
            ):
                if len(results) >= max_candidates:
                    break
                comb_avoid = _extract_avoid_interior(
                    list(avoid_routes) + results, scene.start, scene.goal
                )
                cand = _run_roadmap_dijkstra(
                    nodes, scene, mode=mode, avoid_pts=comb_avoid, exclusion_radius=rad
                )
                if cand is None:
                    cand = _grid_astar(
                        scene,
                        mode=mode,
                        target_clearance=scene.clearance,
                        avoid_pts=comb_avoid,
                        exclusion_radius=rad,
                    )
                if cand is not None:
                    before = len(results)
                    _add_if_distinct(cand, results, avoid_routes, distinct_threshold=1.55)
                    if len(results) > before:
                        notes.append(f"Penalized diverse search (mode={mode}, radius={rad} m).")

    return [
        {
            "waypoints": [[round(float(c), 4) for c in wp] for wp in wp_list],
            "strategy": strategy,
            "note": notes[idx] if idx < len(notes) else f"Generated via {strategy}.",
        }
        for idx, wp_list in enumerate(results[:max_candidates])
    ]

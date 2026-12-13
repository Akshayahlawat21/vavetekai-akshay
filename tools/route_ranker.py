"""Deterministic route ranking with exact tie-breaking rules."""

from __future__ import annotations

from functools import cmp_to_key
from typing import Sequence

from agent.models import PreferenceType, ValidatedRoute

TIE_TOL = 0.001


def _compare_routes(a: ValidatedRoute, b: ValidatedRoute, preference: PreferenceType) -> int:
    if preference == "shortest":
        if abs(a.length_m - b.length_m) > TIE_TOL:
            return -1 if a.length_m < b.length_m else 1
        if abs(a.min_clearance_m - b.min_clearance_m) > TIE_TOL:
            return -1 if a.min_clearance_m > b.min_clearance_m else 1
    else:  # "clearance"
        if abs(a.min_clearance_m - b.min_clearance_m) > TIE_TOL:
            return -1 if a.min_clearance_m > b.min_clearance_m else 1
        if abs(a.length_m - b.length_m) > TIE_TOL:
            return -1 if a.length_m < b.length_m else 1

    if len(a.waypoints) != len(b.waypoints):
        return -1 if len(a.waypoints) < len(b.waypoints) else 1

    if a.waypoints != b.waypoints:
        return -1 if a.waypoints < b.waypoints else 1

    return 0


def rank_routes(
    routes: Sequence[ValidatedRoute], preference: PreferenceType = "shortest"
) -> list[ValidatedRoute]:
    """Rank valid routes according to preference and exact tie-breaking rules.

    Re-assigns rank 1..N and canonical IDs R1..RN (or keeps stable IDs if desired;
    assigning R1..R3 in rank order matches sample_result_case_a.json).
    """
    sorted_routes = sorted(
        routes, key=cmp_to_key(lambda a, b: _compare_routes(a, b, preference))
    )
    ranked: list[ValidatedRoute] = []
    for idx, route in enumerate(sorted_routes[:3], start=1):
        ranked.append(
            ValidatedRoute(
                id=f"R{idx}",
                rank=idx,
                waypoints=route.waypoints,
                length_m=route.length_m,
                min_clearance_m=route.min_clearance_m,
                validation=route.validation,
            )
        )
    return ranked

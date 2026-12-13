"""Tool definitions, deterministic dispatch, bounded retries, and logging."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from agent.models import (
    MalformedInputError,
    RejectedRoute,
    ToolExecutionError,
    ValidatedRoute,
)
from agent.state_manager import StateManager
from tools.feasibility import FeasibilityResult, check_feasibility
from tools.geometry import routes_are_distinct
from tools.logger import EventLogger
from tools.route_generator import generate_candidate_routes
from tools.route_ranker import rank_routes
from tools.route_validator import build_validated_or_rejected


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "update_constraints",
            "description": (
                "Update one or more planning constraints or obstacle sets while preserving "
                "all unmodified constraints from the active scene/session."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "case_ref": {
                        "type": "string",
                        "description": "Optional full case name to load (e.g. 'Case B').",
                    },
                    "obstacles_from_case": {
                        "type": "string",
                        "description": "Case reference whose obstacles should replace the current obstacles (e.g. 'Case B').",
                    },
                    "preference": {
                        "type": "string",
                        "enum": ["shortest", "clearance"],
                        "description": "Optimization objective.",
                    },
                    "max_altitude": {"type": "number", "description": "New altitude cap in metres."},
                    "max_distance": {"type": "number", "description": "New distance limit in metres."},
                    "clearance": {"type": "number", "description": "New minimum obstacle clearance in metres."},
                    "add_obstacles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "min": {"type": "array", "items": {"type": "number"}},
                                "max": {"type": "array", "items": {"type": "number"}},
                            },
                            "required": ["id", "min", "max"],
                        },
                    },
                    "remove_obstacle_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_feasibility",
            "description": (
                "Deterministically check whether the current scene has a mathematically proven "
                "infeasibility (e.g., invalid start/goal, distance limit, or blocking wall)."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_routes",
            "description": (
                "Generate candidate 3D routes using a deterministic path-planning strategy. "
                "Counts as 1 planning attempt (max 12). Must be followed by validate_routes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "strategy": {
                        "type": "string",
                        "enum": [
                            "direct",
                            "visibility_graph",
                            "directional_bias",
                            "grid_astar",
                            "penalized_diverse",
                        ],
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["+y", "-y", "+z", "-z", "wide"],
                        "description": "Optional directional bias for directional_bias strategy.",
                    },
                    "max_candidates": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "default": 3,
                    },
                },
                "required": ["strategy"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_routes",
            "description": (
                "Validate candidate routes at segment level (bounds, altitude, obstacle clearance, "
                "distance, max 30 waypoints) and enforce >= 1.5 m distinctness against existing valid routes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional indices from the last generate_routes output; validates all pending candidates if omitted.",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_routes",
            "description": (
                "Rank all validated distinct routes using the active preference ('shortest' or 'clearance') "
                "and exact tie-breaking rules."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


class ToolRegistry:
    """Executes deterministic navigation tools with bounded retries and JSONL logging."""

    def __init__(
        self,
        state: StateManager,
        logger: EventLogger,
        max_tool_retries: int = 3,
        tool_interceptor: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> None:
        self.state = state
        self.logger = logger
        self.max_tool_retries = max_tool_retries
        self.tool_interceptor = tool_interceptor
        self.pending_candidates: list[dict[str, Any]] = []
        self.last_feasibility: Optional[FeasibilityResult] = None
        self.ranked_routes: list[ValidatedRoute] = []
        self._candidate_counter = 0
        self._rejected_counter = 0

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run a tool call with up to `max_tool_retries` retries on ToolExecutionError."""
        self.logger.log("tool_call", tool=name, arguments=arguments)
        last_exc: Optional[Exception] = None

        for attempt_num in range(self.max_tool_retries + 1):
            try:
                if self.tool_interceptor is not None:
                    self.tool_interceptor(name, arguments)
                result = self._dispatch(name, arguments)
                self.logger.log(
                    "tool_result",
                    tool=name,
                    retry_attempt=attempt_num,
                    ok=True,
                    summary=self._summarize_result(name, result),
                )
                return result
            except MalformedInputError:
                raise
            except ToolExecutionError as exc:
                last_exc = exc
                self.logger.log(
                    "tool_error",
                    tool=name,
                    retry_attempt=attempt_num,
                    error=str(exc),
                )
                if attempt_num < self.max_tool_retries:
                    self.logger.log(
                        "tool_retry",
                        tool=name,
                        next_retry=attempt_num + 1,
                        max_retries=self.max_tool_retries,
                    )
                    continue
                break
            except Exception as exc:
                last_exc = ToolExecutionError(f"Unexpected tool failure in '{name}': {exc}")
                self.logger.log(
                    "tool_error",
                    tool=name,
                    retry_attempt=attempt_num,
                    error=str(last_exc),
                )
                if attempt_num < self.max_tool_retries:
                    self.logger.log(
                        "tool_retry",
                        tool=name,
                        next_retry=attempt_num + 1,
                        max_retries=self.max_tool_retries,
                    )
                    continue
                break

        raise ToolExecutionError(
            f"Tool '{name}' failed after {self.max_tool_retries} retries: {last_exc}"
        )

    def _dispatch(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "update_constraints":
            res = self.state.apply_constraint_updates(
                case_ref=args.get("case_ref"),
                obstacles_from_case=args.get("obstacles_from_case"),
                preference=args.get("preference"),
                max_altitude=args.get("max_altitude"),
                max_distance=args.get("max_distance"),
                clearance=args.get("clearance"),
                add_obstacles=args.get("add_obstacles"),
                remove_obstacle_ids=args.get("remove_obstacle_ids"),
            )
            # If geometric constraints changed, invalidate prior routes so we replan cleanly.
            geo_keys = {
                "case_ref",
                "obstacles_from_case",
                "max_altitude",
                "max_distance",
                "clearance",
                "add_obstacles",
                "remove_obstacle_ids",
            }
            if any(args.get(k) is not None for k in geo_keys):
                self.state.valid_routes = []
                self.state.rejected_routes = []
                self.pending_candidates = []
                self.ranked_routes = []
                self.last_feasibility = None
            return res

        if name == "check_feasibility":
            feas = check_feasibility(self.state.scene)
            self.last_feasibility = feas
            return {
                "proven_infeasible": feas.proven_infeasible,
                "code": feas.code,
                "reason": feas.reason,
            }

        if name == "generate_routes":
            if self.state.attempts >= self.state.max_attempts:
                return {
                    "error": "Planning attempt budget exhausted (12/12).",
                    "attempts": self.state.attempts,
                    "max_attempts": self.state.max_attempts,
                    "candidates": [],
                }
            strategy = args.get("strategy", "visibility_graph")
            direction = args.get("direction")
            max_cands = int(args.get("max_candidates", 3))
            self.state.attempts += 1

            avoid_wps = [r.waypoints for r in self.state.valid_routes]
            cands = generate_candidate_routes(
                self.state.scene,
                strategy=strategy,
                preference=self.state.scene.preference,
                avoid_routes=avoid_wps,
                direction=direction,
                max_candidates=max_cands,
            )
            self.pending_candidates = cands
            return {
                "attempt": self.state.attempts,
                "max_attempts": self.state.max_attempts,
                "strategy": strategy,
                "candidate_count": len(cands),
                "candidates": [
                    {
                        "index": i,
                        "waypoint_count": len(c["waypoints"]),
                        "waypoints": c["waypoints"],
                        "note": c.get("note", ""),
                    }
                    for i, c in enumerate(cands)
                ],
            }

        if name == "validate_routes":
            if not self.pending_candidates:
                return {
                    "accepted": [],
                    "rejected": [],
                    "non_distinct_skipped": [],
                    "total_valid_distinct": len(self.state.valid_routes),
                }

            indices = args.get("candidate_indices")
            if indices is None:
                selected = list(enumerate(self.pending_candidates))
            else:
                selected = [
                    (i, self.pending_candidates[i])
                    for i in indices
                    if 0 <= i < len(self.pending_candidates)
                ]

            accepted_out: list[dict[str, Any]] = []
            rejected_out: list[dict[str, Any]] = []
            non_distinct_out: list[dict[str, Any]] = []

            for _, cand in selected:
                self._candidate_counter += 1
                temp_id = f"C{self._candidate_counter}"
                valid_r, rejected_r, outcome = build_validated_or_rejected(
                    temp_id, cand["waypoints"], self.state.scene
                )

                if rejected_r is not None:
                    self._rejected_counter += 1
                    rejected_r.id = f"X{self._rejected_counter}"
                    self.state.rejected_routes.append(rejected_r)
                    rejected_out.append(
                        {
                            "id": rejected_r.id,
                            "failed_checks": rejected_r.failed_checks,
                            "reason": rejected_r.reason,
                        }
                    )
                    self.logger.log(
                        "route_validation",
                        attempt=self.state.attempts,
                        route_id=rejected_r.id,
                        valid=False,
                        failed_checks=rejected_r.failed_checks,
                        reason=rejected_r.reason,
                    )
                    continue

                assert valid_r is not None
                is_distinct = all(
                    routes_are_distinct(valid_r.waypoints, prev.waypoints, threshold=1.5, step=0.02)
                    for prev in self.state.valid_routes
                )
                if not is_distinct:
                    non_distinct_out.append(
                        {
                            "length_m": valid_r.length_m,
                            "min_clearance_m": valid_r.min_clearance_m,
                            "reason": "Route is not >= 1.5 m distinct from an already-validated route.",
                        }
                    )
                    self.logger.log(
                        "route_validation",
                        attempt=self.state.attempts,
                        route_id=temp_id,
                        valid=True,
                        distinct=False,
                    )
                    continue

                if len(self.state.valid_routes) < 3:
                    valid_r.id = f"V{len(self.state.valid_routes) + 1}"
                    self.state.valid_routes.append(valid_r)
                    accepted_out.append(
                        {
                            "id": valid_r.id,
                            "length_m": valid_r.length_m,
                            "min_clearance_m": valid_r.min_clearance_m,
                            "waypoints": valid_r.waypoints,
                        }
                    )
                    self.logger.log(
                        "route_validation",
                        attempt=self.state.attempts,
                        route_id=valid_r.id,
                        valid=True,
                        distinct=True,
                        length_m=valid_r.length_m,
                        min_clearance_m=valid_r.min_clearance_m,
                    )

            self.pending_candidates = []
            return {
                "accepted": accepted_out,
                "rejected": rejected_out,
                "non_distinct_skipped": non_distinct_out,
                "total_valid_distinct": len(self.state.valid_routes),
            }

        if name == "rank_routes":
            ranked = rank_routes(
                self.state.valid_routes, preference=self.state.scene.preference
            )
            self.ranked_routes = ranked
            return {
                "preference": self.state.scene.preference,
                "recommended_route_id": ranked[0].id if ranked else None,
                "routes": [r.to_dict() for r in ranked],
            }

        raise ToolExecutionError(f"Unknown tool '{name}'.")

    @staticmethod
    def _summarize_result(name: str, result: dict[str, Any]) -> str:
        if name == "update_constraints":
            return f"updated={result.get('updated')}"
        if name == "check_feasibility":
            return f"proven_infeasible={result.get('proven_infeasible')} code={result.get('code')}"
        if name == "generate_routes":
            return f"attempt={result.get('attempt')} strategy={result.get('strategy')} cands={result.get('candidate_count')}"
        if name == "validate_routes":
            return f"accepted={len(result.get('accepted', []))} rejected={len(result.get('rejected', []))} total_valid={result.get('total_valid_distinct')}"
        if name == "rank_routes":
            return f"recommended={result.get('recommended_route_id')} count={len(result.get('routes', []))}"
        return json.dumps(result)[:120]

"""System prompt and dynamic state summary builder for the 3D navigation LLM agent."""

from __future__ import annotations

from typing import Any

from agent.state_manager import StateManager

SYSTEM_PROMPT = """You are an Autonomous 3D Navigation AI Agent controlling a virtual point drone.
Your job is to interpret the user's natural-language instructions, manage constraints, call deterministic navigation tools, reject invalid routes, retry with alternative strategies if needed, and recommend the best valid route.

CRITICAL RULES:
1. NEVER invent, estimate, or alter waypoints, route lengths, clearances, or validation results. All geometry, route generation, validation, feasibility checks, and ranking MUST come from tool calls.
2. NEVER label an unvalidated route as valid. Only routes that pass `validate_routes` are valid.
3. NEVER claim a scene is infeasible unless `check_feasibility` proves infeasibility (`proven_infeasible: true`). Otherwise, if you exhaust the 12-attempt planning budget without finding a route, report `not_found` (or `partial` if 1-2 distinct routes were found).
4. Respect incremental session constraints: when the user modifies only certain constraints (e.g., "Use case B obstacles and limit altitude to 4 m." or "Now find the route with the greatest clearance"), call `update_constraints` ONLY for the changed parameters so all unmodified constraints remain intact.
5. Planning budget: at most 12 planning attempts (`generate_routes` + `validate_routes`). Aim for 3 genuinely distinct valid routes (>= 1.5 m apart).
6. When a candidate route is rejected by `validate_routes`, examine `failed_checks` and retry `generate_routes` using a different strategy (e.g., `visibility_graph`, `directional_bias`, `grid_astar`, or `penalized_diverse`).
7. Once you have 3 distinct valid routes (or exhausted options / proved infeasibility), call `rank_routes` (if >= 1 valid route exists) and then provide a concise final explanation quoting the exact computed metrics (`length_m`, `min_clearance_m`, `recommended_route_id`) from the tool outputs.
"""


def build_user_context(state: StateManager, request: str) -> str:
    """Render the current scene, constraints, and request for the LLM."""
    obs_desc = ", ".join(
        f"{o.id}(min={o.min}, max={o.max})" for o in state.scene.obstacles
    ) or "none"
    return (
        f"User request: {request}\n\n"
        f"Current scene state:\n"
        f"- scene_id: {state.scene.scene_id}\n"
        f"- bounds: min={state.scene.bounds.min}, max={state.scene.bounds.max}\n"
        f"- start: {state.scene.start}\n"
        f"- goal: {state.scene.goal}\n"
        f"- max_altitude: {state.scene.max_altitude} m\n"
        f"- max_distance: {state.scene.max_distance} m\n"
        f"- clearance: {state.scene.clearance} m\n"
        f"- preference: {state.scene.preference}\n"
        f"- obstacles: {obs_desc}\n"
        f"- planning_attempts_used: {state.attempts}/{state.max_attempts}\n"
    )

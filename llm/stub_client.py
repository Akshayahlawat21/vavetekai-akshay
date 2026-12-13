"""Offline deterministic stub LLM client for testing and offline execution.

Participates in the full multi-turn tool-calling agent loop: parses natural-language
requests, calls deterministic tools, reacts to validation rejections or infeasibility,
switches route-generation strategies across retries, and writes grounded explanations.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from llm.base import LLMClient, LLMResponse, ToolCall


def parse_nl_constraint_updates(request: str) -> dict[str, Any]:
    """Extract structured constraint deltas from natural-language instructions."""
    updates: dict[str, Any] = {}
    low = request.lower()

    # Case references: e.g., "Use case B obstacles", "load case C"
    case_match = re.search(r"\b(case[\s_-]*[a-z0-9]+)\b", request, flags=re.IGNORECASE)
    if case_match:
        ref = case_match.group(1)
        if "obstacle" in low:
            updates["obstacles_from_case"] = ref
        else:
            updates["case_ref"] = ref

    # Optimization preference
    if any(
        kw in low
        for kw in (
            "greatest clearance",
            "maximum clearance",
            "max clearance",
            "safest",
            "highest clearance",
        )
    ):
        updates["preference"] = "clearance"
    elif "shortest" in low:
        updates["preference"] = "shortest"

    # Altitude limit: e.g., "limit altitude to 4 m", "altitude cap 6 metres"
    alt_match = re.search(
        r"(?:altitude(?:\s+limit|\s+cap)?\s*(?:to|of|=|:)?\s*|max[_\s]+altitude\s*(?:to|of|=|:)?\s*)(\d+(?:\.\d+)?)\s*(?:m|metres|meters)?",
        low,
    )
    if alt_match:
        updates["max_altitude"] = float(alt_match.group(1))

    # Distance limit: e.g., "max distance 25 m", "limit distance to 20 m"
    dist_match = re.search(
        r"(?:(?:max[_\s]+)?distance(?:\s+limit)?\s*(?:to|of|=|:)?\s*)(\d+(?:\.\d+)?)\s*(?:m|metres|meters)?",
        low,
    )
    if dist_match:
        updates["max_distance"] = float(dist_match.group(1))

    # Minimum clearance: e.g., "clearance of 1.0 m", "minimum clearance to 0.8 m"
    clr_match = re.search(
        r"(?:(?:min(?:imum)?\s+)?clearance\s*(?:to|of|=|:)?\s*)(\d+(?:\.\d+)?)\s*(?:m|metres|meters)?",
        low,
    )
    if clr_match:
        updates["clearance"] = float(clr_match.group(1))

    return updates


class StubLLMClient(LLMClient):
    """Rule-driven tool-calling stub that exercises the exact agent loop offline."""

    provider_name = "stub"

    def __init__(self) -> None:
        self._call_seq = 0

    def _next_id(self) -> str:
        self._call_seq += 1
        return f"stub_call_{self._call_seq}"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")
        req_match = re.search(r"User request:\s*(.+)", user_msg)
        request_text = req_match.group(1).strip() if req_match else user_msg

        # Inspect tool history in messages.
        tool_history: list[tuple[str, dict[str, Any]]] = []
        last_tool_name: Optional[str] = None
        last_tool_result: Optional[dict[str, Any]] = None

        id_to_name: dict[str, str] = {}
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    id_to_name[tc["id"]] = fn.get("name", "")
            elif m["role"] == "tool":
                tname = id_to_name.get(m.get("tool_call_id", ""), "")
                try:
                    tdata = json.loads(m.get("content", "{}"))
                except json.JSONDecodeError:
                    tdata = {}
                tool_history.append((tname, tdata))
                last_tool_name = tname
                last_tool_result = tdata

        used_tools = [t[0] for t in tool_history]

        # Step 1: Parse NL constraint deltas and apply if any exist and haven't been applied yet.
        if "update_constraints" not in used_tools:
            updates = parse_nl_constraint_updates(request_text)
            if updates:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id=self._next_id(),
                            name="update_constraints",
                            arguments=updates,
                        )
                    ]
                )

        # Step 2: Run feasibility check before planning.
        if "check_feasibility" not in used_tools:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="check_feasibility",
                        arguments={},
                    )
                ]
            )

        # Check feasibility result.
        feas_results = [res for name, res in tool_history if name == "check_feasibility"]
        if feas_results and feas_results[-1].get("proven_infeasible"):
            reason = feas_results[-1].get("reason", "No feasible route exists.")
            return LLMResponse(
                content=f"Navigation is provably infeasible: {reason}"
            )

        # Step 3: If we just generated routes, validate them.
        if last_tool_name == "generate_routes":
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="validate_routes",
                        arguments={},
                    )
                ]
            )

        # Step 4: Check how many valid distinct routes we have and how many attempts remain.
        val_results = [res for name, res in tool_history if name == "validate_routes"]
        total_valid = val_results[-1].get("total_valid_distinct", 0) if val_results else 0
        gen_calls = [res for name, res in tool_history if name == "generate_routes"]
        attempts_used = len(gen_calls)

        # Strategy progression: first try direct (tests obstacle self-correction & handles clear scenes),
        # then visibility_graph, directional_bias, grid_astar, penalized_diverse.
        strategy_plan: list[tuple[str, dict[str, Any]]] = [
            ("direct", {"strategy": "direct", "max_candidates": 1}),
            ("visibility_graph", {"strategy": "visibility_graph", "max_candidates": 3}),
            ("directional_bias", {"strategy": "directional_bias", "max_candidates": 3}),
            ("grid_astar", {"strategy": "grid_astar", "max_candidates": 3}),
            ("penalized_diverse", {"strategy": "penalized_diverse", "max_candidates": 3}),
            ("directional_bias", {"strategy": "directional_bias", "direction": "+y", "max_candidates": 2}),
            ("directional_bias", {"strategy": "directional_bias", "direction": "-y", "max_candidates": 2}),
            ("directional_bias", {"strategy": "directional_bias", "direction": "+z", "max_candidates": 2}),
            ("directional_bias", {"strategy": "directional_bias", "direction": "wide", "max_candidates": 2}),
        ]

        # If we don't yet have 3 valid distinct routes and have attempts left in our plan:
        if total_valid < 3 and attempts_used < len(strategy_plan) and attempts_used < 12:
            # Skip remaining strategies if direct already succeeded AND user only asked for 1 route?
            # No, we always try to find up to 3 distinct valid routes per spec!
            _, args = strategy_plan[attempts_used]
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="generate_routes",
                        arguments=args,
                    )
                ]
            )

        # Step 5: Rank routes if we have at least 1 valid route and haven't ranked yet.
        if total_valid > 0 and "rank_routes" not in used_tools:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=self._next_id(),
                        name="rank_routes",
                        arguments={},
                    )
                ]
            )

        # Step 6: Produce final grounded summary citing exact computed metrics.
        rank_results = [res for name, res in tool_history if name == "rank_routes"]
        if rank_results and rank_results[-1].get("routes"):
            ranked = rank_results[-1]["routes"]
            pref = rank_results[-1].get("preference", "shortest")
            best = ranked[0]
            rejected_count = sum(len(v.get("rejected", [])) for v in val_results)
            return LLMResponse(
                content=(
                    f"Recommended route {best['id']} (preference: {pref}) among {len(ranked)} "
                    f"distinct valid route(s): length {best['length_m']:.3f} m with minimum "
                    f"obstacle clearance {best['min_clearance_m']:.3f} m "
                    f"(evaluated across {attempts_used} planning attempt(s), "
                    f"{rejected_count} invalid candidate(s) rejected)."
                )
            )

        return LLMResponse(
            content=(
                f"No valid route was found after {attempts_used} planning attempts; "
                "infeasibility was not proven."
            )
        )

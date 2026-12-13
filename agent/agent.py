"""LLM-driven 3D navigation agent orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

from agent.models import (
    ErrorInfo,
    MalformedInputError,
    Shortfall,
    ToolExecutionError,
    validate_result_against_schema,
)
from agent.prompt import SYSTEM_PROMPT, build_user_context
from agent.state_manager import StateManager
from agent.tool_registry import TOOL_SCHEMAS, ToolRegistry
from llm.base import LLMClient, LLMError, LLMResponse
from llm.factory import create_llm_client
from tools.logger import EventLogger
from tools.route_ranker import rank_routes


class NavigationAgent:
    """Coordinates LLM reasoning, deterministic tool execution, retries, and result emission."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        log_path: str | Path = "logs/agent_events.jsonl",
        max_llm_retries: int = 3,
        max_tool_retries: int = 3,
        tool_interceptor: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> None:
        self.llm_client = llm_client
        self.log_path = Path(log_path)
        self.max_llm_retries = max_llm_retries
        self.max_tool_retries = max_tool_retries
        self.tool_interceptor = tool_interceptor

    def _call_llm_with_retry(
        self,
        llm: LLMClient,
        messages: list[dict[str, Any]],
        logger: EventLogger,
    ) -> LLMResponse:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_llm_retries + 1):
            try:
                return llm.chat(messages=messages, tools=TOOL_SCHEMAS)
            except LLMError as exc:
                last_exc = exc
                logger.log(
                    "llm_error",
                    retry_attempt=attempt,
                    provider=llm.provider_name,
                    error=str(exc),
                )
                if attempt < self.max_llm_retries:
                    logger.log(
                        "llm_retry",
                        next_retry=attempt + 1,
                        max_retries=self.max_llm_retries,
                    )
                    continue
                break
        raise LLMError(
            f"LLM provider '{llm.provider_name}' failed after {self.max_llm_retries} retries: {last_exc}"
        )

    def run(
        self,
        scene_path: str | Path,
        request: str,
        session_path: Optional[str | Path] = None,
    ) -> dict[str, Any]:
        """Execute one navigation planning request and return a schema-valid result dict."""
        logger = EventLogger(self.log_path)
        logger.log(
            "run_started",
            scene_path=str(scene_path),
            request=request,
            session_path=str(session_path) if session_path else None,
        )

        if not isinstance(request, str) or not request.strip():
            return self._build_error_result(
                scene_id="unknown",
                request=str(request or ""),
                error=ErrorInfo(
                    code="MALFORMED_INPUT",
                    message="User request must be a non-empty string.",
                ),
                logger=logger,
            )

        try:
            state = StateManager.initialize(scene_path=scene_path, session_path=session_path)
        except MalformedInputError as exc:
            return self._build_error_result(
                scene_id="unknown",
                request=request,
                error=ErrorInfo(code="MALFORMED_INPUT", message=str(exc)),
                logger=logger,
            )

        try:
            llm = self.llm_client or create_llm_client()
        except LLMError as exc:
            return self._build_error_result(
                scene_id=state.scene.scene_id,
                request=request,
                error=ErrorInfo(code="LLM_FAILURE", message=str(exc)),
                logger=logger,
            )

        registry = ToolRegistry(
            state=state,
            logger=logger,
            max_tool_retries=self.max_tool_retries,
            tool_interceptor=self.tool_interceptor,
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_context(state, request)},
        ]

        final_llm_text = ""
        # Allow enough turns for constraint update, feasibility, 12 generate+validate cycles, and ranking.
        max_agent_turns = 36

        try:
            for _ in range(max_agent_turns):
                response = self._call_llm_with_retry(llm, messages, logger)

                if response.tool_calls:
                    assistant_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in response.tool_calls
                        ],
                    }
                    messages.append(assistant_msg)

                    for tc in response.tool_calls:
                        tool_output = registry.execute_tool(tc.name, tc.arguments)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(tool_output),
                            }
                        )
                    continue

                final_llm_text = (response.content or "").strip()
                break

        except MalformedInputError as exc:
            return self._build_error_result(
                scene_id=state.scene.scene_id,
                request=request,
                error=ErrorInfo(code="MALFORMED_INPUT", message=str(exc)),
                logger=logger,
                attempts=state.attempts,
            )
        except ToolExecutionError as exc:
            return self._build_error_result(
                scene_id=state.scene.scene_id,
                request=request,
                error=ErrorInfo(code="TOOL_FAILURE", message=str(exc)),
                logger=logger,
                attempts=state.attempts,
            )
        except LLMError as exc:
            return self._build_error_result(
                scene_id=state.scene.scene_id,
                request=request,
                error=ErrorInfo(code="LLM_FAILURE", message=str(exc)),
                logger=logger,
                attempts=state.attempts,
            )

        # Build deterministic final result strictly from validated routes & feasibility state.
        valid_routes = list(state.valid_routes)
        ranked = (
            list(registry.ranked_routes)
            if registry.ranked_routes
            else (
                rank_routes(valid_routes, preference=state.scene.preference)
                if valid_routes
                else []
            )
        )

        feas = registry.last_feasibility
        shortfall: Optional[Shortfall] = None

        if len(ranked) == 3:
            status = "ok"
        elif 1 <= len(ranked) <= 2:
            status = "partial"
            if state.attempts >= state.max_attempts:
                shortfall = Shortfall(
                    kind="budget_exhausted",
                    code="SEARCH_BUDGET_EXHAUSTED",
                    reason=(
                        f"Found {len(ranked)} distinct valid route(s) before reaching the "
                        f"{state.max_attempts}-attempt search limit."
                    ),
                )
            else:
                shortfall = Shortfall(
                    kind="budget_exhausted",
                    code="FEWER_DISTINCT_ROUTES_EXIST",
                    reason=(
                        f"Found {len(ranked)} distinct valid route(s); additional distinct "
                        f"corridors (>= 1.5 m separation) could not be found."
                    ),
                )
        elif feas is not None and feas.proven_infeasible:
            status = "infeasible"
            code = feas.code or "WALL_SEPARATES_START_GOAL"
            reason = feas.reason or "No valid route exists under the current constraints."
            if len(reason) < 10:
                reason = f"Infeasible scene: {reason}"
            shortfall = Shortfall(kind="proven", code=code, reason=reason)
        else:
            status = "not_found"
            shortfall = Shortfall(
                kind="budget_exhausted",
                code="SEARCH_BUDGET_EXHAUSTED",
                reason=(
                    f"No valid route was found within {state.attempts} planning attempt(s), "
                    "and infeasibility was not mathematically proven."
                ),
            )

        explanation = self._build_grounded_explanation(
            status=status,
            preference=state.scene.preference,
            ranked=ranked,
            rejected_count=len(state.rejected_routes),
            attempts=state.attempts,
            shortfall=shortfall,
            llm_text=final_llm_text,
        )

        result: dict[str, Any] = {
            "schema_version": "1.0",
            "scene_id": state.scene.scene_id,
            "request": request,
            "status": status,
            "preference": state.scene.preference,
            "constraints_applied": state.scene.to_constraints_applied(),
            "routes": [r.to_dict() for r in ranked],
            "recommended_route_id": ranked[0].id if ranked else None,
            "attempts": state.attempts,
            "max_attempts": state.max_attempts,
            "explanation": explanation,
        }

        if state.rejected_routes:
            result["rejected_routes"] = [r.to_dict() for r in state.rejected_routes]
        if shortfall is not None:
            result["shortfall"] = shortfall.to_dict()

        validate_result_against_schema(result)
        state.save_session(result)

        logger.log(
            "decision_summary",
            scene_id=state.scene.scene_id,
            status=status,
            preference=state.scene.preference,
            recommended_route_id=result["recommended_route_id"],
            valid_routes=len(ranked),
            rejected_routes=len(state.rejected_routes),
            attempts=state.attempts,
            explanation=explanation,
        )
        return result

    def _build_error_result(
        self,
        scene_id: str,
        request: str,
        error: ErrorInfo,
        logger: EventLogger,
        attempts: int = 0,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": "1.0",
            "scene_id": scene_id or "unknown",
            "request": request,
            "status": "error",
            "preference": None,
            "constraints_applied": None,
            "routes": [],
            "recommended_route_id": None,
            "attempts": min(12, max(0, attempts)),
            "max_attempts": 12,
            "error": error.to_dict(),
            "explanation": f"Execution failed ({error.code}): {error.message}",
        }
        validate_result_against_schema(result)
        logger.log(
            "decision_summary",
            scene_id=result["scene_id"],
            status="error",
            error_code=error.code,
            error_message=error.message,
        )
        return result

    @staticmethod
    def _build_grounded_explanation(
        *,
        status: str,
        preference: str,
        ranked: list[Any],
        rejected_count: int,
        attempts: int,
        shortfall: Optional[Shortfall],
        llm_text: str,
    ) -> str:
        if ranked:
            best = ranked[0]
            metrics_summary = (
                f"Recommended route {best.id} (preference: {preference}) among {len(ranked)} "
                f"distinct valid route(s): length {best.length_m:.3f} m, minimum clearance "
                f"{best.min_clearance_m:.3f} m ({attempts} attempt(s), {rejected_count} rejected)."
            )
            # Include LLM text if it already quotes the exact recommended route ID and metrics.
            if (
                llm_text
                and best.id in llm_text
                and f"{best.length_m:.3f}" in llm_text
                and f"{best.min_clearance_m:.3f}" in llm_text
            ):
                return llm_text
            return metrics_summary

        if shortfall is not None:
            if llm_text and len(llm_text) >= 10:
                return llm_text
            return shortfall.reason

        return llm_text or f"Completed with status '{status}' after {attempts} attempt(s)."

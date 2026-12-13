"""One-command CLI entrypoint for the Autonomous 3D Navigation AI Agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Optional

from agent.agent import NavigationAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous 3D Navigation AI Agent"
    )
    parser.add_argument(
        "--scene",
        required=True,
        help="Path to the input scene JSON file (e.g., datasets/case_a.json).",
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Natural-language navigation instruction.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output path for the result JSON file (e.g., results/result_A.json).",
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Optional path to persistent session JSON file.",
    )
    parser.add_argument(
        "--log",
        default="logs/agent_events.jsonl",
        help="Path to JSONL event log file (default: logs/agent_events.jsonl).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    agent = NavigationAgent(log_path=args.log)
    result = agent.run(
        scene_path=args.scene,
        request=args.request,
        session_path=args.session,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    status = result.get("status")
    if status == "error":
        err = result.get("error", {})
        print(
            f"[status=error] {err.get('code', 'ERROR')}: {err.get('message', '')} -> {out_path}"
        )
    else:
        print(
            f"[status={status}] scene={result.get('scene_id')} "
            f"recommended={result.get('recommended_route_id')} "
            f"routes={len(result.get('routes', []))} "
            f"attempts={result.get('attempts')} -> {out_path}"
        )

    # Spec: Exit code 0 whenever a result file was written (including infeasible and error results).
    return 0


if __name__ == "__main__":
    sys.exit(main())

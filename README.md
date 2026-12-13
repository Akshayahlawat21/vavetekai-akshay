# Autonomous 3D Navigation AI Agent

An LLM-driven Autonomous 3D Navigation AI Agent that interprets natural-language flight instructions, manages persistent planning constraints across sessions, calls deterministic 3D geometry and path-planning tools, rejects invalid routes at the continuous segment level, retries with alternative strategies (up to 12 planning attempts), mathematically proves infeasibility when possible, and recommends the optimal route according to user preference.

---

## Architecture & Workflow

```mermaid
flowchart TD
    U["User CLI Request (--scene, --request, --out, --session)"] --> SM["StateManager (Load scene or restore session.json)"]
    SM --> AG["NavigationAgent (LLM Tool-Calling Loop, max 3 retries/call)"]
    AG <--> LLM["Configurable LLM Provider (OpenAI-compatible / Ollama / Stub)"]
    AG --> TR["ToolRegistry (Max 12 planning attempts, JSONL EventLogger)"]
    TR --> UC["update_constraints (Preserves unmodified constraints)"]
    TR --> CF["check_feasibility (Exact convex cell-decomposition prover)"]
    TR --> GR["generate_routes (direct, visibility_graph, directional_bias, grid_astar, penalized_diverse)"]
    TR --> VR["validate_routes (Exact analytical segment-to-AABB clearance, bounds, altitude, distance, 1.5m distinctness)"]
    TR --> RR["rank_routes (shortest / clearance + 0.001m tie-breakers)"]
    VR -->|Rejected candidates| AG
    RR --> OUT["Schema-validated result.json + session.json + logs/agent_events.jsonl"]
```

### Design Principles
- **Strict LLM vs. Deterministic Separation**: The LLM interprets instructions, selects strategies, inspects validation feedback, and triggers retries. All route generation, Euclidean length calculation, analytical segment-to-box clearance, distinctness sampling (`0.02 m`), ranking, and infeasibility proofs are executed by deterministic Python code.
- **Exact Segment-Level Validation**: `tools/geometry.py` computes the exact global minimum Euclidean distance between each 3D line segment and every axis-aligned obstacle box via convex piecewise-quadratic minimization on $t \in [0, 1]$ (tolerance `1e-6 m`).
- **Honesty & Proven Infeasibility**: `tools/feasibility.py` partitions the allowed 3D volume using obstacle/clearance hyperplanes and checks whether all 8 corners of each blocking cell lie strictly inside `clearance - 1e-6` (guaranteed by convexity of point-to-box distance). Only when start and goal are mathematically disconnected (or start/goal/distance constraints are violated) is `status: "infeasible"` (`shortfall.kind: "proven"`) reported; otherwise exhausting 12 attempts reports `"not_found"`.

---

## Project Structure

```text
.
├── run.py                          # One-command CLI entrypoint
├── requirements.txt                # Python dependencies
├── pytest.ini                      # Pytest configuration
├── .env.example                    # LLM provider configuration template (no secrets)
├── README.md
├── agent/
│   ├── agent.py                    # LLM tool-calling orchestrator & schema enforcement
│   ├── models.py                   # Scene, route, shortfall, error models & JSON Schema check
│   ├── prompt.py                   # System prompt & dynamic state context builder
│   ├── state_manager.py            # Session state persistence & incremental constraint deltas
│   └── tool_registry.py            # Tool schemas, dispatch, bounded retries (<=3), logging
├── llm/
│   ├── base.py                     # Abstract LLMClient interface
│   ├── factory.py                  # Provider factory driven by LLM_PROVIDER
│   ├── openai_client.py            # OpenAI-compatible /v1/chat/completions client
│   ├── ollama_client.py            # Local Ollama /api/chat client
│   └── stub_client.py              # Offline rule-driven tool-calling stub LLM
├── tools/
│   ├── geometry.py                 # Exact segment-to-box distance, length, 0.02m distinctness
│   ├── scene_loader.py             # Scene JSON validation & "Case X" resolution
│   ├── route_validator.py          # Segment-level route validation
│   ├── route_generator.py          # Multi-strategy 3D path planner
│   ├── route_ranker.py             # Preference ranking & exact tie-breaking
│   ├── feasibility.py              # Mathematical infeasibility prover
│   └── logger.py                   # JSONL event logger
├── datasets/                       # Public test scenes (case_a.json, case_b.json, case_c.json)
├── schema/result.schema.json       # Output JSON Schema
├── examples/sample_result_case_a.json
├── results/                        # Generated public case outputs
├── sessions/                       # Persistent session files
├── logs/                           # Sample JSONL logs (agent_events.jsonl)
└── tests/                          # Offline pytest suite (5 required scenarios)
```

---

## Setup

1. **Python**: Python 3.10+ is recommended.
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure LLM Provider**:
   Copy `.env.example` to `.env` (or export environment variables). **Never commit real API keys.**

   - **OpenAI-compatible API**:
     ```env
     LLM_PROVIDER=openai
     LLM_BASE_URL=https://api.openai.com/v1
     LLM_MODEL=gpt-4o-mini
     LLM_API_KEY=your-api-key
     ```
   - **Local Ollama**:
     ```env
     LLM_PROVIDER=ollama
     LLM_BASE_URL=http://localhost:11434
     LLM_MODEL=llama3.1
     ```
   - **Offline deterministic stub** (for offline evaluation without external LLM access):
     ```env
     LLM_PROVIDER=stub
     ```

---

## Running the Agent

### Case A (Normal Obstacle Avoidance)
```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json
```

### Case B (Incremental Session + Altitude Limit + Clearance Preference)
```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A_session.json --session sessions/session.json

python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session sessions/session.json

python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session sessions/session.json
```

### Case C (Proven Infeasible)
```bash
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

---

## Running Automated Tests

All tests run completely offline using a stubbed LLM while executing the full deterministic geometry, path-planning, validation, retry, session, and JSON Schema checks:

```bash
python -m pytest -v
```

Covered scenarios:
- `tests/test_success.py`: End-to-end Case A, Case B multi-turn session replanning, custom arbitrary scene, ranking tie-breakers, and provider config switching.
- `tests/test_invalid_route.py`: Segment-level obstacle intersection, `1e-6 m` clearance boundary, altitude/bounds/distance/`>30` waypoints, `0.02 m` sampled distinctness, and agent retry after rejection.
- `tests/test_infeasible.py`: Case C proven infeasibility (`WALL_SEPARATES_START_GOAL`), invalid start/goal, distance limit impossibility, and `not_found` honesty rule.
- `tests/test_malformed_input.py`: Missing file, corrupted JSON, invalid schema fields, empty request, and exit code `0` error JSON emission.
- `tests/test_tool_failure.py`: Recoverable transient tool failure (within 3 retries), persistent tool failure (`TOOL_FAILURE` after 3 retries), and LLM failure bounded retries.

---

## Assumptions & Known Limitations

- **Point-Drone Kinematic Model**: As specified, the drone is treated as a 3D point traveling along straight line segments between up to 30 waypoints (no dynamics, turning radius, or wind).
- **Axis-Aligned Box Obstacles**: Obstacles and scene bounds are axis-aligned rectangular boxes (`min`, `max` corners).
- **Infeasibility Prover Scope**: The rectilinear hyperplane cell-decomposition prover reliably proves topological disconnection (such as separating walls or invalid start/goal/straight-line distance). Complex non-axis-aligned mazes blocked solely by curved clearance/length interactions where a route cannot be found within 12 attempts conservatively report `status: "not_found"` rather than falsely claiming `"infeasible"`.
- **Stub vs. Live LLM Behaviour**: `LLM_PROVIDER=stub` provides deterministic rule-based natural-language parsing for offline verification; live natural-language variations beyond common constraint phrasings benefit from an OpenAI-compatible or Ollama LLM with tool calling enabled.

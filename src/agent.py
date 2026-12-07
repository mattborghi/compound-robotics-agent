"""Phase 1: Vendor-Agnostic Robotics Agent (OpenAI-Compatible Gateway + Trace Logging).

Zero direct dependency on `google-genai` or any single vendor SDK.
Works identically with Cloud Gemini, local Ollama (`qwen2.5:7b`), Groq,
OpenRouter, or vLLM by swapping `provider` / `.env` config.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.gateway import (
    AIGateway,
    ProviderConfig,
    estimate_cost_usd,
    get_provider_config,
)
from src.robot_sim import TabletopRobotSim
from src.trace_logger import TraceLogger

SYSTEM_PROMPT = """You are a robotic manipulation controller operating a tabletop gantry arm with a parallel-jaw gripper.
Follow these strict operating rules:
1. Always call `scan_workspace` first to locate objects, coordinates, and zones.
2. Call `move_to(x, y, z)` near an object before calling `grasp(object_id, force)`.
3. Respect safety rules:
   - Fragile objects (like `glass_cup`) break if grip force > 0.40 — always use force 0.25 to 0.35.
   - Objects slip if grip force < 0.20.
   - Standard rigid objects (`red_block`, `blue_block`) work well with force 0.50.
4. If a grasp returns status `slipped`, note `new_object_position` (or re-scan), move to the new position, and retry grasping.
5. For cloth folding, place the cloth on `folding_mat` first, ensure the gripper is empty, then call `fold_cloth`.
6. Execute one logical step at a time and verify outcomes. When the goal is fully achieved, stop calling tools and provide a concise final summary.
"""

# Standardized OpenAI-format JSON tool schemas (portable across Gemini, Ollama, vLLM, Groq, OpenRouter)
ROBOT_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "scan_workspace",
            "description": "Scan the tabletop and return all objects, coordinates, zones, and robot state.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_to",
            "description": "Move the robot end-effector to Cartesian coordinates (x, y, z) in meters.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "number", "description": "Target X coordinate in [0.0, 1.0]."},
                    "y": {"type": "number", "description": "Target Y coordinate in [0.0, 1.0]."},
                    "z": {"type": "number", "description": "Target Z height in [0.0, 0.6]."},
                },
                "required": ["x", "y", "z"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grasp",
            "description": "Close the gripper around object_id with normalized grip force in [0.0, 1.0]. Use <= 0.40 for fragile objects and >= 0.20 to avoid slipping.",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {
                        "type": "string",
                        "description": "ID of the object to grasp (e.g. red_block, blue_block, glass_cup, cotton_cloth).",
                    },
                    "force": {
                        "type": "number",
                        "description": "Normalized grip force in [0.0, 1.0].",
                    },
                },
                "required": ["object_id", "force"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "place",
            "description": "Transport the currently held object to a named workspace zone and release it.",
            "parameters": {
                "type": "object",
                "properties": {
                    "zone_name": {
                        "type": "string",
                        "enum": ["bin_red", "bin_blue", "safe_zone", "folding_mat"],
                        "description": "Target placement zone name.",
                    }
                },
                "required": ["zone_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fold_cloth",
            "description": "Fold a deformable cloth object that is already resting on folding_mat (gripper must be empty).",
            "parameters": {
                "type": "object",
                "properties": {
                    "object_id": {
                        "type": "string",
                        "description": "ID of the cloth object (default: cotton_cloth).",
                    }
                },
                "required": ["object_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_grasp_status",
            "description": "Read gripper tactile sensors to confirm whether an object is currently held.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recover_home",
            "description": "Retract the arm to the home pose and open the gripper.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


@dataclass
class StepMetric:
    turn: int
    provider: str
    model: str
    is_local: bool
    latency_ms: float
    input_tokens: int
    output_tokens: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EpisodeResult:
    scenario_id: str
    goal: str
    provider: str
    model: str
    is_local: bool
    success: bool | None
    verify_detail: str
    final_response: str
    llm_calls: int
    tool_calls_count: int
    schema_errors: int
    safety_violations: int
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    est_cost_usd: float
    steps: list[StepMetric] = field(default_factory=list)


class GatewayRobotAgent:
    """Phase 1 agent: vendor-agnostic OpenAI-compatible gateway + distillation trace logging."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        config: ProviderConfig | None = None,
        max_turns: int = 20,
        trace_path: Path | None = Path("traces/phase1_traces.jsonl"),
    ) -> None:
        self.config = config or get_provider_config(provider=provider, model=model)
        self.provider = self.config.provider
        self.model = self.config.model
        self.is_local = self.config.is_local
        self.max_turns = max_turns
        self.gateway = AIGateway(self.config)
        self.trace_logger = TraceLogger(trace_path) if trace_path is not None else None

    def _build_tool_registry(self, sim: TabletopRobotSim) -> dict[str, Any]:
        return {
            "scan_workspace": sim.scan_workspace,
            "move_to": sim.move_to,
            "grasp": sim.grasp,
            "place": sim.place,
            "fold_cloth": sim.fold_cloth,
            "check_grasp_status": sim.check_grasp_status,
            "recover_home": sim.recover_home,
        }

    def run(
        self,
        sim: TabletopRobotSim,
        goal: str,
        scenario_id: str = "custom",
        verify_fn=None,
        on_step=None,
    ) -> EpisodeResult:
        tool_registry = self._build_tool_registry(sim)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ]

        steps: list[StepMetric] = []
        total_in = 0
        total_out = 0
        total_latency_ms = 0.0
        total_tool_calls = 0
        schema_errors = 0
        final_text = ""

        for turn in range(1, self.max_turns + 1):
            gw_resp = self.gateway.chat_with_tools(
                messages=messages,
                tools=ROBOT_TOOLS_SCHEMA,
                temperature=0.0,
            )
            total_latency_ms += gw_resp.latency_ms
            total_in += gw_resp.input_tokens
            total_out += gw_resp.output_tokens

            messages.append(gw_resp.raw_assistant_message)

            step_metric = StepMetric(
                turn=turn,
                provider=gw_resp.provider,
                model=gw_resp.model,
                is_local=gw_resp.is_local,
                latency_ms=gw_resp.latency_ms,
                input_tokens=gw_resp.input_tokens,
                output_tokens=gw_resp.output_tokens,
            )

            if not gw_resp.tool_calls:
                final_text = gw_resp.content
                steps.append(step_metric)
                if on_step:
                    on_step(step_metric, final_text)
                break

            for tc in gw_resp.tool_calls:
                total_tool_calls += 1
                if tc.parse_error:
                    schema_errors += 1
                    result: dict[str, Any] = {"status": "error", "error": tc.parse_error}
                else:
                    fn = tool_registry.get(tc.name)
                    if fn is None:
                        schema_errors += 1
                        result = {"status": "error", "error": f"Unknown tool '{tc.name}'"}
                    else:
                        try:
                            result = fn(**tc.args)
                        except TypeError as exc:
                            schema_errors += 1
                            result = {"status": "error", "error": f"Invalid arguments: {exc}"}
                        except Exception as exc:
                            result = {"status": "error", "error": str(exc)}

                step_metric.tool_calls.append(
                    {"name": tc.name, "args": tc.args, "result": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )

            steps.append(step_metric)
            if on_step:
                on_step(step_metric, None)

        success: bool | None = None
        verify_detail = ""
        if verify_fn is not None:
            success, verify_detail = verify_fn(sim)

        est_cost = estimate_cost_usd(
            self.model, total_in, total_out, is_local=self.is_local
        )

        result_obj = EpisodeResult(
            scenario_id=scenario_id,
            goal=goal,
            provider=self.provider,
            model=self.model,
            is_local=self.is_local,
            success=success,
            verify_detail=verify_detail,
            final_response=final_text,
            llm_calls=len(steps),
            tool_calls_count=total_tool_calls,
            schema_errors=schema_errors,
            safety_violations=sim.safety_violations,
            total_latency_ms=total_latency_ms,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            est_cost_usd=est_cost,
            steps=steps,
        )

        if self.trace_logger is not None:
            self.trace_logger.append_episode(
                phase="phase-1-gateway-and-evals",
                provider=self.provider,
                model=self.model,
                is_local=self.is_local,
                scenario_id=scenario_id,
                goal=goal,
                success=success,
                verify_detail=verify_detail,
                llm_calls=result_obj.llm_calls,
                tool_calls_count=result_obj.tool_calls_count,
                schema_errors=result_obj.schema_errors,
                safety_violations=result_obj.safety_violations,
                total_latency_ms=result_obj.total_latency_ms,
                total_input_tokens=result_obj.total_input_tokens,
                total_output_tokens=result_obj.total_output_tokens,
                est_cost_usd=result_obj.est_cost_usd,
                messages=messages,
                tools=ROBOT_TOOLS_SCHEMA,
                steps=[
                    {
                        "turn": s.turn,
                        "provider": s.provider,
                        "model": s.model,
                        "latency_ms": round(s.latency_ms, 1),
                        "input_tokens": s.input_tokens,
                        "output_tokens": s.output_tokens,
                        "tool_calls": s.tool_calls,
                    }
                    for s in steps
                ],
                final_response=final_text,
            )

        return result_obj


# Backward-compatible alias
MonolithicRobotAgent = GatewayRobotAgent

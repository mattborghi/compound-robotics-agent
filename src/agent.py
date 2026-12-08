"""Phase 2: Hybrid Compound Robotics Agent (Router + Guardrails + Local SLM + Cloud Escalation).

Supports three modes behind a single interface:
- `hybrid` (Phase 2 default): Zero-VRAM HybridDecisionRouter keeps routine steps on
  local `ollama/qwen2.5:7b` ($0.00), wrapped in Deterministic Safety & Schema Guardrails,
  escalating to Cloud Gemini only on guardrail blocks, grasp slips, errors, or complex planning.
- `ollama`: 100% local SLM execution.
- `gemini`: 100% cloud frontier execution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.gateway import (
    AIGateway,
    GatewayResponse,
    ParsedToolCall,
    ProviderConfig,
    estimate_cost_usd,
    get_provider_config,
)
from src.guardrails import validate_tool_call
from src.robot_sim import TabletopRobotSim
from src.router import HybridDecisionRouter, RoutingContext
from src.semantic_cache import StateAwareSemanticCache, compute_state_signature
from src.trace_logger import TraceLogger

SYSTEM_PROMPT = """You are a robotic manipulation controller operating a 6-DOF SO-ARM100 articulated tabletop arm with a moving-jaw gripper.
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
    route_reason: str = ""
    escalated: bool = False
    guardrail_blocked: bool = False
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
    local_calls: int
    cloud_calls: int
    guardrail_blocks: int
    escalations: int
    tool_calls_count: int
    schema_errors: int
    safety_violations: int
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    cloud_input_tokens: int
    cloud_output_tokens: int
    est_cost_usd: float
    cache_hit: bool = False
    cache_evicted: bool = False
    steps: list[StepMetric] = field(default_factory=list)


def _compact_history_for_cloud(
    goal: str,
    step_history: list[dict[str, Any]],
    extra_note: str | None = None,
) -> list[dict[str, Any]]:
    """Build a clean, compact prompt for Cloud Gemini when handing off from Local SLM.

    Avoids cross-provider `thought_signature` 400 errors and drastically cuts cloud
    input tokens by summarizing prior local turns into a concise state log.
    """
    lines = [f"Goal: {goal}"]
    if step_history:
        lines.append("\nCompleted steps so far:")
        for item in step_history:
            lines.append(
                f"- Turn {item['turn']} ({item['provider']}): "
                f"{item['name']}({json.dumps(item['args'])}) -> {json.dumps(item['result'])}"
            )
    if extra_note:
        lines.append(f"\nNote: {extra_note}")
    lines.append("\nDecide the next tool call to make progress toward the goal (or respond if done).")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


class GatewayRobotAgent:
    """Single-provider vendor-agnostic agent (supports `gemini`, `ollama`, `custom`)."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        config: ProviderConfig | None = None,
        max_turns: int = 20,
        trace_path: Path | None = Path("traces/phase2_traces.jsonl"),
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
                route_reason=f"fixed_{gw_resp.provider}",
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
        local_calls = len(steps) if self.is_local else 0
        cloud_calls = 0 if self.is_local else len(steps)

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
            local_calls=local_calls,
            cloud_calls=cloud_calls,
            guardrail_blocks=0,
            escalations=0,
            tool_calls_count=total_tool_calls,
            schema_errors=schema_errors,
            safety_violations=sim.safety_violations,
            total_latency_ms=total_latency_ms,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            cloud_input_tokens=0 if self.is_local else total_in,
            cloud_output_tokens=0 if self.is_local else total_out,
            est_cost_usd=est_cost,
            steps=steps,
        )

        if self.trace_logger is not None:
            self.trace_logger.append_episode(
                phase="phase-2-router-and-local-slm",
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
                        "route_reason": s.route_reason,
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


class HybridCompoundAgent:
    """Phase 2 Compound AI Agent: Hybrid Decision Router + Safety Guardrails + Local SLM + Cloud Fallback."""

    def __init__(
        self,
        local_config: ProviderConfig | None = None,
        cloud_config: ProviderConfig | None = None,
        cloud_threshold: float = 0.75,
        use_skill_adapters: bool = False,
        use_cache: bool = True,
        cache_path: Path = Path("traces/semantic_cache.jsonl"),
        max_turns: int = 20,
        trace_path: Path | None = Path("traces/phase5_traces.jsonl"),
    ) -> None:
        self.local_config = local_config or get_provider_config(provider="ollama")
        self.cloud_config = cloud_config or get_provider_config(provider="gemini")
        self.local_gw = AIGateway(self.local_config)
        self.cloud_gw = AIGateway(self.cloud_config)
        self.router = HybridDecisionRouter(cloud_threshold=cloud_threshold)
        self.use_skill_adapters = use_skill_adapters
        self.cache = StateAwareSemanticCache(cache_path=cache_path) if use_cache else None

        self.provider = "multilora" if use_skill_adapters else "hybrid"
        self.model = (
            f"multilora->{self.cloud_config.model}"
            if use_skill_adapters
            else f"router({self.local_config.model}->{self.cloud_config.model})"
        )
        self.is_local = True
        self.max_turns = max_turns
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
        # Local SLM keeps standard OpenAI chat history (strip provider-specific extensions)
        local_messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ]
        # Clean, provider-agnostic execution log used for compact Cloud handoffs
        step_history: list[dict[str, Any]] = []

        steps: list[StepMetric] = []
        local_calls = 0
        cloud_calls = 0
        guardrail_blocks = 0
        escalations = 0
        total_in = 0
        total_out = 0
        cloud_in = 0
        cloud_out = 0
        total_latency_ms = 0.0
        total_tool_calls = 0
        schema_errors = 0
        est_cost_usd = 0.0
        final_text = ""

        consecutive_errors = 0
        last_tool_status = "ok"
        total_slips = 0
        cache_hit = False
        cache_evicted = False
        initial_state_sig = compute_state_signature(sim)
        start_turn = 1

        # ------------------------------------------------------------------
        # Phase 5: State-Aware Semantic Cache Lookup + Safe Guardrailed Replay
        # ------------------------------------------------------------------
        if self.cache is not None:
            hit = self.cache.lookup(goal, sim)
            if hit is not None:
                replay_aborted = False
                for idx, planned in enumerate(hit.entry.plan, start=1):
                    fn_name = planned["name"]
                    fn_args = dict(planned.get("args", {}))
                    tc_obj = ParsedToolCall(
                        id=f"cache_call_{idx}",
                        name=fn_name,
                        args=fn_args,
                        raw_arguments=json.dumps(fn_args),
                    )
                    verdict = validate_tool_call(tc_obj, sim)
                    if not verdict.allowed:
                        self.cache.evict(hit.entry.entry_id)
                        cache_evicted = True
                        replay_aborted = True
                        consecutive_errors = 1
                        break

                    fn = tool_registry.get(fn_name)
                    result = fn(**fn_args) if fn is not None else {"status": "error", "error": f"Unknown tool '{fn_name}'"}
                    total_tool_calls += 1
                    status = result.get("status", "ok")
                    last_tool_status = status

                    step_lat = hit.lookup_ms if idx == 1 else 0.2
                    total_latency_ms += step_lat
                    step_metric = StepMetric(
                        turn=idx,
                        provider="cache",
                        model="semantic-cache",
                        is_local=True,
                        latency_ms=step_lat,
                        input_tokens=0,
                        output_tokens=0,
                        route_reason=f"cache_hit (sim={hit.similarity:.2f}, id={hit.entry.entry_id})",
                        tool_calls=[{"name": fn_name, "args": fn_args, "result": result}],
                    )
                    steps.append(step_metric)
                    step_history.append(
                        {
                            "turn": idx,
                            "provider": "cache",
                            "name": fn_name,
                            "args": fn_args,
                            "result": result,
                        }
                    )
                    local_messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": tc_obj.id,
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": tc_obj.raw_arguments},
                                }
                            ],
                        }
                    )
                    local_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_obj.id,
                            "name": fn_name,
                            "content": json.dumps(result),
                        }
                    )
                    if on_step:
                        on_step(step_metric, None)

                    if status in ("slipped", "error"):
                        if status == "slipped":
                            total_slips += 1
                        else:
                            consecutive_errors += 1
                        # Self-healing eviction: abort replay and hand off live state to Hybrid Router
                        self.cache.evict(hit.entry.entry_id)
                        cache_evicted = True
                        replay_aborted = True
                        start_turn = idx + 1
                        break

                if not replay_aborted:
                    # Verify final physical state before trusting the cache hit
                    ok_verify: bool | None = None
                    detail_verify = ""
                    if verify_fn is not None:
                        ok_verify, detail_verify = verify_fn(sim)
                    if ok_verify is False:
                        self.cache.evict(hit.entry.entry_id)
                        cache_evicted = True
                        start_turn = len(steps) + 1
                        consecutive_errors = 1
                    else:
                        cache_hit = True
                        final_text = hit.entry.final_response or "Completed via verified semantic cache."
                        done_step = StepMetric(
                            turn=len(steps) + 1,
                            provider="cache",
                            model="semantic-cache",
                            is_local=True,
                            latency_ms=0.1,
                            input_tokens=0,
                            output_tokens=0,
                            route_reason=f"cache_hit_verified (sim={hit.similarity:.2f})",
                        )
                        steps.append(done_step)
                        if on_step:
                            on_step(done_step, final_text)
                        return EpisodeResult(
                            scenario_id=scenario_id,
                            goal=goal,
                            provider="cache",
                            model="semantic-cache",
                            is_local=True,
                            success=ok_verify,
                            verify_detail=detail_verify,
                            final_response=final_text,
                            llm_calls=0,
                            local_calls=0,
                            cloud_calls=0,
                            guardrail_blocks=0,
                            escalations=0,
                            tool_calls_count=total_tool_calls,
                            schema_errors=0,
                            safety_violations=sim.safety_violations,
                            total_latency_ms=total_latency_ms,
                            total_input_tokens=0,
                            total_output_tokens=0,
                            cloud_input_tokens=0,
                            cloud_output_tokens=0,
                            est_cost_usd=0.0,
                            cache_hit=True,
                            cache_evicted=False,
                            steps=steps,
                        )

        for turn in range(start_turn, self.max_turns + 1):
            r_ctx = RoutingContext(
                goal=goal,
                turn=turn,
                consecutive_errors=consecutive_errors,
                last_tool_status=last_tool_status,
                total_slips=total_slips,
                total_guardrail_blocks=guardrail_blocks,
            )
            decision = self.router.route_turn(r_ctx)
            skill_adapter = (
                self.router.select_skill_adapter(r_ctx) if self.use_skill_adapters else None
            )

            escalated = False
            guardrail_blocked = False
            route_reason = (
                f"{decision.reason} [adapter={skill_adapter}]"
                if (decision.target == "local" and skill_adapter)
                else decision.reason
            )

            if decision.target == "local":
                blocked_reason: str | None = None
                try:
                    gw_resp = self.local_gw.chat_with_tools(
                        messages=local_messages,
                        tools=ROBOT_TOOLS_SCHEMA,
                        temperature=0.0,
                        model_override=skill_adapter,
                    )
                    local_calls += 1
                    total_latency_ms += gw_resp.latency_ms
                    total_in += gw_resp.input_tokens
                    total_out += gw_resp.output_tokens

                    # Run Deterministic Safety & Schema Guardrails BEFORE executing local SLM tool calls
                    for tc in gw_resp.tool_calls:
                        verdict = validate_tool_call(tc, sim)
                        if not verdict.allowed:
                            blocked_reason = verdict.reason
                            break
                except Exception as exc:
                    blocked_reason = f"local_timeout_or_error: {type(exc).__name__}"

                if blocked_reason is not None:
                    guardrail_blocks += 1
                    escalations += 1
                    guardrail_blocked = True
                    escalated = True
                    route_reason = f"escalated_cloud: guardrail blocked ({blocked_reason})"

                    # Escalate this turn to Cloud Gemini with compact state summary
                    cloud_msgs = _compact_history_for_cloud(
                        goal=goal,
                        step_history=step_history,
                        extra_note=(
                            f"A local model attempted an unsafe/invalid call ({blocked_reason}). "
                            "Choose the safe, valid next tool call."
                        ),
                    )
                    gw_resp = self.cloud_gw.chat_with_tools(
                        messages=cloud_msgs,
                        tools=ROBOT_TOOLS_SCHEMA,
                        temperature=0.0,
                    )
                    cloud_calls += 1
                    total_latency_ms += gw_resp.latency_ms
                    total_in += gw_resp.input_tokens
                    total_out += gw_resp.output_tokens
                    cloud_in += gw_resp.input_tokens
                    cloud_out += gw_resp.output_tokens
                    est_cost_usd += estimate_cost_usd(
                        gw_resp.model, gw_resp.input_tokens, gw_resp.output_tokens, is_local=False
                    )
            else:
                escalations += 1
                escalated = True
                cloud_msgs = _compact_history_for_cloud(goal=goal, step_history=step_history)
                gw_resp = self.cloud_gw.chat_with_tools(
                    messages=cloud_msgs,
                    tools=ROBOT_TOOLS_SCHEMA,
                    temperature=0.0,
                )
                cloud_calls += 1
                total_latency_ms += gw_resp.latency_ms
                total_in += gw_resp.input_tokens
                total_out += gw_resp.output_tokens
                cloud_in += gw_resp.input_tokens
                cloud_out += gw_resp.output_tokens
                est_cost_usd += estimate_cost_usd(
                    gw_resp.model, gw_resp.input_tokens, gw_resp.output_tokens, is_local=False
                )

            # Append clean OpenAI assistant message (without provider-specific extras) to local history
            clean_assistant: dict[str, Any] = {"role": "assistant", "content": gw_resp.content or ""}
            if gw_resp.tool_calls:
                clean_assistant["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments},
                    }
                    for tc in gw_resp.tool_calls
                ]
            local_messages.append(clean_assistant)

            step_metric = StepMetric(
                turn=turn,
                provider=gw_resp.provider,
                model=gw_resp.model,
                is_local=gw_resp.is_local,
                latency_ms=gw_resp.latency_ms,
                input_tokens=gw_resp.input_tokens,
                output_tokens=gw_resp.output_tokens,
                route_reason=route_reason,
                escalated=escalated,
                guardrail_blocked=guardrail_blocked,
            )

            if not gw_resp.tool_calls:
                final_text = gw_resp.content
                steps.append(step_metric)
                if on_step:
                    on_step(step_metric, final_text)
                break

            turn_had_error = False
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

                status = result.get("status", "ok")
                last_tool_status = status
                if status == "slipped":
                    total_slips += 1
                elif status == "error":
                    turn_had_error = True

                step_metric.tool_calls.append(
                    {"name": tc.name, "args": tc.args, "result": result}
                )
                step_history.append(
                    {
                        "turn": turn,
                        "provider": gw_resp.provider,
                        "name": tc.name,
                        "args": tc.args,
                        "result": result,
                    }
                )
                local_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )

            consecutive_errors = consecutive_errors + 1 if turn_had_error else 0

            steps.append(step_metric)
            if on_step:
                on_step(step_metric, None)

        success: bool | None = None
        verify_detail = ""
        if verify_fn is not None:
            success, verify_detail = verify_fn(sim)

        # Outcome-Gated Cache Admission: NEVER cache failed, unsafe, or slip-interrupted plans
        if self.cache is not None and total_slips == 0 and final_text:
            clean_plan = [
                {"name": item["name"], "args": item["args"]}
                for item in step_history
                if item["result"].get("status") == "ok"
            ]
            self.cache.admit(
                goal=goal,
                initial_state_sig=initial_state_sig,
                plan=clean_plan,
                final_response=final_text,
                source_provider=self.provider,
                success=success,
                safety_violations=sim.safety_violations,
                schema_errors=schema_errors,
                had_unrecovered_error=(consecutive_errors > 0),
            )

        result_obj = EpisodeResult(
            scenario_id=scenario_id,
            goal=goal,
            provider=self.provider,
            model=self.model,
            is_local=(cloud_calls == 0),
            success=success,
            verify_detail=verify_detail,
            final_response=final_text,
            llm_calls=len(steps),
            local_calls=local_calls,
            cloud_calls=cloud_calls,
            guardrail_blocks=guardrail_blocks,
            escalations=escalations,
            tool_calls_count=total_tool_calls,
            schema_errors=schema_errors,
            safety_violations=sim.safety_violations,
            total_latency_ms=total_latency_ms,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            cloud_input_tokens=cloud_in,
            cloud_output_tokens=cloud_out,
            est_cost_usd=est_cost_usd,
            cache_hit=cache_hit,
            cache_evicted=cache_evicted,
            steps=steps,
        )

        if self.trace_logger is not None:
            self.trace_logger.append_episode(
                phase="phase-2-router-and-local-slm",
                provider=self.provider,
                model=self.model,
                is_local=(cloud_calls == 0),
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
                messages=local_messages,
                tools=ROBOT_TOOLS_SCHEMA,
                steps=[
                    {
                        "turn": s.turn,
                        "provider": s.provider,
                        "model": s.model,
                        "is_local": s.is_local,
                        "route_reason": s.route_reason,
                        "escalated": s.escalated,
                        "guardrail_blocked": s.guardrail_blocked,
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


def create_agent(
    provider: str | None = None,
    model: str | None = None,
    cloud_threshold: float = 0.75,
    use_cache: bool = True,
    trace_path: Path | None = Path("traces/phase5_traces.jsonl"),
) -> GatewayRobotAgent | HybridCompoundAgent:
    """Factory returning HybridCompoundAgent for `hybrid`/`multilora` or GatewayRobotAgent otherwise."""
    prov = (provider or "hybrid").strip().lower()
    if prov == "multilora":
        return HybridCompoundAgent(
            local_config=get_provider_config(provider="multilora"),
            cloud_threshold=cloud_threshold,
            use_skill_adapters=True,
            use_cache=use_cache,
            trace_path=trace_path,
        )
    if prov == "hybrid":
        return HybridCompoundAgent(
            cloud_threshold=cloud_threshold,
            use_cache=use_cache,
            trace_path=trace_path,
        )
    return GatewayRobotAgent(provider=prov, model=model, trace_path=trace_path)


MonolithicRobotAgent = GatewayRobotAgent

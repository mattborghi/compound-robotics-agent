"""Phase 0: Monolithic Cloud LLM Robotics Agent.

Intentionally coupled directly to a single vendor SDK (`google-genai`) so we can
establish a clean baseline for latency, token multiplication, estimated enterprise
cost, and task success rate before introducing gateways, routing, and local SLMs.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.robot_sim import TabletopRobotSim


# Published list pricing per 1M tokens (USD) for enterprise unit-economics estimation,
# even when executing on Google AI Studio's free tier.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # (input_usd_per_1M, output_usd_per_1M)
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 1.20),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}

SYSTEM_PROMPT = """You are a robotic manipulation controller operating a 6-DOF tabletop arm.
Follow these strict operating rules:
1. Always call `scan_workspace` first to locate objects, coordinates, and zones.
2. Move within 0.08m of an object (`move_to`) before calling `grasp`.
3. Respect safety rules:
   - Fragile objects break if grip force > 0.40 (use 0.25–0.35).
   - Objects slip if grip force < 0.20.
   - Standard rigid objects work well with force ~0.50.
4. If a grasp slips, note the object's new position (or re-scan), move to it, and retry.
5. For cloth folding, place the cloth on `folding_mat` first, ensure the gripper is empty, then call `fold_cloth`.
6. When the goal is fully achieved, stop calling tools and provide a concise final summary.
"""


@dataclass
class StepMetric:
    turn: int
    latency_ms: float
    input_tokens: int
    output_tokens: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class EpisodeResult:
    scenario_id: str
    goal: str
    model: str
    success: bool | None
    verify_detail: str
    final_response: str
    llm_calls: int
    tool_calls_count: int
    safety_violations: int
    total_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    est_cost_usd: float
    steps: list[StepMetric] = field(default_factory=list)

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": "phase-0-monolithic-baseline",
            "scenario_id": self.scenario_id,
            "goal": self.goal,
            "model": self.model,
            "success": self.success,
            "verify_detail": self.verify_detail,
            "llm_calls": self.llm_calls,
            "tool_calls_count": self.tool_calls_count,
            "safety_violations": self.safety_violations,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "est_cost_usd": round(self.est_cost_usd, 6),
            "steps": [
                {
                    "turn": s.turn,
                    "latency_ms": round(s.latency_ms, 1),
                    "input_tokens": s.input_tokens,
                    "output_tokens": s.output_tokens,
                    "tool_calls": s.tool_calls,
                }
                for s in self.steps
            ],
            "final_response": self.final_response,
        }


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.30, 1.20))
    return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price


class MonolithicRobotAgent:
    """Phase 0 baseline: every perception, planning, and motion step hits one cloud LLM."""

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        max_turns: int = 20,
        trace_path: Path | None = Path("traces/phase0_traces.jsonl"),
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is missing. Add your free Google AI Studio key to .env"
            )
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        self.max_turns = max_turns
        self.trace_path = trace_path
        self.client = genai.Client(api_key=self.api_key)

    def _call_with_retry(
        self,
        contents: list[types.Content],
        config: types.GenerateContentConfig,
        max_retries: int = 5,
    ) -> tuple[Any, float]:
        """Call generate_content with automatic 429 rate-limit backoff (measures inference latency only)."""
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
                return response, (time.perf_counter() - t0) * 1000.0
            except genai_errors.APIError as exc:
                if getattr(exc, "code", None) == 429 and attempt < max_retries - 1:
                    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                    wait_s = float(match.group(1)) + 2.0 if match else 30.0
                    print(
                        f"  [rate-limit 429] Waiting {wait_s:.1f}s before retrying "
                        f"(attempt {attempt + 1}/{max_retries})...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                raise
        raise RuntimeError("Exceeded max retries on generate_content")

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
        tool_fns = list(tool_registry.values())

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=tool_fns,
            temperature=0.0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True
            ),
        )

        contents: list[types.Content] = [
            types.Content(role="user", parts=[types.Part.from_text(text=goal)])
        ]

        steps: list[StepMetric] = []
        total_in = 0
        total_out = 0
        total_latency_ms = 0.0
        total_tool_calls = 0
        final_text = ""

        for turn in range(1, self.max_turns + 1):
            response, elapsed_ms = self._call_with_retry(contents=contents, config=config)
            total_latency_ms += elapsed_ms

            usage = response.usage_metadata
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            total_in += in_tok
            total_out += out_tok

            candidate = response.candidates[0]
            model_content = candidate.content
            contents.append(model_content)

            fn_calls = response.function_calls or []
            step_metric = StepMetric(
                turn=turn,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )

            if not fn_calls:
                final_text = response.text or ""
                steps.append(step_metric)
                if on_step:
                    on_step(step_metric, final_text)
                break

            tool_response_parts: list[types.Part] = []
            for fc in fn_calls:
                fn_name = fc.name
                fn_args = dict(fc.args or {})
                fn = tool_registry.get(fn_name)
                if fn is None:
                    result = {"status": "error", "error": f"Unknown tool '{fn_name}'"}
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as exc:
                        result = {"status": "error", "error": str(exc)}

                total_tool_calls += 1
                step_metric.tool_calls.append(
                    {"name": fn_name, "args": fn_args, "result": result}
                )
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": result},
                    )
                )

            contents.append(types.Content(role="user", parts=tool_response_parts))
            steps.append(step_metric)
            if on_step:
                on_step(step_metric, None)
        else:
            final_text = f"Stopped after reaching max_turns={self.max_turns}."

        success = None
        verify_detail = "N/A (custom goal)"
        if verify_fn is not None:
            success, verify_detail = verify_fn(sim)

        est_cost = estimate_cost_usd(self.model, total_in, total_out)

        episode = EpisodeResult(
            scenario_id=scenario_id,
            goal=goal,
            model=self.model,
            success=success,
            verify_detail=verify_detail,
            final_response=final_text,
            llm_calls=len(steps),
            tool_calls_count=total_tool_calls,
            safety_violations=sim.safety_violations,
            total_latency_ms=total_latency_ms,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            est_cost_usd=est_cost,
            steps=steps,
        )

        if self.trace_path is not None:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(episode.to_trace_dict()) + "\n")

        return episode

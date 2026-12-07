"""Phase 1: Distillation-Ready Structured Trace Logger.

Logs every episode (metrics, tool calls, schema validity, and pass/fail outcome)
as well as full OpenAI-format chat trajectories into JSONL so Phase 3 (LoRA
distillation) can directly fine-tune small models on verified passing traces.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class TraceLogger:
    def __init__(self, trace_path: Path = Path("traces/phase1_traces.jsonl")) -> None:
        self.trace_path = trace_path

    def append_episode(
        self,
        *,
        phase: str,
        provider: str,
        model: str,
        is_local: bool,
        scenario_id: str,
        goal: str,
        success: bool | None,
        verify_detail: str,
        llm_calls: int,
        tool_calls_count: int,
        schema_errors: int,
        safety_violations: int,
        total_latency_ms: float,
        total_input_tokens: int,
        total_output_tokens: int,
        est_cost_usd: float,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        steps: list[dict[str, Any]],
        final_response: str,
    ) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "provider": provider,
            "model": model,
            "is_local": is_local,
            "scenario_id": scenario_id,
            "goal": goal,
            "outcome": "pass" if success is True else "fail" if success is False else "unverified",
            "success": success,
            "verify_detail": verify_detail,
            "metrics": {
                "llm_calls": llm_calls,
                "tool_calls_count": tool_calls_count,
                "schema_errors": schema_errors,
                "safety_violations": safety_violations,
                "total_latency_ms": round(total_latency_ms, 1),
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "est_cost_usd": round(est_cost_usd, 6),
            },
            "steps": steps,
            "final_response": final_response,
            # Full OpenAI chat trajectory ready for Phase 3 SFT / LoRA distillation
            "distillation_sample": {
                "messages": messages,
                "tools": tools,
            },
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

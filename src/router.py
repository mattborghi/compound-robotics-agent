"""Phase 2: Hybrid Decision Router (Upfront Complexity Scorer + SLM-First Cascade).

Combines two complementary, zero-VRAM (<1ms) routing mechanisms:
1. Upfront Complexity Scorer (RouteLLM-inspired tunable threshold): scores goal
   multi-object/multi-constraint complexity to decide whether initial planning
   should use the Cloud Frontier model.
2. SLM-First Cascade (FrugalGPT-inspired): routes routine manipulation steps
   (70%-90% of turns) to the fast local SLM (`ollama/qwen2.5:7b`), escalating to
   Cloud Gemini only on guardrail rejections, grasp slips, or stalled loops.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RouteDecision:
    target: str  # "local" | "cloud"
    reason: str
    complexity_score: float


@dataclass
class RoutingContext:
    goal: str
    turn: int
    consecutive_errors: int = 0
    last_tool_status: str = "ok"
    total_slips: int = 0
    total_guardrail_blocks: int = 0


class HybridDecisionRouter:
    """Zero-VRAM (<1ms) hybrid router between Local SLM and Cloud Frontier model."""

    def __init__(self, cloud_threshold: float = 0.75) -> None:
        self.cloud_threshold = cloud_threshold

    def score_goal_complexity(self, goal: str) -> float:
        """Compute a lightweight [0.0, 1.0] complexity score from goal structure."""
        g = goal.lower()
        score = 0.15

        # Count distinct objects/zones mentioned
        object_hits = sum(
            1
            for kw in ("red block", "blue block", "glass", "cup", "cloth", "all objects", "entire table")
            if kw in g
        )
        zone_hits = sum(
            1
            for kw in ("bin_red", "red bin", "bin_blue", "blue bin", "safe_zone", "safe zone", "folding_mat")
            if kw in g
        )

        if object_hits >= 3 or "entire table" in g or "all objects" in g:
            score += 0.50
        elif object_hits == 2:
            score += 0.25

        if zone_hits >= 3:
            score += 0.20
        elif zone_hits == 2:
            score += 0.10

        # Multi-clause / conditional / swap reasoning
        if any(kw in g for kw in ("swap", "without moving", "if ", "otherwise", "recover")):
            score += 0.15
        if len(re.findall(r"\band\b|,", g)) >= 2:
            score += 0.10

        return round(min(1.0, score), 2)

    def select_skill_adapter(self, ctx: RoutingContext) -> str:
        """Select the specialist Multi-LoRA adapter name for the current turn."""
        g = ctx.goal.lower()
        if ctx.last_tool_status == "slipped" or ctx.total_slips > 0 or "slip" in g or "recover" in g:
            return "skill_fault_recovery"
        if "cloth" in g or "fold" in g:
            return "skill_cloth_fold"
        if "glass" in g or "cup" in g or "fragile" in g or "safe_zone" in g:
            return "skill_fragile_safety"
        return "skill_pick_place"

    def route_turn(self, ctx: RoutingContext) -> RouteDecision:
        """Decide whether this turn should run on the Local SLM or Cloud model."""
        complexity = self.score_goal_complexity(ctx.goal)

        # Turn 1 is almost always `scan_workspace` — trivial for Local SLM!
        if ctx.turn == 1:
            return RouteDecision(
                target="local",
                reason=f"local_slm: initial workspace scan (complexity={complexity:.2f})",
                complexity_score=complexity,
            )

        # Escalate if the previous step slipped and needs System-2 recovery planning
        if ctx.last_tool_status == "slipped":
            return RouteDecision(
                target="cloud",
                reason="escalated_cloud: grasp slip recovery",
                complexity_score=complexity,
            )

        # Escalate on consecutive tool errors
        if ctx.consecutive_errors >= 1:
            return RouteDecision(
                target="cloud",
                reason=f"escalated_cloud: tool error recovery (streak={ctx.consecutive_errors})",
                complexity_score=complexity,
            )

        # Escalate Turn 2 (post-scan planning) for high-complexity multi-object goals
        if ctx.turn == 2 and complexity >= self.cloud_threshold:
            return RouteDecision(
                target="cloud",
                reason=f"cloud_planner: high-complexity goal (score={complexity:.2f} >= {self.cloud_threshold:.2f})",
                complexity_score=complexity,
            )

        # Escalate if the local loop is taking too many turns (anti-stall guard)
        if ctx.turn >= 12 and ctx.turn % 3 == 0:
            return RouteDecision(
                target="cloud",
                reason=f"escalated_cloud: long-horizon assist (turn {ctx.turn})",
                complexity_score=complexity,
            )

        # Default: fast, $0 local SLM execution
        return RouteDecision(
            target="local",
            reason=f"local_slm: routine step (complexity={complexity:.2f})",
            complexity_score=complexity,
        )

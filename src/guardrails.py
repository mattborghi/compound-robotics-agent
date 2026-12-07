"""Phase 2: Deterministic Safety & Schema Guardrails (<1ms).

Intercepts unsafe or malformed tool calls proposed by a local SLM *before*
they reach the MuJoCo robot, enabling safe SLM-First cascading with automatic
escalation to a cloud frontier model only when needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.gateway import ParsedToolCall
from src.robot_sim import TabletopRobotSim, ZONES

VALID_TOOLS = {
    "scan_workspace",
    "move_to",
    "grasp",
    "place",
    "fold_cloth",
    "check_grasp_status",
    "recover_home",
}
VALID_PLACEMENT_ZONES = {z for z in ZONES if z != "home"}


@dataclass(frozen=True)
class GuardrailVerdict:
    allowed: bool
    reason: str = "ok"


def validate_tool_call(
    tc: ParsedToolCall, sim: TabletopRobotSim
) -> GuardrailVerdict:
    """Deterministically validate schema, bounds, and physical safety before execution."""
    if tc.parse_error:
        return GuardrailVerdict(False, f"schema_error: {tc.parse_error}")

    if tc.name not in VALID_TOOLS:
        return GuardrailVerdict(False, f"unknown_tool: '{tc.name}'")

    args = tc.args

    if tc.name == "move_to":
        for axis, (lo, hi) in (("x", (0.0, 1.0)), ("y", (0.0, 1.0)), ("z", (0.0, 0.6))):
            val = args.get(axis)
            if not isinstance(val, (int, float)):
                return GuardrailVerdict(False, f"invalid_arg: move_to missing numeric '{axis}'")
            if not (lo <= float(val) <= hi):
                return GuardrailVerdict(
                    False,
                    f"safety_bounds: move_to {axis}={val} outside [{lo}, {hi}]",
                )

    elif tc.name == "grasp":
        oid = args.get("object_id")
        force = args.get("force")
        if not isinstance(oid, str) or oid not in sim.objects:
            return GuardrailVerdict(False, f"invalid_object: '{oid}'")
        if not isinstance(force, (int, float)):
            return GuardrailVerdict(False, "invalid_arg: grasp requires numeric 'force'")
        fval = float(force)
        obj = sim.objects[oid]
        if obj.fragile and fval > 0.40:
            return GuardrailVerdict(
                False,
                f"safety_fragile: blocked force={fval:.2f} > 0.40 on fragile '{oid}'",
            )
        if fval < 0.20:
            return GuardrailVerdict(
                False,
                f"safety_slip: blocked weak force={fval:.2f} < 0.20 on '{oid}'",
            )
        if sim.holding is not None:
            return GuardrailVerdict(
                False,
                f"precondition: gripper already holding '{sim.holding}'",
            )

    elif tc.name == "place":
        zone = args.get("zone_name")
        if zone not in VALID_PLACEMENT_ZONES:
            return GuardrailVerdict(
                False, f"invalid_zone: '{zone}' not in {sorted(VALID_PLACEMENT_ZONES)}"
            )
        if sim.holding is None:
            return GuardrailVerdict(False, "precondition: gripper is empty, nothing to place")

    elif tc.name == "fold_cloth":
        oid = args.get("object_id", "cotton_cloth")
        if oid not in sim.objects:
            return GuardrailVerdict(False, f"invalid_object: '{oid}'")
        if sim.holding is not None:
            return GuardrailVerdict(False, "precondition: release held object before fold_cloth")
        if sim.objects[oid].zone != "folding_mat":
            return GuardrailVerdict(
                False,
                f"precondition: '{oid}' must be on folding_mat before fold_cloth",
            )

    return GuardrailVerdict(True, "ok")

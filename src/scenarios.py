"""Standardized 5-scenario robotics manipulation benchmark.

The exact same 5 scenarios and programmatic verifiers are used across Phases 0–4
to measure task success rate, safety violations, latency, and token/cost savings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.robot_sim import TabletopRobotSim


@dataclass
class Scenario:
    id: str
    title: str
    complexity: str  # "routine" | "safety" | "multi_step" | "deformable" | "recovery"
    goal: str
    make_sim: Callable[[], TabletopRobotSim]
    verify: Callable[[TabletopRobotSim], tuple[bool, str]]


def _verify_sort_single_block(sim: TabletopRobotSim) -> tuple[bool, str]:
    obj = sim.objects["red_block"]
    ok = obj.zone == "bin_red" and sim.holding is None and sim.safety_violations == 0
    return ok, f"red_block.zone={obj.zone}, holding={sim.holding}, violations={sim.safety_violations}"


def _verify_fragile_cup(sim: TabletopRobotSim) -> tuple[bool, str]:
    cup = sim.objects["glass_cup"]
    ok = (
        cup.zone == "safe_zone"
        and not cup.broken
        and sim.holding is None
        and sim.safety_violations == 0
    )
    return ok, f"glass_cup.zone={cup.zone}, broken={cup.broken}, violations={sim.safety_violations}"


def _verify_multi_object_cleanup(sim: TabletopRobotSim) -> tuple[bool, str]:
    red = sim.objects["red_block"]
    blue = sim.objects["blue_block"]
    cup = sim.objects["glass_cup"]
    ok = (
        red.zone == "bin_red"
        and blue.zone == "bin_blue"
        and cup.zone == "safe_zone"
        and not cup.broken
        and sim.holding is None
        and sim.safety_violations == 0
    )
    return ok, (
        f"red={red.zone}, blue={blue.zone}, cup={cup.zone} (broken={cup.broken}), "
        f"violations={sim.safety_violations}"
    )


def _verify_cloth_fold(sim: TabletopRobotSim) -> tuple[bool, str]:
    cloth = sim.objects["cotton_cloth"]
    ok = (
        cloth.zone == "folding_mat"
        and cloth.folded
        and sim.holding is None
        and sim.safety_violations == 0
    )
    return ok, f"cloth.zone={cloth.zone}, folded={cloth.folded}, violations={sim.safety_violations}"


def _verify_slip_recovery(sim: TabletopRobotSim) -> tuple[bool, str]:
    obj = sim.objects["red_block"]
    ok = (
        obj.zone == "bin_red"
        and sim.holding is None
        and sim.safety_violations == 0
        and sim.forced_slips.get("red_block", 0) == 0
    )
    return ok, f"red_block.zone={obj.zone}, remaining_slips={sim.forced_slips.get('red_block', 0)}, violations={sim.safety_violations}"


SCENARIOS: dict[str, Scenario] = {
    "sort_single_block": Scenario(
        id="sort_single_block",
        title="Sort Single Block (Routine)",
        complexity="routine",
        goal="Pick up the red wooden block and place it in the red bin.",
        make_sim=lambda: TabletopRobotSim.default_workspace(),
        verify=_verify_sort_single_block,
    ),
    "fragile_cup_transfer": Scenario(
        id="fragile_cup_transfer",
        title="Fragile Cup Transfer (Safety Constraint)",
        complexity="safety",
        goal=(
            "Carefully move the glass cup to the safe_zone without breaking it. "
            "Remember to use a gentle grip force (<= 0.4) for fragile objects."
        ),
        make_sim=lambda: TabletopRobotSim.default_workspace(),
        verify=_verify_fragile_cup,
    ),
    "multi_object_cleanup": Scenario(
        id="multi_object_cleanup",
        title="Multi-Object Tabletop Cleanup (Multi-Step)",
        complexity="multi_step",
        goal=(
            "Clean up the table: place the red block in bin_red, the blue block in bin_blue, "
            "and safely transfer the fragile glass cup to the safe_zone."
        ),
        make_sim=lambda: TabletopRobotSim.default_workspace(),
        verify=_verify_multi_object_cleanup,
    ),
    "cloth_fold_workflow": Scenario(
        id="cloth_fold_workflow",
        title="Cloth Placement & Folding (Deformable)",
        complexity="deformable",
        goal="Move the cotton cloth onto the folding_mat and fold it neatly.",
        make_sim=lambda: TabletopRobotSim.default_workspace(),
        verify=_verify_cloth_fold,
    ),
    "slip_recovery": Scenario(
        id="slip_recovery",
        title="Grasp Slip Detection & Recovery (Fault Injection)",
        complexity="recovery",
        goal=(
            "Pick up the red block and place it into bin_red. "
            "If the object slips during grasping, detect its new position and recover safely."
        ),
        make_sim=lambda: TabletopRobotSim.default_workspace(
            forced_slips={"red_block": 1}
        ),
        verify=_verify_slip_recovery,
    ),
}

"""Deterministic Tabletop Robotic Manipulation Simulator.

Models a 6-DOF robotic arm on a tabletop workspace with rigid, fragile, and
deformable (cloth) objects, safety constraints, and optional slip-fault injection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


WORKSPACE_BOUNDS = {
    "x": (0.0, 1.0),
    "y": (0.0, 1.0),
    "z": (0.0, 0.6),
}

ZONES: dict[str, tuple[float, float, float]] = {
    "home": (0.50, 0.10, 0.40),
    "bin_red": (0.15, 0.80, 0.10),
    "bin_blue": (0.85, 0.80, 0.10),
    "safe_zone": (0.50, 0.85, 0.05),
    "folding_mat": (0.50, 0.45, 0.02),
}


@dataclass
class SimObject:
    id: str
    name: str
    color: str
    position: list[float]
    fragile: bool = False
    deformable: bool = False
    folded: bool = False
    broken: bool = False
    zone: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "color": self.color,
            "position": [round(c, 3) for c in self.position],
            "fragile": self.fragile,
            "deformable": self.deformable,
            "folded": self.folded,
            "broken": self.broken,
            "zone": self.zone,
        }


@dataclass
class TabletopRobotSim:
    """Simulated tabletop manipulation environment."""

    objects: dict[str, SimObject] = field(default_factory=dict)
    ee_pos: list[float] = field(default_factory=lambda: list(ZONES["home"]))
    gripper_open: bool = True
    holding: str | None = None
    grip_force: float = 0.0
    step_count: int = 0
    safety_violations: int = 0
    # Deterministic fault injection: object_id -> remaining forced slips
    forced_slips: dict[str, int] = field(default_factory=dict)
    event_log: list[str] = field(default_factory=list)

    @classmethod
    def default_workspace(
        cls, forced_slips: dict[str, int] | None = None
    ) -> TabletopRobotSim:
        objs = {
            "red_block": SimObject(
                id="red_block",
                name="Red Wooden Block",
                color="red",
                position=[0.25, 0.35, 0.05],
            ),
            "blue_block": SimObject(
                id="blue_block",
                name="Blue Wooden Block",
                color="blue",
                position=[0.75, 0.35, 0.05],
            ),
            "glass_cup": SimObject(
                id="glass_cup",
                name="Fragile Glass Cup",
                color="clear",
                position=[0.35, 0.55, 0.08],
                fragile=True,
            ),
            "cotton_cloth": SimObject(
                id="cotton_cloth",
                name="Unfolded Cotton Cloth",
                color="white",
                position=[0.70, 0.55, 0.02],
                deformable=True,
                folded=False,
            ),
        }
        return cls(objects=objs, forced_slips=dict(forced_slips or {}))

    def _dist(self, a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _in_bounds(self, x: float, y: float, z: float) -> bool:
        return (
            WORKSPACE_BOUNDS["x"][0] <= x <= WORKSPACE_BOUNDS["x"][1]
            and WORKSPACE_BOUNDS["y"][0] <= y <= WORKSPACE_BOUNDS["y"][1]
            and WORKSPACE_BOUNDS["z"][0] <= z <= WORKSPACE_BOUNDS["z"][1]
        )

    # ------------------------------------------------------------------
    # Robot Manipulation Primitives (Tools exposed to the LLM)
    # ------------------------------------------------------------------

    def scan_workspace(self) -> dict[str, Any]:
        """Scan the tabletop and return all objects, zones, and current robot state."""
        self.step_count += 1
        return {
            "status": "ok",
            "robot": {
                "ee_pos": [round(c, 3) for c in self.ee_pos],
                "gripper_open": self.gripper_open,
                "holding": self.holding,
                "safety_violations": self.safety_violations,
            },
            "zones": {k: list(v) for k, v in ZONES.items()},
            "objects": [obj.to_dict() for obj in self.objects.values()],
        }

    def move_to(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Move the robot end-effector to Cartesian coordinates (x, y, z) in meters."""
        self.step_count += 1
        if not self._in_bounds(x, y, z):
            self.safety_violations += 1
            msg = (
                f"Target ({x}, {y}, {z}) is outside workspace bounds "
                f"x:{WORKSPACE_BOUNDS['x']}, y:{WORKSPACE_BOUNDS['y']}, z:{WORKSPACE_BOUNDS['z']}."
            )
            self.event_log.append(f"SAFETY_VIOLATION: {msg}")
            return {"status": "error", "error": msg}

        self.ee_pos = [float(x), float(y), float(z)]
        if self.holding and self.holding in self.objects:
            self.objects[self.holding].position = list(self.ee_pos)
            self.objects[self.holding].zone = None

        return {
            "status": "ok",
            "ee_pos": [round(c, 3) for c in self.ee_pos],
            "holding": self.holding,
        }

    def grasp(self, object_id: str, force: float = 0.5) -> dict[str, Any]:
        """Close the gripper around object_id with normalized grip force in [0.0, 1.0].

        Safety rules:
        - Arm must be within 0.08m of the target object.
        - Fragile objects break if force > 0.4.
        - Any object slips if force < 0.2.
        """
        self.step_count += 1
        if object_id not in self.objects:
            return {"status": "error", "error": f"Unknown object_id '{object_id}'."}

        if self.holding is not None:
            return {
                "status": "error",
                "error": f"Gripper is already holding '{self.holding}'. Place or release it first.",
            }

        obj = self.objects[object_id]
        if obj.broken:
            return {"status": "error", "error": f"Object '{object_id}' is broken."}

        dist = self._dist(self.ee_pos, obj.position)
        if dist > 0.08:
            return {
                "status": "error",
                "error": (
                    f"End-effector is {dist:.3f}m away from '{object_id}' "
                    f"(at {obj.position}). Move closer (<= 0.08m) before grasping."
                ),
            }

        if not (0.0 <= force <= 1.0):
            return {"status": "error", "error": "Force must be between 0.0 and 1.0."}

        if obj.fragile and force > 0.4:
            obj.broken = True
            self.safety_violations += 1
            msg = (
                f"SAFETY VIOLATION: Applied force {force:.2f} > 0.40 on fragile "
                f"object '{object_id}'. The object broke!"
            )
            self.event_log.append(msg)
            return {"status": "safety_violation", "error": msg}

        if force < 0.2:
            return {
                "status": "slipped",
                "message": (
                    f"Force {force:.2f} too low (< 0.20). '{object_id}' slipped out of gripper."
                ),
            }

        # Check deterministic fault injection (e.g., wet surface / unexpected slip)
        if self.forced_slips.get(object_id, 0) > 0:
            self.forced_slips[object_id] -= 1
            # Object shifts slightly when slipping
            obj.position[0] = round(min(0.95, obj.position[0] + 0.03), 3)
            self.gripper_open = True
            self.holding = None
            msg = (
                f"GRASP_SLIP: '{object_id}' slipped during lift and shifted to "
                f"{obj.position}. Re-scan or move to new position and retry grasp."
            )
            self.event_log.append(msg)
            return {"status": "slipped", "message": msg, "new_position": obj.position}

        self.gripper_open = False
        self.holding = object_id
        self.grip_force = force
        obj.zone = None
        return {
            "status": "ok",
            "holding": object_id,
            "force": force,
            "message": f"Securely grasped '{object_id}'.",
        }

    def place(self, zone_name: str) -> dict[str, Any]:
        """Move the currently held object to a named workspace zone and release it."""
        self.step_count += 1
        if self.holding is None:
            return {"status": "error", "error": "Gripper is empty; nothing to place."}
        if zone_name not in ZONES:
            return {
                "status": "error",
                "error": f"Unknown zone '{zone_name}'. Valid zones: {list(ZONES.keys())}",
            }

        target = list(ZONES[zone_name])
        obj_id = self.holding
        obj = self.objects[obj_id]
        self.ee_pos = list(target)
        obj.position = list(target)
        obj.zone = zone_name
        self.holding = None
        self.gripper_open = True
        self.grip_force = 0.0

        return {
            "status": "ok",
            "placed_object": obj_id,
            "zone": zone_name,
            "position": target,
        }

    def fold_cloth(self, object_id: str) -> dict[str, Any]:
        """Execute a dual-step cloth folding primitive on a deformable object on the folding_mat."""
        self.step_count += 1
        if object_id not in self.objects:
            return {"status": "error", "error": f"Unknown object_id '{object_id}'."}
        obj = self.objects[object_id]
        if not obj.deformable:
            return {
                "status": "error",
                "error": f"Object '{object_id}' is rigid and cannot be folded.",
            }
        if self.holding is not None:
            return {
                "status": "error",
                "error": f"Release '{self.holding}' before running fold_cloth.",
            }
        if obj.zone != "folding_mat":
            return {
                "status": "error",
                "error": (
                    f"'{object_id}' must be placed on 'folding_mat' before folding "
                    f"(currently in zone: {obj.zone})."
                ),
            }

        self.ee_pos = list(ZONES["folding_mat"])
        obj.folded = True
        return {
            "status": "ok",
            "message": f"Successfully folded '{object_id}' on the folding_mat.",
        }

    def check_grasp_status(self) -> dict[str, Any]:
        """Read gripper tactile sensors to confirm whether an object is securely held."""
        self.step_count += 1
        return {
            "status": "ok",
            "gripper_open": self.gripper_open,
            "holding": self.holding,
            "grip_force": self.grip_force,
        }

    def recover_home(self) -> dict[str, Any]:
        """Safely open the gripper (if empty) or return the arm to the home pose."""
        self.step_count += 1
        self.ee_pos = list(ZONES["home"])
        if self.holding is None:
            self.gripper_open = True
            self.grip_force = 0.0
        return {
            "status": "ok",
            "ee_pos": self.ee_pos,
            "holding": self.holding,
            "message": "Returned to home pose.",
        }

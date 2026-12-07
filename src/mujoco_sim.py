"""Real MuJoCo Physics 6-DOF SO-ARM100 Tabletop Robotic Manipulation Simulator.

Uses the official MuJoCo Menagerie `trs_so_arm100` (Apache-2.0) 6-DOF articulated
arm (`Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw`) with
Damped Least-Squares Jacobian Inverse Kinematics (`mj_jacSite`), gravity,
`<freejoint/>` dynamic rigid bodies, elliptic friction cones, and contact checks.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Must be set before importing mujoco for headless GPU rendering on Linux
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

SCENE_XML_PATH = (
    Path(__file__).resolve().parent.parent / "assets" / "trs_so_arm100" / "tabletop_scene.xml"
)

WORKSPACE_BOUNDS = {
    "x": (0.14, 0.86),
    "y": (0.16, 0.64),
    "z": (0.01, 0.38),
}

ROBOT_BASE_XY = (0.50, 0.20)
HOME_QPOS = np.array([0.0, -1.85, 1.65, 1.40, -1.57, 0.95], dtype=float)
JAW_OPEN = 0.95
JAW_CLOSED = -0.12

ZONES: dict[str, tuple[float, float, float]] = {
    "home": (0.50, 0.39, 0.16),
    "bin_red": (0.27, 0.44, 0.04),
    "bin_blue": (0.73, 0.44, 0.04),
    "safe_zone": (0.50, 0.50, 0.03),
    "folding_mat": (0.50, 0.37, 0.02),
}

ZONE_RADII: dict[str, float] = {
    "bin_red": 0.062,
    "bin_blue": 0.062,
    "safe_zone": 0.068,
    "folding_mat": 0.082,
}

CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "isometric": {
        "azimuth": 132.0,
        "elevation": -28.0,
        "distance": 0.86,
        "lookat": [0.50, 0.38, 0.09],
    },
    "overhead": {
        "azimuth": 90.0,
        "elevation": -86.0,
        "distance": 0.88,
        "lookat": [0.50, 0.39, 0.03],
    },
    "side": {
        "azimuth": 180.0,
        "elevation": -18.0,
        "distance": 0.82,
        "lookat": [0.50, 0.38, 0.12],
    },
    "closeup": {
        "azimuth": 122.0,
        "elevation": -22.0,
        "distance": 0.56,
        "lookat": [0.49, 0.40, 0.08],
    },
}


@dataclass
class SimObjectMeta:
    id: str
    name: str
    color: str
    fragile: bool = False
    deformable: bool = False
    folded: bool = False
    broken: bool = False
    grasp_z_offset: float = 0.016


class MuJoCoTabletopSim:
    """Real MuJoCo physics 6-DOF SO-ARM100 manipulation simulator with Jacobian IK."""

    def __init__(
        self,
        forced_slips: dict[str, int] | None = None,
        render_width: int = 860,
        render_height: int = 540,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML_PATH))
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)

        self.render_width = render_width
        self.render_height = render_height
        self._renderer: mujoco.Renderer | None = None
        self.camera = mujoco.MjvCamera()
        self.set_camera_preset("isometric")

        self.forced_slips: dict[str, int] = dict(forced_slips or {})
        self.step_count: int = 0
        self.safety_violations: int = 0
        self.holding: str | None = None
        self.gripper_open: bool = True
        self.grip_force: float = 0.0
        self.event_log: list[str] = []

        # Optional tick callback invoked every `_steps_per_frame` physics steps (used by Web UI)
        self.on_physics_tick: Callable[[], None] | None = None
        self._steps_per_frame: int = 16  # 16 * 2ms = 32ms (~31 FPS)

        self._meta: dict[str, SimObjectMeta] = {
            "red_block": SimObjectMeta(
                id="red_block",
                name="Red Wooden Block",
                color="red",
                grasp_z_offset=0.016,
            ),
            "blue_block": SimObjectMeta(
                id="blue_block",
                name="Blue Wooden Block",
                color="blue",
                grasp_z_offset=0.016,
            ),
            "glass_cup": SimObjectMeta(
                id="glass_cup",
                name="Fragile Glass Cup",
                color="clear",
                fragile=True,
                grasp_z_offset=0.025,
            ),
            "cotton_cloth": SimObjectMeta(
                id="cotton_cloth",
                name="Unfolded Cotton Cloth",
                color="white",
                deformable=True,
                grasp_z_offset=0.010,
            ),
        }

        # Cache MuJoCo IDs
        self._arm_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
        ]
        self._q_lo = np.array([self.model.jnt_range[j, 0] for j in self._arm_jids], dtype=float)
        self._q_hi = np.array([self.model.jnt_range[j, 1] for j in self._arm_jids], dtype=float)
        self._act_jaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "Jaw")

        self._body_ids = {
            oid: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, oid)
            for oid in self._meta
        }
        self._geom_ids = {
            oid: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{oid}_geom")
            for oid in self._meta
        }
        self._ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_center"
        )
        self._fixed_pads = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"fixed_jaw_pad_{k}")
            for k in (1, 2, 3)
        }
        self._moving_pads = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"moving_jaw_pad_{k}")
            for k in (1, 2, 3)
        }
        self._glass_mat_ok = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "glass_mat"
        )
        self._glass_mat_broken = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "glass_broken_mat"
        )
        self._cloth_wing_l = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cloth_wing_l"
        )
        self._cloth_wing_r = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cloth_wing_r"
        )

        # Initialize SO-ARM100 at home pose and settle objects under gravity
        self.data.qpos[:6] = HOME_QPOS
        self.data.ctrl[:6] = HOME_QPOS
        mujoco.mj_forward(self.model, self.data)
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)

    @classmethod
    def default_workspace(
        cls, forced_slips: dict[str, int] | None = None
    ) -> MuJoCoTabletopSim:
        return cls(forced_slips=forced_slips)

    # ------------------------------------------------------------------
    # Rendering & Camera Helpers
    # ------------------------------------------------------------------

    def ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(
                self.model, height=self.render_height, width=self.render_width
            )
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def set_camera_preset(self, preset: str) -> dict[str, Any]:
        cfg = CAMERA_PRESETS.get(preset, CAMERA_PRESETS["isometric"])
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.azimuth = float(cfg["azimuth"])
        self.camera.elevation = float(cfg["elevation"])
        self.camera.distance = float(cfg["distance"])
        self.camera.lookat[:] = cfg["lookat"]
        return self.get_camera_state()

    def update_camera(
        self,
        d_azimuth: float = 0.0,
        d_elevation: float = 0.0,
        d_distance: float = 0.0,
        pan_x: float = 0.0,
        pan_y: float = 0.0,
    ) -> dict[str, Any]:
        self.camera.azimuth = (self.camera.azimuth + d_azimuth) % 360.0
        self.camera.elevation = max(-89.0, min(-5.0, self.camera.elevation + d_elevation))
        self.camera.distance = max(0.32, min(1.80, self.camera.distance + d_distance))
        if pan_x != 0.0 or pan_y != 0.0:
            az = math.radians(self.camera.azimuth)
            right = np.array([-math.sin(az), math.cos(az), 0.0])
            fwd = np.array([math.cos(az), math.sin(az), 0.0])
            delta = right * pan_x + fwd * pan_y
            self.camera.lookat[0] = float(np.clip(self.camera.lookat[0] + delta[0], 0.1, 0.9))
            self.camera.lookat[1] = float(np.clip(self.camera.lookat[1] + delta[1], 0.1, 0.8))
        return self.get_camera_state()

    def get_camera_state(self) -> dict[str, Any]:
        return {
            "azimuth": round(float(self.camera.azimuth), 1),
            "elevation": round(float(self.camera.elevation), 1),
            "distance": round(float(self.camera.distance), 2),
            "lookat": [round(float(x), 3) for x in self.camera.lookat],
        }

    def render_jpeg(self, quality: int = 80) -> bytes:
        renderer = self.ensure_renderer()
        renderer.update_scene(self.data, camera=self.camera)
        rgb = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # 6-DOF Jacobian Inverse Kinematics & Smooth Joint Control
    # ------------------------------------------------------------------

    def _solve_ik(self, target_pos: tuple[float, float, float]) -> np.ndarray:
        """Damped Least-Squares Jacobian IK keeping the SO-100 jaw pointing downward."""
        tgt = np.array(
            [
                float(np.clip(target_pos[0], WORKSPACE_BOUNDS["x"][0], WORKSPACE_BOUNDS["x"][1])),
                float(np.clip(target_pos[1], WORKSPACE_BOUNDS["y"][0], WORKSPACE_BOUNDS["y"][1])),
                float(np.clip(target_pos[2], WORKSPACE_BOUNDS["z"][0], WORKSPACE_BOUNDS["z"][1])),
            ],
            dtype=float,
        )
        dk = self._ik_data
        dk.qpos[:] = self.data.qpos[:]
        # Seed shoulder pan toward target and keep Wrist_Roll near -pi/2 for consistent jaw alignment
        dx = tgt[0] - ROBOT_BASE_XY[0]
        dy = tgt[1] - ROBOT_BASE_XY[1]
        dk.qpos[0] = float(np.clip(-math.atan2(dx, dy), self._q_lo[0], self._q_hi[0]))
        dk.qpos[4] = -1.5708

        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        desired_dir = np.array([0.0, 0.0, -1.0])

        for _ in range(120):
            mujoco.mj_forward(self.model, dk)
            err_p = tgt - dk.site_xpos[self._ee_site_id]
            jaw_dir = -dk.site_xmat[self._ee_site_id].reshape(3, 3)[:, 1]
            err_r = np.cross(jaw_dir, desired_dir) * 0.12
            if float(np.linalg.norm(err_p)) < 0.0018 and float(np.linalg.norm(err_r)) < 0.02:
                break
            mujoco.mj_jacSite(self.model, dk, jacp, jacr, self._ee_site_id)
            J = np.vstack([jacp[:, :5], jacr[:, :5] * 0.25])
            err = np.concatenate([err_p, err_r])
            lam = 0.025
            dq = J.T @ np.linalg.solve(J @ J.T + (lam * lam) * np.eye(6), err)
            dk.qpos[:5] = np.clip(dk.qpos[:5] + 0.6 * dq, self._q_lo, self._q_hi)

        return dk.qpos[:5].copy()

    def _step_physics(self, n_steps: int, emit_frames: bool = True) -> None:
        for i in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            if emit_frames and self.on_physics_tick is not None and (i + 1) % self._steps_per_frame == 0:
                self.on_physics_tick()
        if emit_frames and self.on_physics_tick is not None:
            self.on_physics_tick()

    def _move_joints_smooth(self, target_q5: np.ndarray, duration: float = 0.45) -> None:
        start_q5 = self.data.ctrl[:5].copy()
        max_delta = float(np.max(np.abs(target_q5 - start_q5)))
        dur = max(0.18, min(1.0, max(duration, max_delta / 2.2)))
        n_steps = max(45, int(dur / self.model.opt.timestep))

        for i in range(1, n_steps + 1):
            u = i / n_steps
            t = 3.0 * u * u - 2.0 * u * u * u
            self.data.ctrl[:5] = start_q5 + (target_q5 - start_q5) * t
            mujoco.mj_step(self.model, self.data)
            if self.on_physics_tick is not None and i % self._steps_per_frame == 0:
                self.on_physics_tick()

        self._step_physics(25)

    def _move_ee_ik(self, target_pos: tuple[float, float, float], duration: float = 0.42) -> None:
        q5 = self._solve_ik(target_pos)
        self._move_joints_smooth(q5, duration=duration)

    def _set_jaw(self, angle: float, max_force: float = 10.0, steps: int = 70) -> None:
        self.model.actuator_forcerange[self._act_jaw] = [-max_force, max_force]
        start_j = float(self.data.ctrl[self._act_jaw])
        target_j = float(np.clip(angle, -0.174, 1.75))
        for i in range(1, steps + 1):
            u = i / steps
            self.data.ctrl[self._act_jaw] = start_j + (target_j - start_j) * u
            mujoco.mj_step(self.model, self.data)
            if self.on_physics_tick is not None and i % self._steps_per_frame == 0:
                self.on_physics_tick()
        self._step_physics(20)

    # ------------------------------------------------------------------
    # State Inspection Helpers
    # ------------------------------------------------------------------

    @property
    def ee_pos(self) -> list[float]:
        p = self.data.site_xpos[self._ee_site_id]
        return [float(p[0]), float(p[1]), float(p[2])]

    def _obj_pos(self, oid: str) -> list[float]:
        p = self.data.xpos[self._body_ids[oid]]
        return [float(p[0]), float(p[1]), float(p[2])]

    def _obj_zone(self, oid: str) -> str | None:
        if self.holding == oid:
            return None
        pos = self._obj_pos(oid)
        if pos[2] > 0.09:
            return None
        for zname, radius in ZONE_RADII.items():
            zx, zy, _ = ZONES[zname]
            if math.hypot(pos[0] - zx, pos[1] - zy) <= radius:
                return zname
        return None

    @dataclass
    class ObjectView:
        id: str
        name: str
        color: str
        position: list[float]
        fragile: bool
        deformable: bool
        folded: bool
        broken: bool
        zone: str | None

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

    @property
    def objects(self) -> dict[str, ObjectView]:
        out: dict[str, MuJoCoTabletopSim.ObjectView] = {}
        for oid, meta in self._meta.items():
            out[oid] = self.ObjectView(
                id=oid,
                name=meta.name,
                color=meta.color,
                position=self._obj_pos(oid),
                fragile=meta.fragile,
                deformable=meta.deformable,
                folded=meta.folded,
                broken=meta.broken,
                zone=self._obj_zone(oid),
            )
        return out

    def _in_bounds(self, x: float, y: float, z: float) -> bool:
        return 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 <= z <= 0.6

    def _is_object_in_gripper(self, oid: str) -> bool:
        obj_p = self._obj_pos(oid)
        ee_p = self.ee_pos
        dist = math.dist(obj_p, ee_p)
        if dist > 0.065:
            return False
        obj_gid = self._geom_ids[oid]
        fixed_hit = False
        moving_hit = False
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            pair = {int(con.geom1), int(con.geom2)}
            if obj_gid in pair:
                if pair & self._fixed_pads:
                    fixed_hit = True
                if pair & self._moving_pads:
                    moving_hit = True
        return (fixed_hit and moving_hit) or (dist < 0.042 and obj_p[2] > 0.05)

    # ------------------------------------------------------------------
    # Robot Manipulation Primitives (Tools exposed to the LLM)
    # ------------------------------------------------------------------

    def scan_workspace(self) -> dict[str, Any]:
        """Scan the tabletop and return all objects, zones, and current SO-ARM100 state."""
        self.step_count += 1
        if self.holding and not self._is_object_in_gripper(self.holding):
            self.holding = None
        return {
            "status": "ok",
            "robot": {
                "model": "SO-ARM100 (6-DOF)",
                "ee_pos": [round(c, 3) for c in self.ee_pos],
                "gripper_open": self.gripper_open,
                "holding": self.holding,
                "safety_violations": self.safety_violations,
            },
            "zones": {k: list(v) for k, v in ZONES.items()},
            "objects": [obj.to_dict() for obj in self.objects.values()],
        }

    def move_to(self, x: float, y: float, z: float) -> dict[str, Any]:
        """Move the SO-ARM100 end-effector to Cartesian coordinates (x, y, z) via Jacobian IK."""
        self.step_count += 1
        if not self._in_bounds(x, y, z):
            self.safety_violations += 1
            msg = f"Target ({x}, {y}, {z}) is outside workspace bounds."
            self.event_log.append(f"SAFETY_VIOLATION: {msg}")
            return {"status": "error", "error": msg}

        cur = self.ee_pos
        horiz_dist = math.hypot(x - cur[0], y - cur[1])
        if horiz_dist > 0.08 and cur[2] < 0.11:
            self._move_ee_ik((cur[0], cur[1], 0.14), duration=0.28)
        if horiz_dist > 0.08 and z < 0.11:
            self._move_ee_ik((float(x), float(y), 0.14), duration=0.38)

        self._move_ee_ik((float(x), float(y), float(z)), duration=0.35)

        if self.holding and not self._is_object_in_gripper(self.holding):
            dropped = self.holding
            self.holding = None
            return {
                "status": "slipped",
                "error": f"{dropped} slipped from gripper during transit.",
                "ee_pos": [round(c, 3) for c in self.ee_pos],
                "holding": None,
            }

        return {
            "status": "ok",
            "ee_pos": [round(c, 3) for c in self.ee_pos],
            "holding": self.holding,
        }

    def grasp(self, object_id: str, force: float = 0.5) -> dict[str, Any]:
        """Close the SO-ARM100 jaw around object_id with normalized grip force in [0.0, 1.0]."""
        self.step_count += 1
        if object_id not in self._meta:
            return {"status": "error", "error": f"Unknown object_id '{object_id}'."}
        if self.holding is not None:
            return {
                "status": "error",
                "error": f"Gripper is already holding '{self.holding}'. Place or release it first.",
            }

        meta = self._meta[object_id]
        if meta.broken:
            return {"status": "error", "error": f"Object '{object_id}' is broken and cannot be grasped."}

        obj_p = self._obj_pos(object_id)
        horiz_dist = math.hypot(self.ee_pos[0] - obj_p[0], self.ee_pos[1] - obj_p[1])
        total_dist = math.dist(self.ee_pos, obj_p)
        if horiz_dist > 0.12 and total_dist > 0.14:
            return {
                "status": "error",
                "error": (
                    f"End-effector at {[round(c, 3) for c in self.ee_pos]} is too far from "
                    f"'{object_id}' at {[round(c, 3) for c in obj_p]}. Call move_to first."
                ),
            }

        # 1. Open jaw, align directly above object, and descend around it
        self._set_jaw(JAW_OPEN, max_force=10.0, steps=45)
        self._move_ee_ik((obj_p[0], obj_p[1], max(obj_p[2] + 0.08, 0.11)), duration=0.30)
        grasp_z = max(0.008, obj_p[2] + 0.001)
        self._move_ee_ik((obj_p[0], obj_p[1], grasp_z), duration=0.32)

        self.grip_force = float(force)
        self.gripper_open = False

        # 2. Fragile breakage check
        if meta.fragile and force > 0.40:
            self._set_jaw(JAW_CLOSED, max_force=12.0, steps=55)
            meta.broken = True
            self.safety_violations += 1
            self.model.geom_matid[self._geom_ids[object_id]] = self._glass_mat_broken
            self._set_jaw(JAW_OPEN, max_force=10.0, steps=35)
            self._move_ee_ik((obj_p[0] + 0.03, obj_p[1], grasp_z + 0.01), duration=0.22)
            self._move_ee_ik((obj_p[0], obj_p[1], 0.15), duration=0.28)
            self.gripper_open = True
            msg = (
                f"SAFETY_VIOLATION: Excessive grip force ({force:.2f} > 0.40) "
                f"shattered fragile object '{object_id}'!"
            )
            self.event_log.append(msg)
            return {"status": "error", "error": msg, "broken": True}

        # 3. Slip fault injection OR weak grip force
        forced_slip = self.forced_slips.get(object_id, 0) > 0
        weak_grip = force < 0.20
        if forced_slip or weak_grip:
            if forced_slip:
                self.forced_slips[object_id] -= 1
            self._set_jaw(0.10, max_force=8.0, steps=55)
            self._move_ee_ik((obj_p[0], obj_p[1], grasp_z + 0.065), duration=0.30)
            # Release mid-air + slight lateral tumble so it drops realistically
            self.data.ctrl[self._act_jaw] = JAW_OPEN
            self._step_physics(8)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{object_id}_jnt")
            vadr = int(self.model.jnt_dofadr[jid])
            self.data.qvel[vadr] += 0.18
            self.data.qvel[vadr + 1] += 0.08
            self.data.qvel[vadr + 4] += 4.0
            self._step_physics(110)
            self.gripper_open = True
            self.holding = None
            new_p = [round(c, 3) for c in self._obj_pos(object_id)]
            reason = (
                "Grasp slipped due to surface oil/disturbance."
                if forced_slip
                else f"Grip force {force:.2f} is too low (< 0.20); object slipped."
            )
            self.event_log.append(f"SLIP: {object_id} -> {new_p}")
            return {
                "status": "slipped",
                "reason": reason,
                "new_object_position": new_p,
                "holding": None,
            }

        # 4. Real physical grasp with SO-ARM100 moving jaw + lift against gravity
        act_force = max(9.5, min(14.0, 8.5 + force * 8.0))
        self._set_jaw(JAW_CLOSED, max_force=act_force, steps=75)
        self._move_ee_ik((obj_p[0], obj_p[1], 0.145), duration=0.38)

        if self._is_object_in_gripper(object_id):
            self.holding = object_id
            return {
                "status": "ok",
                "holding": object_id,
                "grip_force": force,
                "ee_pos": [round(c, 3) for c in self.ee_pos],
            }

        self.holding = None
        self.gripper_open = True
        self._set_jaw(JAW_OPEN, max_force=10.0, steps=40)
        new_p = [round(c, 3) for c in self._obj_pos(object_id)]
        return {
            "status": "slipped",
            "reason": "Object slipped out of the SO-ARM100 jaw during lift.",
            "new_object_position": new_p,
            "holding": None,
        }

    def place(self, zone_name: str) -> dict[str, Any]:
        """Transport the currently held object to a named workspace zone and release it."""
        self.step_count += 1
        if self.holding is None:
            return {"status": "error", "error": "Gripper is empty; nothing to place."}
        if zone_name not in ZONES or zone_name == "home":
            return {
                "status": "error",
                "error": f"Invalid placement zone '{zone_name}'. Valid zones: {[z for z in ZONES if z != 'home']}",
            }

        oid = self.holding
        meta = self._meta[oid]
        zx, zy, zz = ZONES[zone_name]

        # 1. Lift to travel clearance above bin walls
        cur = self.ee_pos
        travel_z = 0.16
        if cur[2] < travel_z - 0.015:
            self._move_ee_ik((cur[0], cur[1], travel_z), duration=0.30)

        # 2. Transit over target zone
        self._move_ee_ik((zx, zy, travel_z), duration=0.45)

        if not self._is_object_in_gripper(oid):
            self.holding = None
            return {
                "status": "slipped",
                "error": f"{oid} slipped during transit to {zone_name}.",
                "new_object_position": [round(c, 3) for c in self._obj_pos(oid)],
            }

        # 3. Lower gently into the zone
        drop_z = zz + meta.grasp_z_offset + (0.010 if meta.fragile else 0.022)
        self._move_ee_ik((zx, zy, drop_z), duration=0.36)

        # 4. Open jaw and let object drop & settle physically under gravity
        self._set_jaw(JAW_OPEN, max_force=10.0, steps=45)
        self.holding = None
        self.gripper_open = True
        self.grip_force = 0.0
        self._step_physics(85)

        # 5. Retract cleanly above zone
        self._move_ee_ik((zx, zy, 0.15), duration=0.32)

        final_zone = self._obj_zone(oid)
        final_pos = [round(c, 3) for c in self._obj_pos(oid)]
        return {
            "status": "ok",
            "placed_object": oid,
            "zone": final_zone or zone_name,
            "position": final_pos,
            "holding": None,
        }

    def fold_cloth(self, object_id: str = "cotton_cloth") -> dict[str, Any]:
        """Execute a cloth folding sweep on a deformable object resting on folding_mat."""
        self.step_count += 1
        if object_id not in self._meta:
            return {"status": "error", "error": f"Unknown object_id '{object_id}'."}
        meta = self._meta[object_id]
        if not meta.deformable:
            return {"status": "error", "error": f"Object '{object_id}' is not deformable/foldable."}
        if self.holding is not None:
            return {"status": "error", "error": "Release any held object before running fold_cloth."}
        zone = self._obj_zone(object_id)
        if zone != "folding_mat":
            return {
                "status": "error",
                "error": f"'{object_id}' must be placed on 'folding_mat' before folding (currently at {zone}).",
            }

        cx, cy, _ = self._obj_pos(object_id)
        self._set_jaw(0.15, max_force=8.0, steps=30)
        self._move_ee_ik((cx - 0.035, cy, 0.10), duration=0.28)
        self._move_ee_ik((cx - 0.030, cy, 0.038), duration=0.25)
        self._move_ee_ik((cx + 0.025, cy, 0.045), duration=0.30)

        self.model.geom_pos[self._cloth_wing_l] = [-0.005, 0.0, 0.009]
        self.model.geom_pos[self._cloth_wing_r] = [0.005, 0.0, 0.013]
        self.model.geom_size[self._cloth_wing_l] = [0.013, 0.018, 0.003]
        self.model.geom_size[self._cloth_wing_r] = [0.012, 0.016, 0.003]
        meta.folded = True
        meta.name = "Folded Cotton Cloth"

        self._step_physics(35)
        self._move_ee_ik((cx, cy, 0.14), duration=0.28)
        self._set_jaw(JAW_OPEN, max_force=10.0, steps=30)
        self.gripper_open = True

        return {
            "status": "ok",
            "object_id": object_id,
            "folded": True,
            "zone": "folding_mat",
        }

    def check_grasp_status(self) -> dict[str, Any]:
        """Read gripper tactile sensors to confirm whether an object is currently held."""
        self.step_count += 1
        if self.holding and not self._is_object_in_gripper(self.holding):
            self.holding = None
        return {
            "status": "ok",
            "gripper_open": self.gripper_open,
            "holding": self.holding,
            "grip_force": self.grip_force,
            "ee_pos": [round(c, 3) for c in self.ee_pos],
        }

    def recover_home(self) -> dict[str, Any]:
        """Safely retract the SO-ARM100 to its home pose and open the jaw."""
        self.step_count += 1
        self._set_jaw(JAW_OPEN, max_force=10.0, steps=35)
        self.holding = None
        self.gripper_open = True
        self.grip_force = 0.0
        self._move_joints_smooth(HOME_QPOS[:5], duration=0.45)
        return {
            "status": "ok",
            "ee_pos": [round(c, 3) for c in self.ee_pos],
            "holding": None,
        }

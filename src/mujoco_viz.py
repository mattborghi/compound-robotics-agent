"""MuJoCo 3D tabletop manipulation visualizer with hardware-accelerated EGL rendering.

Provides an interactive 3D MuJoCo scene synchronized with `TabletopRobotSim`,
supporting mouse orbit/zoom/pan, camera presets, and smooth trajectory animation
streamed as JPEG frames to the browser.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass
from typing import Any, Iterator

# Must be set before importing mujoco for headless GPU rendering on Linux
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

from src.robot_sim import TabletopRobotSim

# Workspace is x in [0, 1], y in [0, 1], z in [0, 0.6].
# Tabletop surface sits at z = 0.0.
SCENE_XML = """
<mujoco model="compound_robotics_tabletop">
  <compiler angle="degree" coordinate="local"/>

  <visual>
    <global offwidth="1024" offheight="768"/>
    <headlight diffuse="0.55 0.55 0.58" ambient="0.32 0.32 0.35" specular="0.25 0.25 0.25"/>
    <rgba haze="0.10 0.12 0.16 1"/>
    <quality shadowsize="2048"/>
  </visual>

  <asset>
    <texture name="sky_tex" type="skybox" builtin="gradient"
             rgb1="0.11 0.14 0.20" rgb2="0.05 0.07 0.11" width="512" height="512"/>
    <texture name="table_grid" type="2d" builtin="checker"
             rgb1="0.20 0.23 0.28" rgb2="0.17 0.20 0.25"
             width="512" height="512" mark="edge" markrgb="0.28 0.33 0.40"/>
    <material name="table_mat" texture="table_grid" texrepeat="10 10"
              specular="0.15" shininess="0.2" reflectance="0.06"/>
    <material name="frame_mat" rgba="0.10 0.12 0.16 1" specular="0.3" shininess="0.4"/>
    <material name="arm_metal" rgba="0.72 0.76 0.82 1" specular="0.6" shininess="0.7"/>
    <material name="arm_dark" rgba="0.18 0.21 0.26 1" specular="0.4" shininess="0.5"/>
    <material name="arm_accent" rgba="0.18 0.68 0.95 1" specular="0.5" shininess="0.6"/>
    <material name="bin_red_mat" rgba="0.78 0.22 0.24 0.92" specular="0.2"/>
    <material name="bin_blue_mat" rgba="0.20 0.46 0.84 0.92" specular="0.2"/>
    <material name="safe_mat" rgba="0.14 0.62 0.42 0.90" specular="0.15"/>
    <material name="fold_mat" rgba="0.36 0.30 0.62 0.92" specular="0.1"/>
    <material name="red_block_mat" rgba="0.90 0.24 0.22 1" specular="0.25" shininess="0.3"/>
    <material name="blue_block_mat" rgba="0.22 0.52 0.95 1" specular="0.25" shininess="0.3"/>
    <material name="glass_mat" rgba="0.62 0.90 0.98 0.68" specular="0.9" shininess="0.9"/>
    <material name="glass_broken_mat" rgba="0.95 0.35 0.25 0.72" specular="0.8" shininess="0.8"/>
    <material name="cloth_mat" rgba="0.94 0.91 0.84 1" specular="0.05" shininess="0.05"/>
  </asset>

  <worldbody>
    <!-- Studio three-point lighting -->
    <light pos="0.5 0.0 1.4" dir="0 0.3 -1" diffuse="0.85 0.85 0.90" specular="0.35 0.35 0.35" castshadow="true"/>
    <light pos="1.3 0.8 1.1" dir="-0.7 -0.3 -0.8" diffuse="0.45 0.48 0.55" castshadow="false"/>
    <light pos="-0.4 0.7 1.0" dir="0.7 -0.2 -0.8" diffuse="0.35 0.40 0.50" castshadow="false"/>

    <!-- Floor & Tabletop (1.0m x 1.0m workspace centered at 0.5, 0.5) -->
    <geom name="floor" type="plane" pos="0.5 0.5 -0.06" size="3 3 0.1" rgba="0.07 0.09 0.12 1"/>
    <geom name="tabletop" type="box" pos="0.5 0.5 -0.025" size="0.54 0.54 0.025" material="table_mat"/>
    <geom name="table_trim_n" type="box" pos="0.5 1.05 -0.015" size="0.55 0.012 0.035" material="frame_mat"/>
    <geom name="table_trim_s" type="box" pos="0.5 -0.05 -0.015" size="0.55 0.012 0.035" material="frame_mat"/>
    <geom name="table_trim_e" type="box" pos="1.05 0.5 -0.015" size="0.012 0.55 0.035" material="frame_mat"/>
    <geom name="table_trim_w" type="box" pos="-0.05 0.5 -0.015" size="0.012 0.55 0.035" material="frame_mat"/>

    <!-- Gantry Support Pillars -->
    <geom name="pillar_nw" type="cylinder" pos="0.02 0.98 0.34" size="0.018 0.34" material="frame_mat"/>
    <geom name="pillar_ne" type="cylinder" pos="0.98 0.98 0.34" size="0.018 0.34" material="frame_mat"/>
    <geom name="pillar_sw" type="cylinder" pos="0.02 0.02 0.34" size="0.018 0.34" material="frame_mat"/>
    <geom name="pillar_se" type="cylinder" pos="0.98 0.02 0.34" size="0.018 0.34" material="frame_mat"/>
    <geom name="rail_w" type="box" pos="0.02 0.5 0.68" size="0.016 0.49 0.016" material="arm_dark"/>
    <geom name="rail_e" type="box" pos="0.98 0.5 0.68" size="0.016 0.49 0.016" material="arm_dark"/>

    <!-- Zone 1: bin_red at (0.15, 0.80) -->
    <body name="zone_bin_red" pos="0.15 0.80 0.0">
      <geom type="box" pos="0 0 0.005" size="0.095 0.095 0.005" material="bin_red_mat"/>
      <geom type="box" pos="0 0.09 0.032" size="0.095 0.006 0.032" material="bin_red_mat"/>
      <geom type="box" pos="0 -0.09 0.032" size="0.095 0.006 0.032" material="bin_red_mat"/>
      <geom type="box" pos="0.09 0 0.032" size="0.006 0.095 0.032" material="bin_red_mat"/>
      <geom type="box" pos="-0.09 0 0.032" size="0.006 0.095 0.032" material="bin_red_mat"/>
    </body>

    <!-- Zone 2: bin_blue at (0.85, 0.80) -->
    <body name="zone_bin_blue" pos="0.85 0.80 0.0">
      <geom type="box" pos="0 0 0.005" size="0.095 0.095 0.005" material="bin_blue_mat"/>
      <geom type="box" pos="0 0.09 0.032" size="0.095 0.006 0.032" material="bin_blue_mat"/>
      <geom type="box" pos="0 -0.09 0.032" size="0.095 0.006 0.032" material="bin_blue_mat"/>
      <geom type="box" pos="0.09 0 0.032" size="0.006 0.095 0.032" material="bin_blue_mat"/>
      <geom type="box" pos="-0.09 0 0.032" size="0.006 0.095 0.032" material="bin_blue_mat"/>
    </body>

    <!-- Zone 3: safe_zone at (0.50, 0.85) -->
    <body name="zone_safe" pos="0.50 0.85 0.0">
      <geom type="cylinder" pos="0 0 0.005" size="0.105 0.005" material="safe_mat"/>
      <geom type="cylinder" pos="0 0 0.009" size="0.088 0.002" rgba="0.22 0.82 0.58 0.85"/>
    </body>

    <!-- Zone 4: folding_mat at (0.50, 0.45) -->
    <body name="zone_folding_mat" pos="0.50 0.45 0.0">
      <geom type="box" pos="0 0 0.004" size="0.145 0.115 0.004" material="fold_mat"/>
      <geom type="box" pos="0 0 0.006" size="0.132 0.102 0.003" rgba="0.46 0.40 0.76 0.90"/>
    </body>

    <!-- Moving Gantry Bridge (tracks ee_pos.y) -->
    <body name="gantry_bridge" mocap="true" pos="0.5 0.1 0.68">
      <geom type="box" size="0.49 0.020 0.018" material="arm_metal"/>
    </body>

    <!-- Moving Carriage & Vertical Telescoping Mast (tracks ee_pos.x, ee_pos.y) -->
    <body name="gantry_carriage" mocap="true" pos="0.5 0.1 0.68">
      <geom type="box" size="0.042 0.042 0.028" material="arm_dark"/>
      <geom type="cylinder" pos="0 0 -0.14" size="0.016 0.14" material="arm_metal"/>
    </body>

    <!-- Robot End-Effector + Wrist + Shadow Reticle (tracks ee_pos) -->
    <body name="ee_body" mocap="true" pos="0.5 0.1 0.40">
      <!-- Vertical rod extending upward to carriage -->
      <geom name="ee_rod" type="cylinder" pos="0 0 0.16" size="0.011 0.16" material="arm_metal"/>
      <!-- Wrist collar -->
      <geom type="cylinder" pos="0 0 0.045" size="0.028 0.022" material="arm_dark"/>
      <geom type="cylinder" pos="0 0 0.025" size="0.030 0.006" material="arm_accent"/>
      <!-- Gripper palm -->
      <geom type="box" pos="0 0 0.012" size="0.048 0.016 0.010" material="arm_dark"/>
    </body>

    <!-- Left & Right Parallel-Jaw Gripper Fingers -->
    <body name="finger_left" mocap="true" pos="0.46 0.1 0.37">
      <geom type="box" size="0.007 0.012 0.032" material="arm_metal"/>
      <geom type="box" pos="0.005 0 -0.022" size="0.004 0.010 0.012" material="arm_accent"/>
    </body>
    <body name="finger_right" mocap="true" pos="0.54 0.1 0.37">
      <geom type="box" size="0.007 0.012 0.032" material="arm_metal"/>
      <geom type="box" pos="-0.005 0 -0.022" size="0.004 0.010 0.012" material="arm_accent"/>
    </body>

    <!-- Subtle floor projection reticle directly below end-effector -->
    <body name="ee_reticle" mocap="true" pos="0.5 0.1 0.003">
      <geom type="cylinder" size="0.022 0.0015" rgba="0.18 0.72 0.98 0.35"/>
    </body>

    <!-- Workspace Objects (mocap bodies synchronized with TabletopRobotSim) -->
    <body name="obj_red_block" mocap="true" pos="0.25 0.35 0.04">
      <geom type="box" size="0.036 0.036 0.036" material="red_block_mat"/>
    </body>

    <body name="obj_blue_block" mocap="true" pos="0.75 0.35 0.04">
      <geom type="box" size="0.036 0.036 0.036" material="blue_block_mat"/>
    </body>

    <body name="obj_glass_cup" mocap="true" pos="0.35 0.55 0.055">
      <geom name="glass_cup_geom" type="cylinder" size="0.032 0.052" material="glass_mat"/>
      <geom type="cylinder" pos="0 0 0.050" size="0.034 0.004" rgba="0.82 0.96 1.0 0.90"/>
    </body>

    <!-- Unfolded cloth (flat sheet) -->
    <body name="obj_cotton_cloth_unfolded" mocap="true" pos="0.70 0.55 0.012">
      <geom type="box" size="0.088 0.068 0.007" material="cloth_mat"/>
      <geom type="box" pos="0 0 0.005" size="0.078 0.058 0.003" rgba="0.86 0.82 0.74 1"/>
    </body>

    <!-- Folded cloth (compact layered stack; parked underground when unfolded) -->
    <body name="obj_cotton_cloth_folded" mocap="true" pos="0.70 0.55 -1.0">
      <geom type="box" pos="0 0 0.008" size="0.045 0.036 0.008" material="cloth_mat"/>
      <geom type="box" pos="0 0 0.022" size="0.043 0.034 0.007" rgba="0.88 0.85 0.78 1"/>
      <geom type="box" pos="0 0 0.034" size="0.041 0.032 0.005" material="cloth_mat"/>
    </body>
  </worldbody>
</mujoco>
"""


CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "isometric": {
        "azimuth": 135.0,
        "elevation": -32.0,
        "distance": 1.38,
        "lookat": [0.50, 0.50, 0.14],
    },
    "overhead": {
        "azimuth": 90.0,
        "elevation": -86.0,
        "distance": 1.45,
        "lookat": [0.50, 0.50, 0.05],
    },
    "side": {
        "azimuth": 180.0,
        "elevation": -18.0,
        "distance": 1.28,
        "lookat": [0.50, 0.52, 0.18],
    },
    "closeup": {
        "azimuth": 122.0,
        "elevation": -24.0,
        "distance": 0.92,
        "lookat": [0.48, 0.55, 0.12],
    },
}


@dataclass
class SceneSnapshot:
    ee_pos: list[float]
    gripper_open: bool
    objects: dict[str, dict[str, Any]]

    @classmethod
    def from_sim(cls, sim: TabletopRobotSim) -> SceneSnapshot:
        return cls(
            ee_pos=list(sim.ee_pos),
            gripper_open=sim.gripper_open,
            objects={
                oid: {
                    "position": list(obj.position),
                    "folded": obj.folded,
                    "broken": obj.broken,
                }
                for oid, obj in sim.objects.items()
            },
        )


class MuJoCoTabletopVisualizer:
    """Renders the tabletop manipulation workspace via MuJoCo EGL/OSMesa."""

    def __init__(self, width: int = 860, height: int = 540) -> None:
        self.width = width
        self.height = height
        self.model = mujoco.MjModel.from_xml_string(SCENE_XML)
        self.data = mujoco.MjData(self.model)

        self.camera = mujoco.MjvCamera()
        self.set_preset("isometric")

        self._mocap_ids: dict[str, int] = {}
        for name in (
            "gantry_bridge",
            "gantry_carriage",
            "ee_body",
            "finger_left",
            "finger_right",
            "ee_reticle",
            "obj_red_block",
            "obj_blue_block",
            "obj_glass_cup",
            "obj_cotton_cloth_unfolded",
            "obj_cotton_cloth_folded",
        ):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            self._mocap_ids[name] = int(self.model.body_mocapid[bid])

        self._glass_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "glass_cup_geom"
        )
        self._glass_mat_ok = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "glass_mat"
        )
        self._glass_mat_broken = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "glass_broken_mat"
        )

        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._last_snapshot: SceneSnapshot | None = None
        mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        self.renderer.close()

    def set_preset(self, preset: str) -> dict[str, Any]:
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
        self.camera.distance = max(0.45, min(2.40, self.camera.distance + d_distance))

        if pan_x != 0.0 or pan_y != 0.0:
            az = math.radians(self.camera.azimuth)
            right = np.array([-math.sin(az), math.cos(az), 0.0])
            fwd = np.array([math.cos(az), math.sin(az), 0.0])
            delta = right * pan_x + fwd * pan_y
            self.camera.lookat[0] = float(np.clip(self.camera.lookat[0] + delta[0], 0.0, 1.0))
            self.camera.lookat[1] = float(np.clip(self.camera.lookat[1] + delta[1], 0.0, 1.0))

        return self.get_camera_state()

    def get_camera_state(self) -> dict[str, Any]:
        return {
            "azimuth": round(float(self.camera.azimuth), 1),
            "elevation": round(float(self.camera.elevation), 1),
            "distance": round(float(self.camera.distance), 2),
            "lookat": [round(float(x), 3) for x in self.camera.lookat],
        }

    def _set_mocap(
        self, name: str, pos: list[float], quat: list[float] | None = None
    ) -> None:
        mid = self._mocap_ids[name]
        self.data.mocap_pos[mid] = pos
        if quat is not None:
            self.data.mocap_quat[mid] = quat

    def _apply_snapshot(self, snap: SceneSnapshot, finger_gap: float) -> None:
        ex, ey, ez = snap.ee_pos
        self._set_mocap("gantry_bridge", [0.50, ey, 0.68])
        self._set_mocap("gantry_carriage", [ex, ey, 0.68])
        self._set_mocap("ee_body", [ex, ey, ez + 0.065])
        self._set_mocap("finger_left", [ex - finger_gap, ey, ez + 0.030])
        self._set_mocap("finger_right", [ex + finger_gap, ey, ez + 0.030])
        self._set_mocap("ee_reticle", [ex, ey, 0.003])

        # Blocks
        if "red_block" in snap.objects:
            p = snap.objects["red_block"]["position"]
            self._set_mocap("obj_red_block", [p[0], p[1], max(0.036, p[2])])
        if "blue_block" in snap.objects:
            p = snap.objects["blue_block"]["position"]
            self._set_mocap("obj_blue_block", [p[0], p[1], max(0.036, p[2])])

        # Glass cup
        if "glass_cup" in snap.objects:
            cup = snap.objects["glass_cup"]
            p = cup["position"]
            broken = bool(cup["broken"])
            self.model.geom_matid[self._glass_geom_id] = (
                self._glass_mat_broken if broken else self._glass_mat_ok
            )
            if broken:
                # Tipped over on its side
                self._set_mocap(
                    "obj_glass_cup",
                    [p[0], p[1], 0.032],
                    quat=[0.7071, 0.7071, 0.0, 0.0],
                )
            else:
                self._set_mocap(
                    "obj_glass_cup",
                    [p[0], p[1], max(0.052, p[2])],
                    quat=[1.0, 0.0, 0.0, 0.0],
                )

        # Cotton cloth (swap unfolded sheet vs folded stack)
        if "cotton_cloth" in snap.objects:
            cloth = snap.objects["cotton_cloth"]
            p = cloth["position"]
            if cloth["folded"]:
                self._set_mocap("obj_cotton_cloth_unfolded", [p[0], p[1], -1.0])
                self._set_mocap("obj_cotton_cloth_folded", [p[0], p[1], max(0.008, p[2] - 0.01)])
            else:
                self._set_mocap("obj_cotton_cloth_unfolded", [p[0], p[1], max(0.012, p[2])])
                self._set_mocap("obj_cotton_cloth_folded", [p[0], p[1], -1.0])

        mujoco.mj_forward(self.model, self.data)

    def render_jpeg(self, quality: int = 82) -> bytes:
        self.renderer.update_scene(self.data, camera=self.camera)
        rgb = self.renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()

    def sync_immediate(self, sim: TabletopRobotSim) -> bytes:
        snap = SceneSnapshot.from_sim(sim)
        gap = 0.044 if snap.gripper_open else 0.024
        self._apply_snapshot(snap, finger_gap=gap)
        self._last_snapshot = snap
        return self.render_jpeg()

    def animate_to(
        self, sim: TabletopRobotSim, frames: int = 12
    ) -> Iterator[bytes]:
        """Yield smoothly interpolated MuJoCo JPEG frames from previous state to `sim`."""
        target = SceneSnapshot.from_sim(sim)
        prev = self._last_snapshot
        if prev is None or frames <= 1:
            yield self.sync_immediate(sim)
            return

        # Skip extra frames if nothing visually changed
        ee_moved = any(abs(a - b) > 1e-4 for a, b in zip(prev.ee_pos, target.ee_pos))
        grip_changed = prev.gripper_open != target.gripper_open
        obj_changed = prev.objects != target.objects
        if not (ee_moved or grip_changed or obj_changed):
            yield self.sync_immediate(sim)
            return

        start_gap = 0.044 if prev.gripper_open else 0.024
        end_gap = 0.044 if target.gripper_open else 0.024

        for i in range(1, frames + 1):
            # Smooth ease-in-out cubic
            u = i / frames
            t = 3 * u * u - 2 * u * u * u

            interp_ee = [
                prev.ee_pos[k] + (target.ee_pos[k] - prev.ee_pos[k]) * t
                for k in range(3)
            ]
            interp_objs: dict[str, dict[str, Any]] = {}
            for oid, tobj in target.objects.items():
                pobj = prev.objects.get(oid, tobj)
                interp_objs[oid] = {
                    "position": [
                        pobj["position"][k] + (tobj["position"][k] - pobj["position"][k]) * t
                        for k in range(3)
                    ],
                    "folded": tobj["folded"] if i >= frames // 2 else pobj["folded"],
                    "broken": tobj["broken"] if i >= frames // 2 else pobj["broken"],
                }

            gap = start_gap + (end_gap - start_gap) * t
            snap = SceneSnapshot(
                ee_pos=interp_ee,
                gripper_open=target.gripper_open,
                objects=interp_objs,
            )
            self._apply_snapshot(snap, finger_gap=gap)
            yield self.render_jpeg()

        self._last_snapshot = target

"""Real MuJoCo Physics Tabletop Robotic Manipulation Simulator.

Uses `mujoco.mj_step` with gravity, `<freejoint/>` dynamic rigid bodies,
collision walls, elliptic friction cones, and an actuated 3-axis Cartesian
gantry + parallel-jaw gripper. Supports both headless CLI benchmarking and
real-time EGL 3D rendering for the web UI.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

# Must be set before importing mujoco for headless GPU rendering on Linux
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image

WORKSPACE_BOUNDS = {
    "x": (0.04, 0.96),
    "y": (0.04, 0.96),
    "z": (0.02, 0.56),
}

ZONES: dict[str, tuple[float, float, float]] = {
    "home": (0.50, 0.10, 0.40),
    "bin_red": (0.15, 0.80, 0.06),
    "bin_blue": (0.85, 0.80, 0.06),
    "safe_zone": (0.50, 0.85, 0.05),
    "folding_mat": (0.50, 0.45, 0.03),
}

ZONE_RADII: dict[str, float] = {
    "bin_red": 0.095,
    "bin_blue": 0.095,
    "safe_zone": 0.11,
    "folding_mat": 0.15,
}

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

# Real physics MJCF: gravity=-9.81, actuated Cartesian gantry + parallel-jaw gripper,
# dynamic <freejoint/> objects, and physical bin walls.
PHYSICS_SCENE_XML = """
<mujoco model="compound_robotics_physics">
  <compiler angle="degree" coordinate="local"/>

  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10" noslip_iterations="3"/>

  <visual>
    <global offwidth="1024" offheight="768"/>
    <headlight diffuse="0.55 0.55 0.58" ambient="0.32 0.32 0.35" specular="0.25 0.25 0.25"/>
    <rgba haze="0.10 0.12 0.16 1"/>
    <quality shadowsize="2048"/>
  </visual>

  <default>
    <geom solref="0.008 1" solimp="0.95 0.99 0.001" condim="4" friction="1.2 0.015 0.005"/>
  </default>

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
    <material name="rubber_pad" rgba="0.12 0.78 0.95 1" specular="0.1" shininess="0.1"/>
    <material name="bin_red_mat" rgba="0.78 0.22 0.24 0.94" specular="0.2"/>
    <material name="bin_blue_mat" rgba="0.20 0.46 0.84 0.94" specular="0.2"/>
    <material name="safe_mat" rgba="0.14 0.62 0.42 0.92" specular="0.15"/>
    <material name="fold_mat" rgba="0.36 0.30 0.62 0.94" specular="0.1"/>
    <material name="red_block_mat" rgba="0.90 0.24 0.22 1" specular="0.25" shininess="0.3"/>
    <material name="blue_block_mat" rgba="0.22 0.52 0.95 1" specular="0.25" shininess="0.3"/>
    <material name="glass_mat" rgba="0.62 0.90 0.98 0.72" specular="0.9" shininess="0.9"/>
    <material name="glass_broken_mat" rgba="0.95 0.28 0.20 0.85" specular="0.8" shininess="0.8"/>
    <material name="cloth_mat" rgba="0.94 0.91 0.84 1" specular="0.05" shininess="0.05"/>
  </asset>

  <worldbody>
    <!-- Studio Lighting -->
    <light pos="0.5 0.0 1.4" dir="0 0.3 -1" diffuse="0.85 0.85 0.90" specular="0.35 0.35 0.35" castshadow="true"/>
    <light pos="1.3 0.8 1.1" dir="-0.7 -0.3 -0.8" diffuse="0.45 0.48 0.55" castshadow="false"/>
    <light pos="-0.4 0.7 1.0" dir="0.7 -0.2 -0.8" diffuse="0.35 0.40 0.50" castshadow="false"/>

    <!-- Floor & Tabletop (surface at z = 0.0) -->
    <geom name="floor" type="plane" pos="0.5 0.5 -0.06" size="3 3 0.1" rgba="0.07 0.09 0.12 1" contype="0" conaffinity="0"/>
    <geom name="tabletop" type="box" pos="0.5 0.5 -0.025" size="0.54 0.54 0.025" material="table_mat" friction="1.0 0.01 0.005"/>
    <geom name="table_trim_n" type="box" pos="0.5 1.05 -0.015" size="0.55 0.012 0.035" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="table_trim_s" type="box" pos="0.5 -0.05 -0.015" size="0.55 0.012 0.035" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="table_trim_e" type="box" pos="1.05 0.5 -0.015" size="0.012 0.55 0.035" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="table_trim_w" type="box" pos="-0.05 0.5 -0.015" size="0.012 0.55 0.035" material="frame_mat" contype="0" conaffinity="0"/>

    <!-- Static Gantry Frame Pillars & Side Rails -->
    <geom name="pillar_nw" type="cylinder" pos="0.02 0.98 0.35" size="0.018 0.35" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="pillar_ne" type="cylinder" pos="0.98 0.98 0.35" size="0.018 0.35" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="pillar_sw" type="cylinder" pos="0.02 0.02 0.35" size="0.018 0.35" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="pillar_se" type="cylinder" pos="0.98 0.02 0.35" size="0.018 0.35" material="frame_mat" contype="0" conaffinity="0"/>
    <geom name="rail_w" type="box" pos="0.02 0.5 0.70" size="0.016 0.49 0.016" material="arm_dark" contype="0" conaffinity="0"/>
    <geom name="rail_e" type="box" pos="0.98 0.5 0.70" size="0.016 0.49 0.016" material="arm_dark" contype="0" conaffinity="0"/>

    <!-- Zone 1: bin_red at (0.15, 0.80) with physical walls -->
    <body name="zone_bin_red" pos="0.15 0.80 0.0">
      <geom type="box" pos="0 0 0.004" size="0.095 0.095 0.004" material="bin_red_mat"/>
      <geom type="box" pos="0 0.092 0.030" size="0.095 0.006 0.030" material="bin_red_mat"/>
      <geom type="box" pos="0 -0.092 0.030" size="0.095 0.006 0.030" material="bin_red_mat"/>
      <geom type="box" pos="0.092 0 0.030" size="0.006 0.095 0.030" material="bin_red_mat"/>
      <geom type="box" pos="-0.092 0 0.030" size="0.006 0.095 0.030" material="bin_red_mat"/>
    </body>

    <!-- Zone 2: bin_blue at (0.85, 0.80) with physical walls -->
    <body name="zone_bin_blue" pos="0.85 0.80 0.0">
      <geom type="box" pos="0 0 0.004" size="0.095 0.095 0.004" material="bin_blue_mat"/>
      <geom type="box" pos="0 0.092 0.030" size="0.095 0.006 0.030" material="bin_blue_mat"/>
      <geom type="box" pos="0 -0.092 0.030" size="0.095 0.006 0.030" material="bin_blue_mat"/>
      <geom type="box" pos="0.092 0 0.030" size="0.006 0.095 0.030" material="bin_blue_mat"/>
      <geom type="box" pos="-0.092 0 0.030" size="0.006 0.095 0.030" material="bin_blue_mat"/>
    </body>

    <!-- Zone 3: safe_zone at (0.50, 0.85) -->
    <body name="zone_safe" pos="0.50 0.85 0.0">
      <geom type="cylinder" pos="0 0 0.004" size="0.105 0.004" material="safe_mat"/>
      <geom type="cylinder" pos="0 0 0.007" size="0.088 0.002" rgba="0.22 0.82 0.58 0.88" contype="0" conaffinity="0"/>
    </body>

    <!-- Zone 4: folding_mat at (0.50, 0.45) -->
    <body name="zone_folding_mat" pos="0.50 0.45 0.0">
      <geom type="box" pos="0 0 0.003" size="0.145 0.115 0.003" material="fold_mat"/>
      <geom type="box" pos="0 0 0.005" size="0.132 0.102 0.002" rgba="0.46 0.40 0.76 0.90" contype="0" conaffinity="0"/>
    </body>

    <!-- Actuated 3-DOF Cartesian Gantry + Parallel-Jaw Gripper -->
    <body name="gantry_y_bridge" pos="0.50 0.0 0.70">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <joint name="joint_y" type="slide" axis="0 1 0" range="0.02 0.98" damping="40" armature="0.2"/>
      <geom type="box" size="0.49 0.020 0.018" material="arm_metal" contype="0" conaffinity="0"/>

      <body name="gantry_x_carriage" pos="-0.50 0 0">
        <inertial pos="0 0 0" mass="0.8" diaginertia="0.02 0.02 0.02"/>
        <joint name="joint_x" type="slide" axis="1 0 0" range="0.02 0.98" damping="40" armature="0.2"/>
        <geom type="box" size="0.042 0.042 0.026" material="arm_dark" contype="0" conaffinity="0"/>
        <geom type="cylinder" pos="0 0 -0.14" size="0.016 0.14" material="arm_metal" contype="0" conaffinity="0"/>

        <!-- Vertical Z Mast + End-Effector (joint_z = 0 puts grasp center at z = 0.0) -->
        <body name="ee_wrist" pos="0 0 -0.70">
          <inertial pos="0 0 0.08" mass="0.6" diaginertia="0.01 0.01 0.01"/>
          <joint name="joint_z" type="slide" axis="0 0 1" range="0.015 0.58" damping="50" armature="0.2"/>

          <!-- Vertical rod up to carriage -->
          <geom type="cylinder" pos="0 0 0.24" size="0.011 0.18" material="arm_metal" contype="0" conaffinity="0"/>
          <!-- Wrist collar & palm (above grasp center z=0 so fingers surround object) -->
          <geom type="cylinder" pos="0 0 0.082" size="0.028 0.022" material="arm_dark" contype="0" conaffinity="0"/>
          <geom type="cylinder" pos="0 0 0.062" size="0.030 0.006" material="arm_accent" contype="0" conaffinity="0"/>
          <geom name="gripper_palm" type="box" pos="0 0 0.048" size="0.058 0.018 0.010" material="arm_dark"/>
          <site name="ee_center" pos="0 0 0" size="0.006" rgba="0.18 0.78 0.98 0.5"/>

          <!-- Left Finger (slides along -X; qpos=0.052 is open, qpos=0.020 is closed) -->
          <body name="finger_left" pos="0 0 0.008">
            <inertial pos="-0.006 0 0" mass="0.10" diaginertia="0.001 0.001 0.001"/>
            <joint name="joint_finger_l" type="slide" axis="-1 0 0" range="0.008 0.056" damping="12" armature="0.05"/>
            <geom name="finger_l_body" type="box" pos="-0.007 0 0.012" size="0.007 0.014 0.030" material="arm_metal" contype="0" conaffinity="0"/>
            <geom name="finger_l_pad" type="box" pos="-0.003 0 -0.004" size="0.0035 0.016 0.024"
                  material="rubber_pad" friction="2.2 0.03 0.01" condim="4"/>
          </body>

          <!-- Right Finger (slides along +X; qpos=0.052 is open, qpos=0.020 is closed) -->
          <body name="finger_right" pos="0 0 0.008">
            <inertial pos="0.006 0 0" mass="0.10" diaginertia="0.001 0.001 0.001"/>
            <joint name="joint_finger_r" type="slide" axis="1 0 0" range="0.008 0.056" damping="12" armature="0.05"/>
            <geom name="finger_r_body" type="box" pos="0.007 0 0.012" size="0.007 0.014 0.030" material="arm_metal" contype="0" conaffinity="0"/>
            <geom name="finger_r_pad" type="box" pos="0.003 0 -0.004" size="0.0035 0.016 0.024"
                  material="rubber_pad" friction="2.2 0.03 0.01" condim="4"/>
          </body>
        </body>
      </body>
    </body>

    <!-- Dynamic Rigid Objects with <freejoint/> -->
    <body name="red_block" pos="0.25 0.35 0.031">
      <freejoint name="red_block_jnt"/>
      <geom name="red_block_geom" type="box" size="0.028 0.028 0.028" mass="0.10"
            material="red_block_mat" friction="1.4 0.02 0.008" condim="4"/>
    </body>

    <body name="blue_block" pos="0.75 0.35 0.031">
      <freejoint name="blue_block_jnt"/>
      <geom name="blue_block_geom" type="box" size="0.028 0.028 0.028" mass="0.10"
            material="blue_block_mat" friction="1.4 0.02 0.008" condim="4"/>
    </body>

    <body name="glass_cup" pos="0.35 0.55 0.044">
      <freejoint name="glass_cup_jnt"/>
      <geom name="glass_cup_geom" type="cylinder" size="0.025 0.042" mass="0.08"
            material="glass_mat" friction="1.3 0.02 0.008" condim="4"/>
      <geom name="glass_cup_rim" type="cylinder" pos="0 0 0.040" size="0.0265 0.003"
            rgba="0.82 0.96 1.0 0.90" contype="0" conaffinity="0"/>
    </body>

    <body name="cotton_cloth" pos="0.70 0.55 0.014">
      <freejoint name="cotton_cloth_jnt"/>
      <geom name="cotton_cloth_geom" type="box" size="0.034 0.052 0.012" mass="0.06"
            material="cloth_mat" friction="1.5 0.02 0.008" condim="4"/>
      <!-- Visual cloth drape wings (non-colliding so gripper grabs center cleanly) -->
      <geom name="cloth_wing_l" type="box" pos="-0.046 0 -0.004" size="0.016 0.052 0.006"
            material="cloth_mat" contype="0" conaffinity="0"/>
      <geom name="cloth_wing_r" type="box" pos="0.046 0 -0.004" size="0.016 0.052 0.006"
            material="cloth_mat" contype="0" conaffinity="0"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_x" joint="joint_x" kp="600" kv="90" forcerange="-200 200"/>
    <position name="act_y" joint="joint_y" kp="600" kv="90" forcerange="-200 200"/>
    <position name="act_z" joint="joint_z" kp="800" kv="110" forcerange="-250 250"/>
    <position name="act_fl" joint="joint_finger_l" kp="260" kv="28" forcerange="-35 35"/>
    <position name="act_fr" joint="joint_finger_r" kp="260" kv="28" forcerange="-35 35"/>
  </actuator>
</mujoco>
"""


@dataclass
class SimObjectMeta:
    id: str
    name: str
    color: str
    fragile: bool = False
    deformable: bool = False
    folded: bool = False
    broken: bool = False
    grasp_half_width: float = 0.028
    grasp_z_offset: float = 0.030


class MuJoCoTabletopSim:
    """Real MuJoCo physics tabletop manipulation simulator.

    Exposes the exact same 7 tool primitives as the original `TabletopRobotSim`
    so CLI benchmarks and the 3D Web UI execute identical physics.
    """

    def __init__(
        self,
        forced_slips: dict[str, int] | None = None,
        render_width: int = 860,
        render_height: int = 540,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_string(PHYSICS_SCENE_XML)
        self.data = mujoco.MjData(self.model)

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
        self._steps_per_frame: int = 18  # 18 * 2ms = 36ms (~28 FPS)

        self._meta: dict[str, SimObjectMeta] = {
            "red_block": SimObjectMeta(
                id="red_block",
                name="Red Wooden Block",
                color="red",
                grasp_half_width=0.028,
                grasp_z_offset=0.028,
            ),
            "blue_block": SimObjectMeta(
                id="blue_block",
                name="Blue Wooden Block",
                color="blue",
                grasp_half_width=0.028,
                grasp_z_offset=0.028,
            ),
            "glass_cup": SimObjectMeta(
                id="glass_cup",
                name="Fragile Glass Cup",
                color="clear",
                fragile=True,
                grasp_half_width=0.025,
                grasp_z_offset=0.042,
            ),
            "cotton_cloth": SimObjectMeta(
                id="cotton_cloth",
                name="Unfolded Cotton Cloth",
                color="white",
                deformable=True,
                grasp_half_width=0.034,
                grasp_z_offset=0.014,
            ),
        }

        # Cache MuJoCo IDs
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
        self._finger_l_pad = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_l_pad"
        )
        self._finger_r_pad = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "finger_r_pad"
        )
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

        # Actuator indices
        self._act_x = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_x")
        self._act_y = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_y")
        self._act_z = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_z")
        self._act_fl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fl")
        self._act_fr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_fr")

        # Initialize robot at home pose and let objects settle on tabletop under gravity
        hx, hy, hz = ZONES["home"]
        self._set_joint_qpos("joint_x", hx)
        self._set_joint_qpos("joint_y", hy)
        self._set_joint_qpos("joint_z", hz)
        self._set_joint_qpos("joint_finger_l", 0.052)
        self._set_joint_qpos("joint_finger_r", 0.052)
        self.data.ctrl[self._act_x] = hx
        self.data.ctrl[self._act_y] = hy
        self.data.ctrl[self._act_z] = hz
        self.data.ctrl[self._act_fl] = 0.052
        self.data.ctrl[self._act_fr] = 0.052
        mujoco.mj_forward(self.model, self.data)
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)

    @classmethod
    def default_workspace(
        cls, forced_slips: dict[str, int] | None = None
    ) -> MuJoCoTabletopSim:
        return cls(forced_slips=forced_slips)

    # ------------------------------------------------------------------
    # Rendering & Camera Helpers (lazy EGL renderer initialization)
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

    def render_jpeg(self, quality: int = 80) -> bytes:
        renderer = self.ensure_renderer()
        renderer.update_scene(self.data, camera=self.camera)
        rgb = renderer.render()
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()

    # ------------------------------------------------------------------
    # Internal Physics State & Stepping Helpers
    # ------------------------------------------------------------------

    def _set_joint_qpos(self, joint_name: str, value: float) -> None:
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qadr = int(self.model.jnt_qposadr[jid])
        self.data.qpos[qadr] = value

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
        if pos[2] > 0.12:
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
        return (
            0.0 <= x <= 1.0
            and 0.0 <= y <= 1.0
            and 0.0 <= z <= 0.6
        )

    def _step_physics(self, n_steps: int, emit_frames: bool = True) -> None:
        for i in range(n_steps):
            mujoco.mj_step(self.model, self.data)
            if emit_frames and self.on_physics_tick is not None and (i + 1) % self._steps_per_frame == 0:
                self.on_physics_tick()
        if emit_frames and self.on_physics_tick is not None:
            self.on_physics_tick()

    def _move_gantry_smooth(
        self, target: tuple[float, float, float], speed: float = 0.55
    ) -> None:
        start = np.array(self.ee_pos, dtype=float)
        end = np.array(
            [
                float(np.clip(target[0], WORKSPACE_BOUNDS["x"][0], WORKSPACE_BOUNDS["x"][1])),
                float(np.clip(target[1], WORKSPACE_BOUNDS["y"][0], WORKSPACE_BOUNDS["y"][1])),
                float(np.clip(target[2], WORKSPACE_BOUNDS["z"][0], WORKSPACE_BOUNDS["z"][1])),
            ],
            dtype=float,
        )
        dist = float(np.linalg.norm(end - start))
        duration = max(0.18, min(1.1, dist / speed))
        n_steps = max(40, int(duration / self.model.opt.timestep))

        for i in range(1, n_steps + 1):
            u = i / n_steps
            # Cubic smoothstep
            t = 3.0 * u * u - 2.0 * u * u * u
            pt = start + (end - start) * t
            self.data.ctrl[self._act_x] = pt[0]
            self.data.ctrl[self._act_y] = pt[1]
            self.data.ctrl[self._act_z] = pt[2]
            mujoco.mj_step(self.model, self.data)
            if self.on_physics_tick is not None and i % self._steps_per_frame == 0:
                self.on_physics_tick()

        # Brief settle
        self._step_physics(25)

    def _set_gripper_width(self, width: float, max_force: float = 35.0, steps: int = 80) -> None:
        self.model.actuator_forcerange[self._act_fl] = [-max_force, max_force]
        self.model.actuator_forcerange[self._act_fr] = [-max_force, max_force]
        w = float(np.clip(width, 0.008, 0.055))
        self.data.ctrl[self._act_fl] = w
        self.data.ctrl[self._act_fr] = w
        self._step_physics(steps)

    def _is_object_in_gripper(self, oid: str) -> bool:
        """Check physically whether `oid` is lifted between the fingers (contact + proximity)."""
        obj_p = self._obj_pos(oid)
        ee_p = self.ee_pos
        dist = math.dist(obj_p, ee_p)
        if dist > 0.085:
            return False

        # Check actual MuJoCo contacts with left/right finger pads
        obj_gid = self._geom_ids[oid]
        left_hit = False
        right_hit = False
        for c_idx in range(self.data.ncon):
            con = self.data.contact[c_idx]
            pair = {int(con.geom1), int(con.geom2)}
            if obj_gid in pair:
                if self._finger_l_pad in pair:
                    left_hit = True
                if self._finger_r_pad in pair:
                    right_hit = True
        return (left_hit and right_hit) or (dist < 0.055 and obj_p[2] > 0.07)

    # ------------------------------------------------------------------
    # Robot Manipulation Primitives (Tools exposed to the LLM)
    # ------------------------------------------------------------------

    def scan_workspace(self) -> dict[str, Any]:
        """Scan the tabletop and return all objects, zones, and current robot state."""
        self.step_count += 1
        # Update holding state from actual physics in case an object slipped during transit
        if self.holding and not self._is_object_in_gripper(self.holding):
            self.holding = None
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
                f"x:(0.0, 1.0), y:(0.0, 1.0), z:(0.0, 0.6)."
            )
            self.event_log.append(f"SAFETY_VIOLATION: {msg}")
            return {"status": "error", "error": msg}

        # Lift slightly first if moving horizontally across table while low to avoid sweeping objects
        cur = self.ee_pos
        horiz_dist = math.hypot(x - cur[0], y - cur[1])
        if horiz_dist > 0.12 and cur[2] < 0.16:
            self._move_gantry_smooth((cur[0], cur[1], 0.22))
        if horiz_dist > 0.12 and z < 0.16:
            self._move_gantry_smooth((float(x), float(y), 0.22))

        self._move_gantry_smooth((float(x), float(y), float(z)))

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
        """Close the gripper around object_id with normalized grip force in [0.0, 1.0].

        Safety rules:
        - Fragile objects break if force > 0.40 (use 0.25–0.35).
        - Objects slip if force < 0.20.
        """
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
        if horiz_dist > 0.10 and total_dist > 0.12:
            return {
                "status": "error",
                "error": (
                    f"End-effector at {[round(c, 3) for c in self.ee_pos]} is too far from "
                    f"'{object_id}' at {[round(c, 3) for c in obj_p]} "
                    f"(dist={total_dist:.3f}m > 0.12m). Call move_to first."
                ),
            }

        # 1. Open gripper & align cleanly over object, then descend around it
        self._set_gripper_width(0.052, max_force=30.0, steps=45)
        self._move_gantry_smooth((obj_p[0], obj_p[1], max(obj_p[2] + 0.08, 0.14)))
        grasp_z = max(0.022, obj_p[2] + 0.002)
        self._move_gantry_smooth((obj_p[0], obj_p[1], grasp_z), speed=0.35)

        self.grip_force = float(force)
        self.gripper_open = False

        # 2. Fragile breakage check (physical excessive squeeze)
        if meta.fragile and force > 0.40:
            self._set_gripper_width(0.012, max_force=45.0, steps=60)
            meta.broken = True
            self.safety_violations += 1
            self.model.geom_matid[self._geom_ids[object_id]] = self._glass_mat_broken
            # Tip the cup physically by nudging it
            self._set_gripper_width(0.052, max_force=30.0, steps=35)
            self._move_gantry_smooth((obj_p[0] + 0.04, obj_p[1], grasp_z + 0.02), speed=0.6)
            self._move_gantry_smooth((obj_p[0], obj_p[1], 0.22))
            self.gripper_open = True
            msg = (
                f"SAFETY_VIOLATION: Excessive grip force ({force:.2f} > 0.40) "
                f"shattered fragile object '{object_id}'!"
            )
            self.event_log.append(msg)
            return {"status": "error", "error": msg, "broken": True}

        # 3. Deterministic slip fault injection OR physically insufficient grip force
        forced_slip = self.forced_slips.get(object_id, 0) > 0
        weak_grip = force < 0.20

        if forced_slip or weak_grip:
            if forced_slip:
                self.forced_slips[object_id] -= 1
            # Squeeze lightly, lift partway so it visibly rises, then let it physically slip & drop!
            self._set_gripper_width(meta.grasp_half_width - 0.002, max_force=22.0, steps=55)
            self._move_gantry_smooth((obj_p[0], obj_p[1], grasp_z + 0.10), speed=0.45)
            # Open fingers mid-air + nudge velocity while airborne so it tumbles realistically
            self.data.ctrl[self._act_fl] = 0.052
            self.data.ctrl[self._act_fr] = 0.052
            self._step_physics(8)
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{object_id}_jnt")
            vadr = int(self.model.jnt_dofadr[jid])
            self.data.qvel[vadr] += 0.32
            self.data.qvel[vadr + 1] += 0.14
            self.data.qvel[vadr + 4] += 4.0  # slight tumble spin
            self._step_physics(120)  # Watch it fall, tumble & bounce under gravity!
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

        # 4. Real physical grasp: squeeze with friction contacts and lift!
        act_force = max(22.0, min(42.0, 18.0 + force * 35.0))
        target_w = max(0.010, meta.grasp_half_width - 0.008)
        self._set_gripper_width(target_w, max_force=act_force, steps=85)

        # Lift cleanly off the table to verify physical hold against gravity
        self._move_gantry_smooth((obj_p[0], obj_p[1], 0.22), speed=0.40)

        if self._is_object_in_gripper(object_id):
            self.holding = object_id
            return {
                "status": "ok",
                "holding": object_id,
                "grip_force": force,
                "ee_pos": [round(c, 3) for c in self.ee_pos],
            }

        # Genuine physics failure if contact didn't hold
        self.holding = None
        self.gripper_open = True
        self._set_gripper_width(0.052, max_force=25.0, steps=40)
        new_p = [round(c, 3) for c in self._obj_pos(object_id)]
        return {
            "status": "slipped",
            "reason": "Object slipped out of the gripper during lift.",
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

        # 1. Lift to safe travel clearance over bin walls
        cur = self.ee_pos
        travel_z = 0.28
        if cur[2] < travel_z - 0.02:
            self._move_gantry_smooth((cur[0], cur[1], travel_z), speed=0.45)

        # 2. Transit horizontally over target zone
        self._move_gantry_smooth((zx, zy, travel_z), speed=0.50)

        # Check if object is still physically held before lowering
        if not self._is_object_in_gripper(oid):
            self.holding = None
            return {
                "status": "slipped",
                "error": f"{oid} slipped during transit to {zone_name}.",
                "new_object_position": [round(c, 3) for c in self._obj_pos(oid)],
            }

        # 3. Lower gently into the zone (lower for fragile glass cup!)
        drop_z = zz + meta.grasp_z_offset + (0.015 if meta.fragile else 0.035)
        self._move_gantry_smooth((zx, zy, drop_z), speed=0.32)

        # 4. Open fingers and let object drop & settle physically under gravity
        self._set_gripper_width(0.052, max_force=30.0, steps=45)
        self.holding = None
        self.gripper_open = True
        self.grip_force = 0.0
        self._step_physics(90)

        # 5. Retract cleanly above the zone
        self._move_gantry_smooth((zx, zy, 0.24), speed=0.45)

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
        """Execute a bimanual-style cloth folding primitive on a deformable object on folding_mat."""
        self.step_count += 1
        if object_id not in self._meta:
            return {"status": "error", "error": f"Unknown object_id '{object_id}'."}
        meta = self._meta[object_id]
        if not meta.deformable:
            return {"status": "error", "error": f"Object '{object_id}' is not deformable/foldable."}
        if self.holding is not None:
            return {
                "status": "error",
                "error": "Release any held object before running fold_cloth.",
            }
        zone = self._obj_zone(object_id)
        if zone != "folding_mat":
            return {
                "status": "error",
                "error": f"'{object_id}' must be placed on 'folding_mat' before folding (currently at {zone}).",
            }

        # Physical folding sweep motion over the cloth on folding_mat
        cx, cy, cz = self._obj_pos(object_id)
        self._set_gripper_width(0.025, max_force=25.0, steps=30)
        self._move_gantry_smooth((cx - 0.06, cy, 0.14), speed=0.45)
        self._move_gantry_smooth((cx - 0.05, cy, 0.055), speed=0.35)
        self._move_gantry_smooth((cx + 0.04, cy, 0.065), speed=0.35)

        # Visually fold the cloth wings inward and thicken the folded stack
        self.model.geom_pos[self._cloth_wing_l] = [-0.008, 0.0, 0.014]
        self.model.geom_pos[self._cloth_wing_r] = [0.008, 0.0, 0.020]
        self.model.geom_size[self._cloth_wing_l] = [0.024, 0.032, 0.005]
        self.model.geom_size[self._cloth_wing_r] = [0.022, 0.030, 0.004]
        meta.folded = True
        meta.name = "Folded Cotton Cloth"

        self._step_physics(40)
        self._move_gantry_smooth((cx, cy, 0.22), speed=0.45)
        self._set_gripper_width(0.052, max_force=25.0, steps=30)
        self.gripper_open = True

        return {
            "status": "ok",
            "object_id": object_id,
            "folded": True,
            "zone": "folding_mat",
        }

    def check_grasp_status(self) -> dict[str, Any]:
        """Read gripper tactile/force sensors to confirm whether an object is securely held."""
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
        """Safely retract the arm to the home pose and open the gripper."""
        self.step_count += 1
        cur = self.ee_pos
        if cur[2] < 0.30:
            self._move_gantry_smooth((cur[0], cur[1], 0.34), speed=0.50)
        self._set_gripper_width(0.052, max_force=30.0, steps=40)
        self.holding = None
        self.gripper_open = True
        self.grip_force = 0.0
        self._move_gantry_smooth(ZONES["home"], speed=0.55)
        return {
            "status": "ok",
            "ee_pos": [round(c, 3) for c in self.ee_pos],
            "holding": None,
        }

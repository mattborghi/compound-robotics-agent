"""Unified Tabletop Robotic Manipulation Simulator (backed by real MuJoCo physics)."""

from src.mujoco_sim import (
    CAMERA_PRESETS,
    WORKSPACE_BOUNDS,
    ZONES,
    MuJoCoTabletopSim as TabletopRobotSim,
)

__all__ = ["CAMERA_PRESETS", "WORKSPACE_BOUNDS", "ZONES", "TabletopRobotSim"]

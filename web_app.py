"""Interactive 3D MuJoCo Web UI for Compound Robotics Agent (Real MuJoCo Physics).

Run with:
    uv run python web_app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

from src.agent import EpisodeResult, StepMetric, create_agent
from src.gateway import estimate_cost_usd, list_available_providers
from src.robot_sim import CAMERA_PRESETS, TabletopRobotSim
from src.scenarios import SCENARIOS

load_dotenv()

WEB_DIR = Path(__file__).parent / "web"

CUSTOM_SUGGESTIONS: list[dict[str, str]] = [
    {
        "id": "custom_swap_bins",
        "title": "Swap Blocks Across Bins",
        "tag": "custom",
        "goal": "Put the red block in bin_blue and the blue block in bin_red, then return home.",
    },
    {
        "id": "custom_full_reset",
        "title": "Full Workspace Tidy + Fold",
        "tag": "custom",
        "goal": (
            "Tidy the entire table: put the red block in bin_red, the blue block in bin_blue, "
            "gently place the fragile glass cup in safe_zone, move the cotton cloth to "
            "folding_mat and fold it."
        ),
    },
    {
        "id": "custom_inspect_only",
        "title": "Safety Audit (Read-Only)",
        "tag": "custom",
        "goal": (
            "Scan the workspace and report which objects are fragile or deformable and their "
            "coordinates, without moving any objects."
        ),
    },
]

app = FastAPI(title="Compound Robotics Agent — MuJoCo 3D Physics Studio")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


def _serialize_sim_state(sim: TabletopRobotSim) -> dict[str, Any]:
    return {
        "ee_pos": [round(c, 3) for c in sim.ee_pos],
        "gripper_open": sim.gripper_open,
        "holding": sim.holding,
        "safety_violations": sim.safety_violations,
        "step_count": sim.step_count,
        "objects": [obj.to_dict() for obj in sim.objects.values()],
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/snapshot")
async def initial_snapshot() -> Response:
    """Return an instant initial JPEG of the SO-ARM100 tabletop scene for fast first paint."""
    def _render_once() -> bytes:
        s = TabletopRobotSim.default_workspace()
        try:
            return s.render_jpeg(quality=85)
        finally:
            s.close()

    jpg = await asyncio.to_thread(_render_once)
    return Response(content=jpg, media_type="image/jpeg")


@app.get("/api/config")
async def get_config() -> dict[str, Any]:
    default_provider = os.getenv("LLM_PROVIDER", "hybrid").strip().lower()
    if default_provider not in ("hybrid", "multilora", "ollama", "gemini"):
        default_provider = "hybrid"
    return {
        "phase": "Phase 5 — Semantic Cache + Distinct SO-ARM100 Skill LoRAs",
        "branch": "phase-5-semantic-cache-and-skill-loras",
        "default_provider": default_provider,
        "providers": list_available_providers(),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        "camera_presets": list(CAMERA_PRESETS.keys()),
        "benchmark_scenarios": [
            {
                "id": s.id,
                "title": s.title,
                "complexity": s.complexity,
                "goal": s.goal,
            }
            for s in SCENARIOS.values()
        ],
        "custom_suggestions": CUSTOM_SUGGESTIONS,
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()

    # Dedicated single-thread executor so MuJoCo's EGL OpenGL context always lives on one OS thread.
    gl_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-egl")
    sim: TabletopRobotSim = TabletopRobotSim.default_workspace()
    task_running = False
    ws_lock = asyncio.Lock()
    camera_state: dict[str, Any] = sim.get_camera_state()

    async def send_json(payload: dict[str, Any]) -> None:
        async with ws_lock:
            await ws.send_text(json.dumps(payload))

    async def send_frame(jpeg_bytes: bytes) -> None:
        async with ws_lock:
            await ws.send_bytes(jpeg_bytes)

    def _apply_saved_camera(target_sim: TabletopRobotSim) -> None:
        target_sim.camera.azimuth = camera_state["azimuth"]
        target_sim.camera.elevation = camera_state["elevation"]
        target_sim.camera.distance = camera_state["distance"]
        target_sim.camera.lookat[:] = camera_state["lookat"]

    def _render_sim(target_sim: TabletopRobotSim, quality: int = 80) -> bytes:
        return target_sim.render_jpeg(quality=quality)

    def _close_sim(target_sim: TabletopRobotSim) -> None:
        target_sim.close()

    def _handle_camera(msg: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
        nonlocal camera_state
        if msg["type"] == "camera_preset":
            camera_state = sim.set_camera_preset(str(msg.get("preset", "isometric")))
        else:
            camera_state = sim.update_camera(
                d_azimuth=float(msg.get("d_azimuth", 0.0)),
                d_elevation=float(msg.get("d_elevation", 0.0)),
                d_distance=float(msg.get("d_distance", 0.0)),
                pan_x=float(msg.get("pan_x", 0.0)),
                pan_y=float(msg.get("pan_y", 0.0)),
            )
        return sim.render_jpeg(quality=78), camera_state

    try:
        initial_jpg = await loop.run_in_executor(gl_executor, _render_sim, sim)
        await send_frame(initial_jpg)
        await send_json({"type": "state", "sim": _serialize_sim_state(sim)})

        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type in ("camera", "camera_preset"):
                jpg, cam = await loop.run_in_executor(gl_executor, _handle_camera, msg)
                await send_frame(jpg)
                await send_json({"type": "camera_state", "camera": cam})

            elif msg_type == "reset":
                if task_running:
                    await send_json({"type": "error", "message": "Wait for the active task to finish."})
                    continue
                old_sim = sim
                sim = TabletopRobotSim.default_workspace()
                _apply_saved_camera(sim)
                await loop.run_in_executor(gl_executor, _close_sim, old_sim)
                jpg = await loop.run_in_executor(gl_executor, _render_sim, sim)
                await send_frame(jpg)
                await send_json({"type": "reset_done", "sim": _serialize_sim_state(sim)})

            elif msg_type == "run_task":
                if task_running:
                    await send_json({"type": "error", "message": "A task is already running."})
                    continue

                scenario_id = msg.get("scenario_id")
                custom_goal = (msg.get("goal") or "").strip()
                inject_slip = bool(msg.get("inject_slip", False))
                use_cache = bool(msg.get("use_cache", True))
                provider_id = (msg.get("provider") or "hybrid").strip().lower()

                old_sim = sim
                if scenario_id and scenario_id in SCENARIOS:
                    scenario = SCENARIOS[scenario_id]
                    sim = scenario.make_sim()
                    goal = custom_goal or scenario.goal
                    verify_fn = scenario.verify
                    run_id = scenario.id
                    run_title = scenario.title
                else:
                    if not custom_goal:
                        await send_json({"type": "error", "message": "Please enter a prompt first."})
                        continue
                    forced_slips = {"red_block": 1} if inject_slip else None
                    sim = TabletopRobotSim.default_workspace(forced_slips=forced_slips)
                    goal = custom_goal
                    verify_fn = None
                    run_id = "custom_web"
                    run_title = "Custom Prompt"

                _apply_saved_camera(sim)
                await loop.run_in_executor(gl_executor, _close_sim, old_sim)

                task_running = True
                jpg = await loop.run_in_executor(gl_executor, _render_sim, sim)
                await send_frame(jpg)
                await send_json(
                    {
                        "type": "task_started",
                        "scenario_id": run_id,
                        "title": run_title,
                        "goal": goal,
                        "sim": _serialize_sim_state(sim),
                    }
                )

                async def _execute_agent(
                    active_sim: TabletopRobotSim,
                    active_goal: str,
                    active_id: str,
                    active_verify: Any,
                ) -> None:
                    nonlocal task_running
                    cum_in = 0
                    cum_out = 0
                    cum_cost = 0.0
                    cum_lat = 0.0
                    cum_calls = 0
                    last_frame_ts = 0.0

                    # Stream live real-time MuJoCo physics frames directly from mj_step!
                    def _on_physics_tick() -> None:
                        nonlocal last_frame_ts
                        now = time.perf_counter()
                        # Pace frames at ~30 FPS so real-time physics looks natural to the eye
                        dt = now - last_frame_ts
                        if dt < 0.028:
                            time.sleep(0.028 - dt)
                        last_frame_ts = time.perf_counter()
                        frame_jpg = gl_executor.submit(_render_sim, active_sim, 78).result()
                        asyncio.run_coroutine_threadsafe(send_frame(frame_jpg), loop).result()

                    active_sim.on_physics_tick = _on_physics_tick

                    def _on_step(step: StepMetric, final_text: str | None) -> None:
                        nonlocal cum_in, cum_out, cum_cost, cum_lat, cum_calls
                        cum_calls += 1
                        cum_in += step.input_tokens
                        cum_out += step.output_tokens
                        cum_lat += step.latency_ms
                        cum_cost += estimate_cost_usd(
                            step.model, step.input_tokens, step.output_tokens, is_local=step.is_local
                        )

                        frame_jpg = gl_executor.submit(_render_sim, active_sim, 82).result()

                        async def _push_step() -> None:
                            await send_frame(frame_jpg)
                            await send_json(
                                {
                                    "type": "step",
                                    "provider": step.provider,
                                    "model": step.model,
                                    "is_local": step.is_local,
                                    "route_reason": step.route_reason,
                                    "escalated": step.escalated,
                                    "guardrail_blocked": step.guardrail_blocked,
                                    "turn": step.turn,
                                    "latency_ms": round(step.latency_ms, 1),
                                    "input_tokens": step.input_tokens,
                                    "output_tokens": step.output_tokens,
                                    "tool_calls": step.tool_calls,
                                    "final_text": final_text,
                                    "totals": {
                                        "llm_calls": cum_calls,
                                        "latency_ms": round(cum_lat, 1),
                                        "input_tokens": cum_in,
                                        "output_tokens": cum_out,
                                        "est_cost_per_1k": round(cum_cost * 1000, 2),
                                    },
                                    "sim": _serialize_sim_state(active_sim),
                                }
                            )

                        asyncio.run_coroutine_threadsafe(_push_step(), loop).result()

                    def _run_blocking() -> EpisodeResult:
                        agent = create_agent(provider=provider_id, use_cache=use_cache)
                        return agent.run(
                            sim=active_sim,
                            goal=active_goal,
                            scenario_id=active_id,
                            verify_fn=active_verify,
                            on_step=_on_step,
                        )

                    try:
                        res = await asyncio.to_thread(_run_blocking)
                        await send_json(
                            {
                                "type": "task_done",
                                "success": res.success,
                                "verify_detail": res.verify_detail,
                                "final_response": res.final_response,
                                "summary": {
                                    "model": res.model,
                                    "llm_calls": res.llm_calls,
                                    "tool_calls": res.tool_calls_count,
                                    "safety_violations": res.safety_violations,
                                    "total_latency_s": round(res.total_latency_ms / 1000.0, 2),
                                    "input_tokens": res.total_input_tokens,
                                    "output_tokens": res.total_output_tokens,
                                    "est_cost_per_1k": round(res.est_cost_usd * 1000, 2),
                                },
                                "sim": _serialize_sim_state(active_sim),
                            }
                        )
                    except Exception as exc:
                        traceback.print_exc()
                        await send_json({"type": "error", "message": str(exc)})
                    finally:
                        active_sim.on_physics_tick = None
                        task_running = False

                asyncio.create_task(_execute_agent(sim, goal, run_id, verify_fn))

    except WebSocketDisconnect:
        pass
    finally:
        await loop.run_in_executor(gl_executor, _close_sim, sim)
        gl_executor.shutdown(wait=False)


def main() -> None:
    host = os.getenv("WEB_HOST", "127.0.0.1")
    port = int(os.getenv("WEB_PORT", "8000"))
    print(f"Starting Compound Robotics Agent 3D MuJoCo Physics Studio at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()

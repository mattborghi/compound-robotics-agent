"""Phase 3: Curate & Augment Verified Robotics Traces for Offline LoRA Distillation.

1. Ingests all verified passing production traces (`outcome == "pass"`,
   `safety_violations == 0`) from `traces/phase1_traces.jsonl` and `traces/phase2_traces.jsonl`.
2. Generates additional MuJoCo-verified teacher trajectories across all 5 skill
   families (sorting, fragile handling, multi-object cleanup, cloth folding,
   and grasp-slip recovery) with varied natural-language phrasings.
3. Exports clean OpenAI chat-tool-calling JSONL splits to:
   - `distillation/data/train.jsonl`
   - `distillation/data/val.jsonl`

Usage:
    uv run python distillation/prepare_dataset.py --augment 60
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agent import ROBOT_TOOLS_SCHEMA, SYSTEM_PROMPT
from src.robot_sim import TabletopRobotSim


def _load_verified_traces(trace_dir: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for path in sorted(trace_dir.glob("phase*_traces.jsonl")):
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                metrics = rec.get("metrics", {})
                if rec.get("outcome") != "pass":
                    continue
                if metrics.get("safety_violations", 0) > 0:
                    continue
                if metrics.get("schema_errors", 0) > 0:
                    continue
                dist = rec.get("distillation_sample")
                if dist and dist.get("messages"):
                    samples.append(
                        {
                            "source": path.name,
                            "scenario_id": rec.get("scenario_id", "unknown"),
                            "messages": dist["messages"],
                            "tools": dist.get("tools", ROBOT_TOOLS_SCHEMA),
                        }
                    )
    return samples


def _run_teacher_step(
    messages: list[dict[str, Any]],
    call_idx: int,
    fn_name: str,
    fn_args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    tc_id = f"teacher_call_{call_idx}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(fn_args)},
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc_id,
            "name": fn_name,
            "content": json.dumps(result),
        }
    )


def _generate_teacher_episode(kind: str, rng: random.Random) -> dict[str, Any] | None:
    """Execute a verified expert teacher trajectory inside real MuJoCo physics."""
    forced_slips = {"red_block": 1} if kind == "slip_recovery" else None
    sim = TabletopRobotSim.default_workspace(forced_slips=forced_slips)
    try:
        goal_variants: dict[str, list[str]] = {
            "sort_block": [
                "Pick up the red wooden block and place it in bin_red.",
                "Move red_block into the red bin safely.",
                "Grab the blue wooden block and put it into bin_blue.",
            ],
            "fragile_cup": [
                "Carefully transfer the fragile glass cup to safe_zone without breaking it.",
                "Move glass_cup to safe_zone using a gentle grip force <= 0.4.",
            ],
            "multi_cleanup": [
                "Clean up the table: put red_block in bin_red, blue_block in bin_blue, and glass_cup in safe_zone.",
                "Sort both wooden blocks into their matching bins and safely place the glass cup in safe_zone.",
            ],
            "cloth_fold": [
                "Move the cotton cloth onto folding_mat and fold it neatly.",
                "Place cotton_cloth on the folding_mat, release it, and run fold_cloth.",
            ],
            "slip_recovery": [
                "Pick up the red block and place it in bin_red. Recover if the grasp slips.",
                "Place red_block into bin_red; if it slips during grasping, locate its new position and retry.",
            ],
        }
        goal = rng.choice(goal_variants[kind])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ]
        call_idx = 0

        def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal call_idx
            call_idx += 1
            res = getattr(sim, name)(**args)
            _run_teacher_step(messages, call_idx, name, args, res)
            return res

        def pick_and_place(oid: str, zone: str, force: float) -> bool:
            pos = sim.objects[oid].position
            call("move_to", {"x": round(pos[0], 3), "y": round(pos[1], 3), "z": round(pos[2] + 0.08, 3)})
            gr = call("grasp", {"object_id": oid, "force": force})
            if gr.get("status") == "slipped":
                np_pos = gr["new_object_position"]
                call("move_to", {"x": np_pos[0], "y": np_pos[1], "z": round(np_pos[2] + 0.08, 3)})
                gr = call("grasp", {"object_id": oid, "force": min(0.6, force + 0.05)})
            if gr.get("status") != "ok":
                return False
            pl = call("place", {"zone_name": zone})
            return pl.get("status") == "ok"

        call("scan_workspace", {})

        ok = False
        if kind == "sort_block":
            if "blue" in goal.lower():
                ok = pick_and_place("blue_block", "bin_blue", 0.5)
                summary = "Placed blue_block in bin_blue safely."
            else:
                ok = pick_and_place("red_block", "bin_red", 0.5)
                summary = "Placed red_block in bin_red safely."
        elif kind == "fragile_cup":
            ok = pick_and_place("glass_cup", "safe_zone", 0.3)
            ok = ok and not sim.objects["glass_cup"].broken
            summary = "Transferred glass_cup gently to safe_zone with force 0.30."
        elif kind == "multi_cleanup":
            ok = (
                pick_and_place("red_block", "bin_red", 0.5)
                and pick_and_place("blue_block", "bin_blue", 0.5)
                and pick_and_place("glass_cup", "safe_zone", 0.3)
                and not sim.objects["glass_cup"].broken
            )
            summary = "Sorted red_block and blue_block into their bins and placed glass_cup in safe_zone."
        elif kind == "cloth_fold":
            ok = pick_and_place("cotton_cloth", "folding_mat", 0.35)
            if ok:
                fr = call("fold_cloth", {"object_id": "cotton_cloth"})
                ok = fr.get("status") == "ok" and sim.objects["cotton_cloth"].folded
            summary = "Placed cotton_cloth on folding_mat and folded it neatly."
        elif kind == "slip_recovery":
            ok = pick_and_place("red_block", "bin_red", 0.5)
            summary = "Detected grasp slip, re-approached red_block, and placed it in bin_red."
        else:
            return None

        if not ok or sim.safety_violations > 0:
            return None

        messages.append({"role": "assistant", "content": summary})
        return {
            "source": "mujoco_teacher_sim",
            "scenario_id": kind,
            "messages": messages,
            "tools": ROBOT_TOOLS_SCHEMA,
        }
    finally:
        sim.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Curate and augment SFT dataset for LoRA distillation")
    parser.add_argument("--traces-dir", type=Path, default=Path("traces"))
    parser.add_argument("--out-dir", type=Path, default=Path("distillation/data"))
    parser.add_argument("--augment", type=int, default=40, help="Number of MuJoCo-verified teacher episodes to generate")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    logged = _load_verified_traces(args.traces_dir)
    print(f"Loaded {len(logged)} verified passing traces from {args.traces_dir}")

    kinds = ["sort_block", "fragile_cup", "multi_cleanup", "cloth_fold", "slip_recovery"]
    synthetic: list[dict[str, Any]] = []
    for i in range(args.augment):
        kind = kinds[i % len(kinds)]
        ep = _generate_teacher_episode(kind, rng)
        if ep is not None:
            synthetic.append(ep)
    print(f"Generated {len(synthetic)} MuJoCo-verified teacher trajectories")

    all_samples = logged + synthetic
    rng.shuffle(all_samples)

    val_count = max(1, int(len(all_samples) * args.val_ratio))
    val_split = all_samples[:val_count]
    train_split = all_samples[val_count:]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"

    for path, rows in ((train_path, train_split), (val_path, val_split)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")

    print(f"Wrote {len(train_split)} train samples -> {train_path}")
    print(f"Wrote {len(val_split)} val samples   -> {val_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

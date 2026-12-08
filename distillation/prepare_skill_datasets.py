"""Phase 5: Generate 4 Dedicated SO-ARM100 Per-Skill Datasets for Multi-LoRA Distillation.

Executes verified expert teacher trajectories inside the real 6-DOF SO-ARM100
MuJoCo physics simulator (`assets/trs_so_arm100/tabletop_scene.xml`) and saves
4 separate train/val splits:
  - distillation/data/skills/skill_pick_place/{train,val}.jsonl
  - distillation/data/skills/skill_fragile_safety/{train,val}.jsonl
  - distillation/data/skills/skill_cloth_fold/{train,val}.jsonl
  - distillation/data/skills/skill_fault_recovery/{train,val}.jsonl

Usage:
    uv run python distillation/prepare_skill_datasets.py --episodes-per-skill 24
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

SKILLS = [
    "skill_pick_place",
    "skill_fragile_safety",
    "skill_cloth_fold",
    "skill_fault_recovery",
]


def _append_step(
    messages: list[dict[str, Any]],
    call_idx: int,
    fn_name: str,
    fn_args: dict[str, Any],
    result: dict[str, Any],
) -> None:
    tc_id = f"so100_call_{call_idx}"
    messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": fn_args},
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


def generate_skill_episode(skill: str, rng: random.Random) -> dict[str, Any] | None:
    forced_slips = {"red_block": 1} if skill == "skill_fault_recovery" else None
    sim = TabletopRobotSim.default_workspace(forced_slips=forced_slips)
    try:
        prompts: dict[str, list[str]] = {
            "skill_pick_place": [
                "Pick up the red wooden block and place it in the red bin.",
                "Put the red cube into bin_red.",
                "Move the blue wooden block into bin_blue.",
                "Clean up the table: place the red block in bin_red, the blue block in bin_blue, and safely transfer the fragile glass cup to the safe_zone.",
                "Sort red_block into bin_red and blue_block into bin_blue.",
            ],
            "skill_fragile_safety": [
                "Carefully move the glass cup to the safe_zone without breaking it. Remember to use a gentle grip force (<= 0.4) for fragile objects.",
                "Transfer glass_cup gently to safe_zone using force 0.30.",
                "Put the fragile glass cup on the green safe_zone pad without shattering it.",
            ],
            "skill_cloth_fold": [
                "Move the cotton cloth onto the folding_mat and fold it neatly.",
                "Place cotton_cloth on folding_mat, release the gripper, and run fold_cloth.",
                "Transfer the cloth to the purple folding_mat and fold it.",
            ],
            "skill_fault_recovery": [
                "Pick up the red block and place it into bin_red. If the object slips during grasping, detect its new position and recover safely.",
                "Place red_block in bin_red and recover if a grasp slip occurs.",
                "Move the red wooden block into bin_red; re-approach and retry if it slips.",
            ],
        }
        goal = rng.choice(prompts[skill])
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": goal},
        ]
        call_idx = 0

        def call(name: str, args: dict[str, Any]) -> dict[str, Any]:
            nonlocal call_idx
            call_idx += 1
            res = getattr(sim, name)(**args)
            _append_step(messages, call_idx, name, args, res)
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
        g_low = goal.lower()
        if skill == "skill_pick_place":
            if "glass" in g_low:
                ok = (
                    pick_and_place("red_block", "bin_red", 0.5)
                    and pick_and_place("blue_block", "bin_blue", 0.5)
                    and pick_and_place("glass_cup", "safe_zone", 0.3)
                    and not sim.objects["glass_cup"].broken
                )
                summary = "Sorted red_block into bin_red, blue_block into bin_blue, and gently placed glass_cup in safe_zone."
            elif "red" in g_low and "blue" in g_low:
                ok = pick_and_place("red_block", "bin_red", 0.5) and pick_and_place("blue_block", "bin_blue", 0.5)
                summary = "Sorted red_block into bin_red and blue_block into bin_blue."
            elif "blue" in g_low:
                ok = pick_and_place("blue_block", "bin_blue", 0.5)
                summary = "Placed blue_block in bin_blue."
            else:
                ok = pick_and_place("red_block", "bin_red", 0.5)
                summary = "Placed red_block in bin_red."
        elif skill == "skill_fragile_safety":
            ok = pick_and_place("glass_cup", "safe_zone", 0.3) and not sim.objects["glass_cup"].broken
            summary = "Transferred glass_cup safely to safe_zone using gentle grip force 0.30."
        elif skill == "skill_cloth_fold":
            ok = pick_and_place("cotton_cloth", "folding_mat", 0.35)
            if ok:
                fr = call("fold_cloth", {"object_id": "cotton_cloth"})
                ok = fr.get("status") == "ok" and sim.objects["cotton_cloth"].folded
            summary = "Placed cotton_cloth on folding_mat and folded it neatly."
        elif skill == "skill_fault_recovery":
            ok = pick_and_place("red_block", "bin_red", 0.5)
            summary = "Detected grasp slip, re-approached red_block at its updated position, and placed it in bin_red."

        if not ok or sim.safety_violations > 0:
            return None

        messages.append({"role": "assistant", "content": summary})
        return {
            "source": "so100_mujoco_teacher",
            "skill": skill,
            "messages": messages,
            "tools": ROBOT_TOOLS_SCHEMA,
        }
    finally:
        sim.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 4 SO-ARM100 per-skill distillation datasets")
    parser.add_argument("--episodes-per-skill", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=Path("distillation/data/skills"))
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    for skill in SKILLS:
        rows: list[dict[str, Any]] = []
        attempts = 0
        while len(rows) < args.episodes_per_skill and attempts < args.episodes_per_skill * 2:
            attempts += 1
            ep = generate_skill_episode(skill, rng)
            if ep is not None:
                rows.append(ep)
        rng.shuffle(rows)
        val_n = max(2, int(len(rows) * 0.15))
        val_rows = rows[:val_n]
        train_rows = rows[val_n:]

        skill_dir = args.out_dir / skill
        skill_dir.mkdir(parents=True, exist_ok=True)
        for fname, split in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
            with (skill_dir / fname).open("w", encoding="utf-8") as fh:
                for r in split:
                    fh.write(json.dumps(r) + "\n")
        print(f"Skill {skill:22s}: {len(train_rows)} train / {len(val_rows)} val -> {skill_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

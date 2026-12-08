"""Phase 5: Train 4 Distinct Per-Skill 4-Bit QLoRA Adapters for SO-ARM100 Multi-LoRA Serving.

Trains dedicated ~58 MB LoRA adapters on `Qwen/Qwen2.5-3B-Instruct`:
  - adapters/skill_pick_place/
  - adapters/skill_fragile_safety/
  - adapters/skill_cloth_fold/
  - adapters/skill_fault_recovery/

Usage:
    # Train all 4 specialist adapters sequentially
    uv run python distillation/train_skill_loras.py --epochs 3

    # Or train a single skill adapter
    uv run python distillation/train_skill_loras.py --skill skill_fragile_safety --epochs 3
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SKILLS = [
    "skill_pick_place",
    "skill_fragile_safety",
    "skill_cloth_fold",
    "skill_fault_recovery",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train distinct per-skill LoRA adapters")
    parser.add_argument("--skill", type=str, choices=SKILLS, default=None, help="Train a single skill (default: all 4)")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--data-root", type=Path, default=Path("distillation/data/skills"))
    parser.add_argument("--adapters-root", type=Path, default=Path("adapters"))
    args = parser.parse_args()

    targets = [args.skill] if args.skill else SKILLS
    for idx, skill in enumerate(targets, start=1):
        train_file = args.data_root / skill / "train.jsonl"
        val_file = args.data_root / skill / "val.jsonl"
        out_dir = args.adapters_root / skill
        if not train_file.exists():
            raise FileNotFoundError(
                f"{train_file} not found. Run `uv run python distillation/prepare_skill_datasets.py` first."
            )

        print(f"\n=== [{idx}/{len(targets)}] Training distinct LoRA adapter: {skill} ===", flush=True)
        t0 = time.perf_counter()
        cmd = [
            sys.executable,
            "distillation/train_lora.py",
            "--base-model",
            args.base_model,
            "--train-file",
            str(train_file),
            "--val-file",
            str(val_file),
            "--output-dir",
            str(out_dir),
            "--epochs",
            str(args.epochs),
        ]
        subprocess.run(cmd, check=True)
        print(f"=== Finished {skill} in {time.perf_counter() - t0:.1f}s -> {out_dir} ===", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

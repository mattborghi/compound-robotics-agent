"""Phase 3: Generate an Ollama Modelfile to serve your distilled LoRA adapter locally.

Usage:
    uv run python distillation/export_ollama.py
    ollama create robotics-qwen-lora -f distillation/Modelfile
    OLLAMA_MODEL=robotics-qwen-lora uv run python evals/run_evals.py --provider ollama
"""

from __future__ import annotations

import argparse
from pathlib import Path

MODELFILE_TEMPLATE = """FROM {base_ollama_model}
ADAPTER {adapter_path}

PARAMETER temperature 0.0
PARAMETER num_ctx 4096
PARAMETER num_predict 300

SYSTEM \"\"\"You are a distilled tabletop robotics manipulation controller.
Always scan_workspace first, move_to before grasping, keep fragile grip force <= 0.40,
and recover cleanly if a grasp slips.\"\"\"
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Ollama Modelfile for distilled LoRA adapter")
    parser.add_argument("--base-ollama-model", type=str, default="qwen2.5:3b")
    parser.add_argument("--adapter-path", type=Path, default=Path("adapters/robotics_slm_lora"))
    parser.add_argument("--out", type=Path, default=Path("distillation/Modelfile"))
    args = parser.parse_args()

    content = MODELFILE_TEMPLATE.format(
        base_ollama_model=args.base_ollama_model,
        adapter_path=str(args.adapter_path.resolve()),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(content, encoding="utf-8")
    print(f"Wrote {args.out}")
    print("\nNext steps after training your LoRA adapter:")
    print(f"  1. ollama pull {args.base_ollama_model}")
    print(f"  2. ollama create robotics-qwen-lora -f {args.out}")
    print("  3. OLLAMA_MODEL=robotics-qwen-lora uv run python evals/run_evals.py --provider ollama")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

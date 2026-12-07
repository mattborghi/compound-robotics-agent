# Phase 3 — Offline Trace Distillation & Task-Specific LoRA Fine-Tuning

Instead of paying frontier cloud APIs forever—or relying on zero-shot prompting—this branch closes the **data flywheel**: verified passing traces from Phases 1–2 (plus MuJoCo-verified teacher trajectories) are curated into an SFT dataset and distilled into a lightweight **~40 MB LoRA adapter** for a compact open-weight SLM (`Qwen/Qwen2.5-3B-Instruct`).

## Pipeline Overview

```mermaid
flowchart LR
    T["Verified Passing Traces\n(traces/phase1..2_traces.jsonl)"] --> P["distillation/prepare_dataset.py\n+ MuJoCo Teacher Augmentation"]
    P --> D["distillation/data/\ntrain.jsonl & val.jsonl"]
    D --> L["distillation/train_lora.py\n4-bit QLoRA (RTX 4060 / Colab T4)"]
    L --> A["adapters/robotics_slm_lora/\n(~40 MB LoRA Weights)"]
    A --> O["distillation/export_ollama.py\nServe via Ollama or vLLM (Phase 4)"]
```

## Quick Start

### 1. Curate & Augment the Golden Distillation Dataset
```bash
uv run python distillation/prepare_dataset.py --augment 40
```
Reads every verified passing episode (`outcome == "pass"`, `safety_violations == 0`, `schema_errors == 0`) from `traces/`, augments with MuJoCo-verified teacher episodes across all 5 skills, and writes `distillation/data/train.jsonl` and `distillation/data/val.jsonl`.

### 2. Validate Dataset (Dry Run)
```bash
uv run python distillation/train_lora.py --dry-run
```

### 3. Train 4-Bit QLoRA Adapter (Local RTX 4060 8 GB or Free Google Colab T4)
```bash
# Install optional PyTorch + PEFT + TRL training stack
uv pip install torch transformers peft trl datasets bitsandbytes accelerate

# Fine-tune Qwen2.5-3B-Instruct (~4.5 GB VRAM, ~3-5 min)
uv run python distillation/train_lora.py --epochs 3 --output-dir adapters/robotics_slm_lora
```

### 4. Register & Benchmark Your Distilled Model in Ollama
```bash
uv run python distillation/export_ollama.py
ollama create robotics-qwen-lora -f distillation/Modelfile
OLLAMA_MODEL=robotics-qwen-lora uv run python evals/run_evals.py --provider ollama
```

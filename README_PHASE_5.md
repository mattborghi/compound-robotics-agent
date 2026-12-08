# Phase 5 — State-Aware Semantic Cache & 4 Distinct SO-ARM100 Skill LoRAs

This branch completes the **Compound Robotics Agent** stack by adding two high-leverage production optimizations on top of the 6-DOF **SO-ARM100** Multi-LoRA system:

1. **State-Aware Semantic Cache ([src/semantic_cache.py](src/semantic_cache.py)):**
   - **Zero-VRAM (<1 ms) Lookup:** Matches paraphrased goals via canonical entity matching + n-gram cosine similarity, **gated on quantized workspace state (`sim_version="so100-v1"`, 2 cm object grid, zones, holding/folded/broken)** so stale trajectories never replay when objects move.
   - **Outcome-Gated Admission:** Failed, unsafe, or schema-error runs are **never cached**—only verified passing episodes (`safety_violations == 0`, `schema_errors == 0`, `verify_fn == PASS`) enter the cache.
   - **Self-Healing Eviction:** Every replayed step still passes through [src/guardrails.py](src/guardrails.py); if any replay hits a guardrail block, unexpected slip, or verification failure, replay aborts, the entry is evicted, and the live state hands off seamlessly to the **Hybrid Router**.

2. **4 Distinct SO-ARM100 Per-Skill LoRA Adapters ([distillation/prepare_skill_datasets.py](distillation/prepare_skill_datasets.py), [distillation/train_skill_loras.py](distillation/train_skill_loras.py)):**
   - Trained 4 separate ~58 MB 4-bit QLoRA adapters on `Qwen/Qwen2.5-3B-Instruct` using real 6-DOF SO-ARM100 MuJoCo-verified trajectories:
     - `adapters/skill_pick_place/`
     - `adapters/skill_fragile_safety/`
     - `adapters/skill_cloth_fold/`
     - `adapters/skill_fault_recovery/`
   - Hot-swapped per turn on a single shared 4-bit base model (~2.5 GB VRAM) via [serving/multi_lora_server.py](serving/multi_lora_server.py) or production [serving/docker-compose.vllm.yml](serving/docker-compose.vllm.yml).

## Quick Start

```bash
# 1. Start the Multi-LoRA server hosting all 4 distinct skill adapters (~2.5 GB VRAM)
uv run python serving/multi_lora_server.py

# 2. Run Cold Cache vs Warm Cache Golden Evals on 6-DOF SO-ARM100
rm -f traces/semantic_cache.jsonl
uv run python evals/run_evals.py --provider multilora  # Cold (populates verified cache)
uv run python evals/run_evals.py --provider multilora  # Warm (<1ms cache hits + live slip recovery)

# 3. Launch 3D MuJoCo Studio (toggle "Semantic cache" ON/OFF next to Run Task)
uv run python web_app.py
```

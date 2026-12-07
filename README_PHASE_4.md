# Phase 4 — Multi-LoRA Serving (Full Independence at Scale)

Instead of provisioning separate GPU instances for every specialized robot skill—or paying per-token cloud monopoly rents—**Multi-LoRA Serving** keeps **one frozen open-weight base model** in GPU VRAM and dynamically applies lightweight (~58 MB) skill-specific LoRA adapters **per request** (`model="skill_fragile_safety"`, `model="skill_cloth_fold"`, `model="skill_fault_recovery"`, `model="skill_pick_place"`).

```mermaid
flowchart LR
    R["Hybrid Decision Router\n(src/router.py)"] -- "model: skill_pick_place" --> V["vLLM / PEFT Multi-LoRA Server\n(1 Shared Base Model in VRAM)"]
    R -- "model: skill_fragile_safety" --> V
    R -- "model: skill_cloth_fold" --> V
    R -- "model: skill_fault_recovery" --> V
    R -- "Escalation / Edge Cases (<10%)" --> C["Cloud Frontier Fallback\n(Gemini)"]
```

## What Changed vs. Phase 3
1. **Production vLLM Multi-LoRA Config ([serving/docker-compose.vllm.yml](serving/docker-compose.vllm.yml)):** Ready-to-deploy Docker Compose running `vllm/vllm-openai:latest` with `--enable-lora`, `--max-loras 8`, and `--lora-modules` mapping each robot skill adapter.
2. **Local RTX 4060 Multi-LoRA Server ([serving/multi_lora_server.py](serving/multi_lora_server.py)):** Zero-Docker local equivalent using `PeftModel.set_adapter(...)` on a single 4-bit `Qwen/Qwen2.5-3B-Instruct` (~2.3 GB VRAM) exposing the exact same OpenAI Multi-LoRA API on `http://127.0.0.1:8001/v1`.
3. **Dynamic Per-Skill Adapter Routing ([src/router.py](src/router.py) & [src/agent.py](src/agent.py)):** `HybridDecisionRouter.select_skill_adapter()` picks the specialist LoRA adapter for every turn, while retaining Deterministic Safety Guardrails and automatic Cloud escalation if a skill stalls or fails.

## Quick Start

### Option A — Local RTX 4060 Multi-LoRA Server (No Docker)
```bash
# Terminal 1: start the shared-base Multi-LoRA server (~2.3 GB VRAM)
uv run python serving/multi_lora_server.py

# Terminal 2: run the Hybrid Multi-LoRA agent (per-skill LoRA + Cloud fallback)
uv run python main.py --provider multilora --scenario slip_recovery
uv run python evals/run_evals.py --provider multilora
```

### Option B — Production vLLM Multi-LoRA (Docker + NVIDIA GPU)
```bash
docker compose -f serving/docker-compose.vllm.yml up
uv run python evals/run_evals.py --provider multilora
```

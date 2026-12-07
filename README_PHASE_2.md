# Phase 2 — Hybrid Decision Router, Deterministic Guardrails & Local SLM Cascade

This branch turns the decoupled Phase 1 gateway into a true **Compound AI System**:
a **<1ms zero-VRAM Hybrid Router** keeps routine manipulation steps on your local `ollama/qwen2.5:7b` (\$0.00 API cost), while **Deterministic Safety & Schema Guardrails** intercept unsafe actions *before* they touch the robot and automatically escalate to **Cloud Gemini** only when System-2 reasoning or fault recovery is needed.

## What Changed vs. Phase 1
1. **Deterministic Safety & Schema Validator ([src/guardrails.py](src/guardrails.py)):** Validates every local SLM tool call in <0.5ms before execution—blocking unsafe grip force (`> 0.40`) on fragile objects, weak grips (`< 0.20`), out-of-bounds moves, invalid schemas, and violated preconditions.
2. **Hybrid Decision Router ([src/router.py](src/router.py)):** Combines an upfront goal-complexity scorer (`RouteLLM`-inspired threshold) with an SLM-First escalation cascade (`FrugalGPT`-inspired) on guardrail blocks, grasp slips, tool errors, or long-horizon stalls.
3. **Hybrid Compound Agent ([src/agent.py](src/agent.py)):** Tracks `local_calls` vs. `cloud_calls`, `guardrail_blocks`, `escalations`, and exact cloud-only token cost per task.
4. **3D MuJoCo Studio Upgrade ([web_app.py](web_app.py)):** Adds **`Hybrid Router · Auto (SLM + Cloud)`** right next to **Run Task** and displays the per-turn routing decision (`LOCAL` vs `CLOUD` + reason) live in the execution trace.

## Quick Start

```bash
# Compare Cloud-only vs Local-only vs Hybrid Router side-by-side
uv run python evals/run_evals.py --compare gemini ollama hybrid

# Run a single scenario with Hybrid Router
uv run python main.py --provider hybrid --scenario slip_recovery

# Launch the 3D MuJoCo Studio (select "Hybrid Router · Auto" next to Run Task)
uv run python web_app.py
```

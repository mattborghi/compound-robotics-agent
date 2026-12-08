# Compound Robotics Agent: Breaking the Giant-Agent Monopoly

> **Can a business—or a robotic system—escape single-vendor AI lock-in and runaway agentic token costs by combining a lightweight decision/routing layer, local Small Language Models (SLMs), and offline distillation?**

This repository is a hands-on, branch-by-branch engineering lab exploring how to evolve a **6-DOF SO-ARM100 Robotic Manipulation Agent** (running in real MuJoCo physics with Damped Least-Squares Jacobian Inverse Kinematics) from a monolithic cloud LLM prototype (Phase 0) into a fast, low-cost, vendor-independent **Compound AI System** powered by local SLMs (`qwen2.5:7b` via Ollama), offline QLoRA distillation, and Multi-LoRA serving.

![Compound Robotics Agent — Interactive 3D MuJoCo Studio (SO-ARM100)](docs/mujoco_studio_preview.png)

*Interactive 3D MuJoCo Physics Studio (`uv run python web_app.py`): orbit/zoom the live 6-DOF SO-ARM100 articulated manipulator (`trs_so_arm100`, Apache-2.0), switch live between Cloud Gemini, Local Ollama, Hybrid Router, and Multi-LoRA, and watch real-time token multiplication, latency, and estimated cost.*

---

## Why Robotics?

Even when cloud LLM APIs are cheap, **robotics exposes every flaw of monolithic cloud agents**:
- **Token multiplication:** One manipulation goal (*"Sort the blocks, place the glass cup safely, and fold the cloth"*) triggers 10–30 sequential perception, motion, and verification tool calls.
- **Latency & edge constraints:** Waiting 1–3 seconds per step for a cloud frontier model breaks real-time manipulation loops and fails offline.
- **Natural System 2 / System 1 split:** High-level planning and fault recovery need frontier reasoning (*System 2*, called rarely), while routine motion primitives (`move_to`, `grasp`, `place`, `fold_cloth`) are bounded, structured tasks ideal for a local SLM (*System 1*, called frequently).

```mermaid
flowchart TD
    G["Natural-Language Robot Goal"] --> R["Decision Model / Router\n(Fast Classifier)"]
    R -- "Routine Motion Primitive\n(70%-90% of steps)" --> SLM["Local SLM (qwen2.5:7b via Ollama)\n+ Strict JSON Schema Decoding"]
    R -- "Complex Planning / Fault Recovery" --> BIG["Cloud Frontier Model\n(Planner / Fallback)"]
    BIG --> SUB["Sub-task Plan"]
    SUB --> SLM
    SLM --> VAL{"Deterministic Safety & Schema Validator"}
    VAL -- "Valid" --> SIM["Tabletop Robot Simulator\n(move_to, grasp, place, fold_cloth, recover)"]
    VAL -- "Unsafe / Invalid" --> BIG
    SIM -. "Verified Execution Traces" .-> DIST["Offline LoRA Distillation"]
```

---

## Repository Structure (One Branch per Phase)

Each phase lives on its own branch so you can check out any stage, run the exact same 5 robotics benchmark scenarios, and run `git diff` between phases to see the exact architectural changes.

| Phase | Branch | Core Architecture | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0** | `phase-0-monolithic-baseline` | Tabletop robot simulator + single cloud LLM (`google-genai` SDK) + baseline latency/cost telemetry | Done |
| **Phase 1** | `phase-1-gateway-and-evals` | Decoupled OpenAI-compatible gateway + structured trace logging + automated golden eval suite | Done |
| **Phase 2** | `phase-2-router-and-local-slm` | Lightweight router + local `qwen2.5:7b` (Ollama) with deterministic safety guardrails + cloud escalation fallback | Done |
| **Phase 3** | `phase-3-lora-distillation` | Offline distillation of logged frontier traces into a task-specific LoRA adapter | Done |
| **Phase 4** | `phase-4-multi-lora-serving` | Multi-LoRA serving (`vLLM` + local PEFT hot-swap server) hosting 4 specialist robot skill adapters on one GPU | Done |
| **Phase 5** | `phase-5-semantic-cache-and-skill-loras` | State-aware semantic cache (outcome-gated + self-healing) + 4 distinct SO-ARM100 per-skill LoRA adapters | Done |

---

## Live Benchmark Comparison (5 Robotics Scenarios)

*Updated after completing each phase on the exact same 5 manipulation scenarios (`sort_single_block`, `fragile_cup_transfer`, `multi_object_cleanup`, `cloth_fold_workflow`, `slip_recovery`):*

| Phase / Branch | Task Success Rate | Safety Violations | Avg Latency / Task | Cloud Tokens / Task | Est. Cost / 1k Tasks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `phase-0-monolithic-baseline` (`gemini-3.5-flash-lite`) | 5/5 (100%) | 0 | 6.94s *(8.8 calls)* | 11,095 in / 200 out | $1.19 |
| `phase-1-gateway-and-evals` (`ollama/qwen2.5:7b` local) | 5/5 (100%) | 0 | 4.5s–8.7s warm *(8.4 calls)* | 0 cloud *(13,737 local)* | $0.00 |
| `phase-2-router-and-local-slm` (`hybrid` 63%–100% local) | 5/5 (100%) | 0 | 4.4s–6.96s p50 *(6L/1C on slip)* | 4,482 in / 95 out *(-60%)* | $0.49 *(-59%)* |
| `phase-3-lora-distillation` (`Qwen2.5-3B` + 58 MB LoRA, 2.3 GB VRAM) | 3/5 (60%)* | 0 | 12.5s–36.3s *(5–12 calls)* | 0 cloud *(100% local)* | $0.00 |
| `phase-4-multi-lora-serving` (`multilora` 4 adapters + Cloud fallback) | PASS *(verified on `slip_recovery`)* | 0 | 19.1s *(6L/1C, 86% local)* | 1,508 in / 32 out *(-86%)* | $0.16 *(-87%)* |
| `phase-5-semantic-cache-and-skill-loras` *(Cold: 4 distinct SO-100 LoRAs)* | **5/5 (100%)** | 0 | 15.49s p50 *(92% local, 33L/3C)* | 1,016 in / 14 out *(-91%)* | **$0.11 (-91%)** |
| `phase-5-semantic-cache-and-skill-loras` *(Warm: Semantic Cache + LoRAs)* | **5/5 (100%)** | 0 | **0.00s p50** *(80% cache hit)* | **308 in / 6 out (-97%)** | **$0.03 (-97.5%)** |

---

## Prerequisites

- **Python 3.11+** & [`uv`](https://docs.astral.sh/uv/)
- **Google AI Studio API Key** (free tier) for the cloud frontier baseline & planner
- **[Ollama](https://ollama.com/)** with `qwen2.5:7b` (used starting in Phase 2; runs comfortably on an 8 GB VRAM GPU)

---

## Foundational Papers & Reading

- **Compound AI Systems:** [The Shift from Models to Compound AI Systems](https://bair.berkeley.edu/blog/2024/02/18/compound-ai-systems/) (BAIR Blog)
- **SLMs for Agents:** [Small Language Models are the Future of Agentic AI](https://arxiv.org/abs/2506.02153) (Belcak et al., NVIDIA Research)
- **Dynamic Routing:** [RouteLLM: Learning to Route LLMs with Preference Data](https://arxiv.org/abs/2406.18665) (Ong et al., LMSYS / UC Berkeley)
- **LLM Cascades:** [FrugalGPT: How to Use LLMs While Reducing Cost and Improving Performance](https://arxiv.org/abs/2305.05176) (Chen, Zaharia, Zou — Stanford)
- **Constrained Decoding:** [XGrammar: Flexible and Efficient Structured Generation Engine](https://arxiv.org/abs/2411.15100) (Dong et al.)
- **Multi-LoRA Serving:** [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285) (Sheng et al., UC Berkeley)
- **Agent Engineering & Evals:** [Building Effective Agents](https://www.anthropic.com/engineering/building-effective-agents) (Anthropic) & [Your AI Product Needs Evals](https://hamel.dev/blog/posts/evals/) (Hamel Husain)

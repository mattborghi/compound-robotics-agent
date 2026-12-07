# Phase 1 — Vendor-Agnostic Gateway, Distillation Traces & Golden Evals

This branch breaks single-vendor SDK lock-in and builds the evaluation + trace infrastructure needed before introducing dynamic routing (Phase 2) and LoRA distillation (Phase 3).

## What Changed vs. Phase 0
1. **Zero Vendor Lock-In ([src/gateway.py](src/gateway.py)):** Replaced direct `google-genai` SDK coupling with a unified OpenAI-compatible `AIGateway`. Switching between **Google Gemini Cloud**, **Local Ollama (`qwen2.5:7b`)**, Groq, OpenRouter, or vLLM is a single flag or `.env` change—zero application code edits.
2. **Distillation-Ready Trace Logging ([src/trace_logger.py](src/trace_logger.py)):** Every episode logs structured metrics (`schema_errors`, `safety_violations`, latency, cost) plus the full OpenAI chat trajectory tagged `outcome: "pass" | "fail"` to `traces/phase1_traces.jsonl`.
3. **Automated Golden Evaluation Suite ([evals/run_evals.py](evals/run_evals.py)):** Benchmarks any provider—or compares multiple providers head-to-head—on the exact same 5 real-physics MuJoCo scenarios.
4. **Live Provider Switcher in 3D MuJoCo Studio ([web_app.py](web_app.py)):** Flip between **Cloud Gemini** and **Local `ollama/qwen2.5:7b`** directly in the browser header and compare latency, tokens, and accuracy live.

## Quick Start

```bash
uv sync

# Run the Golden Eval Suite on local Ollama (qwen2.5:7b, $0.00 API cost)
uv run python evals/run_evals.py --provider ollama

# Compare Cloud Gemini vs Local Ollama head-to-head
uv run python evals/run_evals.py --compare gemini ollama

# Or launch the Interactive 3D MuJoCo Studio with live provider switching
uv run python web_app.py
```

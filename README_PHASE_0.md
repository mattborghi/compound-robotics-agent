# Phase 0 — Monolithic Cloud Baseline

This branch establishes the **before** picture: a working tabletop robotic manipulation agent coupled directly to a single cloud LLM (`google-genai`).

## Quick Start

1. Add your free Google AI Studio API key to `.env`:
   ```bash
   # .env (already created & gitignored)
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```
2. Install dependencies with `uv`:
   ```bash
   uv sync
   ```
3. Run a single scenario or the full 5-scenario benchmark:
   ```bash
   uv run python main.py --scenario sort_single_block
   uv run python main.py --benchmark
   ```
4. Or try a custom goal from the CLI:
   ```bash
   uv run python main.py --goal "Put the glass cup in the safe zone without breaking it"
   ```
5. Launch the **Interactive 3D MuJoCo Web UI**:
   ```bash
   uv run python web_app.py
   ```
   Open `http://127.0.0.1:8000` to orbit/zoom the MuJoCo 3D tabletop scene, click suggested benchmark or custom prompts, or type any custom goal while watching live token/latency telemetry and animated robot execution.

## What to Observe in Phase 0
- **Agentic Token Multiplication:** Notice how even a simple block-sorting task triggers 4–6 sequential cloud round-trips, resending the full conversation history on every turn.
- **Latency Accumulation:** Each manipulation step waits on cloud network round-trip time instead of running in milliseconds locally.
- **Vendor Lock-In:** `src/agent.py` is tightly coupled to `google.genai.Client` and Google-specific function-calling schemas—which we will decouple in **Phase 1**.

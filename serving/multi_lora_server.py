"""Phase 4: Local Multi-LoRA OpenAI-Compatible Server (RTX 4060 / 8 GB VRAM).

Mirrors vLLM's Multi-LoRA OpenAI API contract (`model="<adapter_name>"`) on a
single 4-bit quantized base model (`Qwen/Qwen2.5-3B-Instruct`, ~2.3 GB VRAM)
by hot-swapping multiple named PEFT LoRA adapters in memory (`set_adapter`)
per incoming request — zero Docker required.

Usage:
    uv run python serving/multi_lora_server.py
    uv run python evals/run_evals.py --provider multilora
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import uvicorn
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from distillation.serve_lora import parse_qwen_tool_calls

DEFAULT_SKILL_ADAPTERS = [
    "skill_pick_place",
    "skill_fragile_safety",
    "skill_cloth_fold",
    "skill_fault_recovery",
]


class ChatRequest(BaseModel):
    model: str = "skill_pick_place"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float = 0.0
    max_tokens: int = 300


def build_multilora_app(
    base_model: str,
    adapter_map: dict[str, Path],
) -> FastAPI:
    app = FastAPI(title="Compound Robotics — Multi-LoRA Inference Server")
    infer_lock = threading.Lock()

    print(f"Loading shared 4-bit base model: {base_model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    loaded_adapters: list[str] = []
    peft_model: Any = base
    for idx, (adapter_name, path) in enumerate(adapter_map.items()):
        if not path.exists():
            continue
        if idx == 0:
            peft_model = PeftModel.from_pretrained(base, str(path), adapter_name=adapter_name)
        else:
            peft_model.load_adapter(str(path), adapter_name=adapter_name)
        loaded_adapters.append(adapter_name)
        print(f"  Loaded LoRA adapter '{adapter_name}' <- {path}")

    peft_model.eval()
    print(f"Multi-LoRA server ready with {len(loaded_adapters)} hot-swappable adapters!")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "base_model": base_model,
            "loaded_adapters": loaded_adapters,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {"id": name, "object": "model", "owned_by": "local-multilora"}
                for name in loaded_adapters
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest) -> dict[str, Any]:
        norm_msgs: list[dict[str, Any]] = []
        for m in req.messages:
            m_copy = dict(m)
            if m_copy.get("tool_calls"):
                norm_tcs = []
                for tc in m_copy["tool_calls"]:
                    fn = dict(tc.get("function", {}))
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except json.JSONDecodeError:
                            pass
                    norm_tcs.append({"type": "function", "function": fn})
                m_copy["tool_calls"] = norm_tcs
            norm_msgs.append(m_copy)

        prompt_text = tokenizer.apply_chat_template(
            norm_msgs,
            tools=req.tools,
            tokenize=False,
            add_generation_prompt=True,
        )

        with infer_lock:
            active_adapter = req.model
            if loaded_adapters:
                if active_adapter not in loaded_adapters:
                    active_adapter = loaded_adapters[0]
                peft_model.set_adapter(active_adapter)

            inputs = tokenizer(prompt_text, return_tensors="pt").to(peft_model.device)
            in_len = int(inputs["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": min(req.max_tokens or 300, 512),
                "do_sample": req.temperature > 0.0,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if req.temperature > 0.0:
                gen_kwargs["temperature"] = req.temperature

            with torch.no_grad():
                output_ids = peft_model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][in_len:]
        out_len = int(new_tokens.shape[0])
        decoded = tokenizer.decode(new_tokens, skip_special_tokens=True)
        content, tool_calls = parse_qwen_tool_calls(decoded)

        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": active_adapter,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": in_len,
                "completion_tokens": out_len,
                "total_tokens": in_len + out_len,
            },
        }

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Multi-LoRA OpenAI-compatible inference server")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--default-adapter", type=Path, default=Path("adapters/robotics_slm_lora"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    # Map each robotics skill adapter name (supports distinct trained adapters per skill
    # or defaults to your distilled robotics_slm_lora adapter for local testing).
    adapter_map: dict[str, Path] = {}
    for skill in DEFAULT_SKILL_ADAPTERS:
        dedicated = Path("adapters") / skill
        adapter_map[skill] = dedicated if dedicated.exists() else args.default_adapter

    app = build_multilora_app(args.base_model, adapter_map)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

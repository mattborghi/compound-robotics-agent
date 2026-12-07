"""Phase 3: Lightweight OpenAI-Compatible Local LoRA Inference Server.

Serves `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4, ~2.3 GB VRAM on RTX 4060) with
your distilled 58 MB PEFT LoRA adapter (`adapters/robotics_slm_lora`) on
`http://127.0.0.1:8001/v1` — 100% compatible with `src/gateway.py`,
`evals/run_evals.py`, `main.py`, and `web_app.py`.

Usage:
    uv run python distillation/serve_lora.py
    LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_MODEL=robotics-qwen-lora \
        uv run python evals/run_evals.py --provider custom
"""

from __future__ import annotations

import argparse
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class ChatRequest(BaseModel):
    model: str = "robotics-qwen-lora"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float = 0.0
    max_tokens: int = 300


def _try_parse_json_obj(raw: str) -> dict[str, Any] | None:
    """Parse JSON tool-call payload, tolerating minor trailing-brace imbalance from 3B SLMs."""
    for candidate in (raw, raw + "}", raw.replace("}}}", "}}")):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Regex fallback for {"name": "...", "arguments": "{...}"}
    m_name = re.search(r'"name"\s*:\s*"([^"]+)"', raw)
    m_args = re.search(r'"arguments"\s*:\s*(\{.*\}|".*")', raw, re.DOTALL)
    if m_name and m_args:
        arg_raw = m_args.group(1).strip()
        if arg_raw.startswith('"') and arg_raw.endswith('"'):
            try:
                arg_raw = json.loads(arg_raw)
            except json.JSONDecodeError:
                arg_raw = arg_raw[1:-1].replace('\\"', '"')
        if isinstance(arg_raw, str):
            # Balance braces if off by 1
            opens, closes = arg_raw.count("{"), arg_raw.count("}")
            if closes > opens:
                arg_raw = arg_raw[: -(closes - opens)]
            elif opens > closes:
                arg_raw = arg_raw + ("}" * (opens - closes))
            try:
                return {"name": m_name.group(1), "arguments": json.loads(arg_raw)}
            except json.JSONDecodeError:
                return None
    return None


def parse_qwen_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for match in TOOL_CALL_RE.finditer(text):
        raw = match.group(1).strip()
        obj = _try_parse_json_obj(raw)
        if obj is None:
            continue
        name = obj.get("name", "")
        args = obj.get("arguments", {})
        if isinstance(args, str):
            parsed_args = _try_parse_json_obj(args)
            args_str = json.dumps(parsed_args) if parsed_args is not None else args
        else:
            args_str = json.dumps(args)
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }
        )
    clean_text = TOOL_CALL_RE.sub("", text).strip()
    return clean_text, calls


def build_app(base_model: str, adapter_path: Path | None) -> FastAPI:
    app = FastAPI(title="Distilled Robotics LoRA OpenAI-Compatible Server")

    print(f"Loading {base_model} in 4-bit NF4 on CUDA...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_path and adapter_path.exists():
        print(f"Attaching distilled LoRA adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    print("Distilled LoRA server ready!")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "base_model": base_model, "adapter": str(adapter_path)}

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatRequest) -> dict[str, Any]:
        # Normalize OpenAI tool_calls arguments to dicts for Qwen2.5's chat template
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
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        in_len = int(inputs["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": min(req.max_tokens or 300, 512),
            "do_sample": req.temperature > 0.0,
            "pad_token_id": tokenizer.eos_token_id,
        }
        if req.temperature > 0.0:
            gen_kwargs["temperature"] = req.temperature

        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)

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
            "model": req.model,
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
    parser = argparse.ArgumentParser(description="OpenAI-compatible server for distilled LoRA SLM")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=Path("adapters/robotics_slm_lora"))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    app = build_app(args.base_model, args.adapter_path)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

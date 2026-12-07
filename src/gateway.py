"""Phase 1: Vendor-Agnostic OpenAI-Compatible AI Gateway.

Decouples the robotics agent from any single proprietary SDK (`google-genai`,
`anthropic`, etc.). Swapping between Google Gemini Cloud, local Ollama
(`qwen2.5:7b` on RTX 4060), Groq, OpenRouter, or vLLM is a single config change.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from openai import DefaultHttpxClient, OpenAI, RateLimitError

# Published list pricing per 1M tokens (USD) for unit-economics comparison.
# Local Ollama / self-hosted models have $0.00 marginal API cost.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 1.20),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "qwen2.5:7b": (0.0, 0.0),
    "qwen2.5-16k:latest": (0.0, 0.0),
}


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    label: str
    base_url: str
    api_key: str
    model: str
    is_local: bool = False


def get_provider_config(
    provider: str | None = None,
    model: str | None = None,
) -> ProviderConfig:
    """Resolve provider preset from arguments or environment variables."""
    prov = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()

    if prov == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1").strip()
        mdl = (model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")).strip()
        return ProviderConfig(
            provider="ollama",
            label=f"Local Ollama ({mdl})",
            base_url=base_url,
            api_key="ollama",
            model=mdl,
            is_local=True,
        )

    if prov == "multilora":
        base_url = os.getenv("MULTILORA_BASE_URL", "http://127.0.0.1:8001/v1").strip()
        mdl = (model or "skill_pick_place").strip()
        return ProviderConfig(
            provider="multilora",
            label=f"Multi-LoRA ({mdl})",
            base_url=base_url,
            api_key=os.getenv("MULTILORA_API_KEY", "local-multilora"),
            model=mdl,
            is_local=True,
        )

    if prov == "custom":
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        api_key = os.getenv("LLM_API_KEY", "").strip() or "none"
        mdl = (model or os.getenv("LLM_MODEL", "")).strip()
        if not base_url or not mdl:
            raise ValueError("Custom provider requires LLM_BASE_URL and LLM_MODEL in .env")
        is_local = any(h in base_url for h in ("127.0.0.1", "localhost", "0.0.0.0"))
        return ProviderConfig(
            provider="custom",
            label=f"Custom ({mdl})",
            base_url=base_url,
            api_key=api_key,
            model=mdl,
            is_local=is_local,
        )

    # Default: Google Gemini via its official OpenAI-compatible endpoint
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is missing. Add your Google AI Studio key to .env")
    mdl = (model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")).strip()
    return ProviderConfig(
        provider="gemini",
        label=f"Cloud Gemini ({mdl})",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        api_key=api_key,
        model=mdl,
        is_local=False,
    )


def list_available_providers() -> list[dict[str, Any]]:
    """Return provider options for the CLI and 3D Web UI switcher."""
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b").strip()
    return [
        {
            "id": "hybrid",
            "label": f"Hybrid Router · Auto ({ollama_model} + {gemini_model})",
            "model": f"router({ollama_model}->{gemini_model})",
            "is_local": True,
        },
        {
            "id": "multilora",
            "label": f"Multi-LoRA · Per-Skill Adapters + {gemini_model}",
            "model": f"multilora->{gemini_model}",
            "is_local": True,
        },
        {
            "id": "ollama",
            "label": f"Local · ollama/{ollama_model}",
            "model": ollama_model,
            "is_local": True,
        },
        {
            "id": "gemini",
            "label": f"Cloud · {gemini_model}",
            "model": gemini_model,
            "is_local": False,
        },
    ]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int, is_local: bool = False) -> float:
    if is_local:
        return 0.0
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.30, 1.20))
    return (input_tokens / 1_000_000) * in_price + (output_tokens / 1_000_000) * out_price


@dataclass
class ParsedToolCall:
    id: str
    name: str
    args: dict[str, Any]
    raw_arguments: str
    parse_error: str | None = None


@dataclass
class GatewayResponse:
    content: str
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    raw_assistant_message: dict[str, Any] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    provider: str = ""
    model: str = ""
    is_local: bool = False


class AIGateway:
    """Unified OpenAI-compatible inference gateway with 429 retry backoff."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        req_timeout = 25.0 if config.is_local else 90.0
        http_client = DefaultHttpxClient(trust_env=False, timeout=req_timeout) if config.is_local else None
        self.client = OpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=req_timeout,
            max_retries=0 if config.is_local else 2,
            http_client=http_client,
        )

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        max_retries: int = 5,
        model_override: str | None = None,
    ) -> GatewayResponse:
        active_model = model_override or self.config.model
        kwargs: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
        }
        if self.config.is_local:
            # Prevent local SLM infinite repetition loops; robot tool calls need <150 tokens
            kwargs["max_tokens"] = 300

        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.chat.completions.create(**kwargs)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return self._parse_response(resp, elapsed_ms, active_model=active_model)
            except RateLimitError as exc:
                if attempt < max_retries - 1:
                    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
                    wait_s = float(match.group(1)) + 2.0 if match else 30.0
                    print(
                        f"  [gateway 429] Waiting {wait_s:.1f}s before retry "
                        f"(attempt {attempt + 1}/{max_retries})...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                raise
        raise RuntimeError("Exceeded max retries in AIGateway.chat_with_tools")

    def _parse_response(
        self, resp: Any, elapsed_ms: float, active_model: str | None = None
    ) -> GatewayResponse:
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content or ""

        usage = resp.usage
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        parsed_calls: list[ParsedToolCall] = []
        raw_tc_dicts: list[dict[str, Any]] = []

        for idx, tc in enumerate(msg.tool_calls or []):
            tc_id = tc.id or f"call_{idx}"
            fn_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            parse_err: str | None = None
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    parse_err = f"Expected JSON object for args, got {type(args).__name__}"
                    args = {}
            except json.JSONDecodeError as exc:
                parse_err = f"Invalid JSON arguments: {exc}"
                args = {}

            parsed_calls.append(
                ParsedToolCall(
                    id=tc_id,
                    name=fn_name,
                    args=args,
                    raw_arguments=raw_args,
                    parse_error=parse_err,
                )
            )
            raw_tc_dicts.append(
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn_name, "arguments": raw_args},
                }
            )

        # Preserve provider-specific extensions (e.g. Gemini 3.x `extra_content.google.thought_signature`)
        # when replaying assistant messages back to the API.
        dumped = msg.model_dump(exclude_none=True)
        raw_msg: dict[str, Any] = {"role": "assistant"}
        if dumped.get("content"):
            raw_msg["content"] = dumped["content"]
        elif not dumped.get("tool_calls"):
            raw_msg["content"] = ""
        if dumped.get("tool_calls"):
            raw_msg["tool_calls"] = dumped["tool_calls"]
        elif raw_tc_dicts:
            raw_msg["tool_calls"] = raw_tc_dicts

        return GatewayResponse(
            content=content,
            tool_calls=parsed_calls,
            raw_assistant_message=raw_msg,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=elapsed_ms,
            provider=self.config.provider,
            model=active_model or self.config.model,
            is_local=self.config.is_local,
        )

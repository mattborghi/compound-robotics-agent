"""Phase 3: Merge Distilled LoRA Adapter & Export to Ollama (Q4_K_M Safetensors Import).

Modern Ollama removed the legacy `ADAPTER` directive in Modelfiles. To serve a
PEFT LoRA locally in Ollama, we merge the 58 MB LoRA weights into the base
`Qwen/Qwen2.5-3B-Instruct` model (`merge_and_unload`) and let `ollama create -q q4_K_M`
quantize and register it with Qwen2.5's native tool-calling template.

(To serve many unmerged LoRA adapters dynamically on one shared base model,
see Phase 4: `phase-4-multi-lora-serving` with vLLM `enable_lora=True`.)

Usage:
    uv run python distillation/export_ollama.py --merge
    ollama create robotics-qwen-lora -f distillation/Modelfile -q q4_K_M
    OLLAMA_MODEL=robotics-qwen-lora uv run python evals/run_evals.py --provider ollama
"""

from __future__ import annotations

import argparse
from pathlib import Path

QWEN25_TOOL_TEMPLATE = r'''{{- if .Messages }}
{{- if or .System .Tools }}<|im_start|>system
{{- if .System }}
{{ .System }}
{{- end }}
{{- if .Tools }}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{{- range .Tools }}
{"type": "function", "function": {{ .Function }}}
{{- end }}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{{- end }}<|im_end|>
{{ end }}
{{- range $i, $_ := .Messages }}
{{- $last := eq (len (slice $.Messages $i)) 1 -}}
{{- if eq .Role "user" }}<|im_start|>user
{{ .Content }}<|im_end|>
{{ else if eq .Role "assistant" }}<|im_start|>assistant
{{ if .Content }}{{ .Content }}
{{- else if .ToolCalls }}<tool_call>
{{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
{{ end }}</tool_call>
{{- end }}{{ if not $last }}<|im_end|>
{{ end }}
{{- else if eq .Role "tool" }}<|im_start|>user
<tool_response>
{{ .Content }}
</tool_response><|im_end|>
{{ end }}
{{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
{{ end }}
{{- end }}
{{- else }}
{{- if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
{{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}'''


def merge_lora(base_model: str, adapter_path: Path, merged_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading base model {base_model} on CPU (fp16) for LoRA merge...")
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    print(f"Attaching & merging LoRA adapter from {adapter_path}...")
    peft_model = PeftModel.from_pretrained(model, str(adapter_path))
    merged = peft_model.merge_and_unload()

    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"Saved merged Safetensors model to {merged_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge LoRA & generate Ollama Modelfile")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--adapter-path", type=Path, default=Path("adapters/robotics_slm_lora"))
    parser.add_argument("--merged-dir", type=Path, default=Path("adapters/robotics_slm_merged"))
    parser.add_argument("--out", type=Path, default=Path("distillation/Modelfile"))
    parser.add_argument("--merge", action="store_true", help="Merge LoRA weights into base model")
    args = parser.parse_args()

    if args.merge:
        merge_lora(args.base_model, args.adapter_path, args.merged_dir)

    modelfile = (
        f"FROM {args.merged_dir.resolve()}\n\n"
        f'TEMPLATE """{QWEN25_TOOL_TEMPLATE}"""\n\n'
        'PARAMETER stop "<|im_start|>"\n'
        'PARAMETER stop "<|im_end|>"\n'
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 4096\n"
        "PARAMETER num_predict 300\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(modelfile, encoding="utf-8")
    print(f"Wrote {args.out}")
    print("\nNext steps:")
    print(f"  1. ollama create robotics-qwen-lora -f {args.out} -q q4_K_M")
    print("  2. OLLAMA_MODEL=robotics-qwen-lora uv run python evals/run_evals.py --provider ollama")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

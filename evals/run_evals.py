"""Phase 1: Automated Golden Evaluation Suite.

Runs the standardized 5 MuJoCo physics robotics scenarios against any configured
provider (`gemini`, `ollama`, `custom`) or compares multiple providers side-by-side
to objectively measure accuracy, safety violations, schema validity, latency, and cost.

Examples:
    uv run python evals/run_evals.py --provider ollama
    uv run python evals/run_evals.py --provider gemini
    uv run python evals/run_evals.py --compare gemini ollama
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python evals/run_evals.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent import EpisodeResult, GatewayRobotAgent
from src.scenarios import SCENARIOS

console = Console()


def evaluate_provider(
    provider: str,
    model: str | None = None,
    scenario_ids: list[str] | None = None,
) -> dict[str, Any]:
    agent = GatewayRobotAgent(provider=provider, model=model)
    ids = scenario_ids or list(SCENARIOS.keys())

    console.print(
        f"\n[bold cyan]Evaluating provider:[/bold cyan] {agent.provider} "
        f"([bold]{agent.model}[/bold] | {'LOCAL $0' if agent.is_local else 'CLOUD API'})"
    )

    results: list[EpisodeResult] = []
    for sid in ids:
        sc = SCENARIOS[sid]
        sim = sc.make_sim()
        console.print(f"  Running [cyan]{sc.id}[/cyan] ({sc.complexity})...", end=" ")
        try:
            res = agent.run(
                sim=sim,
                goal=sc.goal,
                scenario_id=sc.id,
                verify_fn=sc.verify,
            )
            results.append(res)
            status = "[green]PASS[/green]" if res.success else "[red]FAIL[/red]"
            console.print(
                f"{status} | {res.llm_calls} calls | {res.total_latency_ms / 1000:.2f}s | "
                f"schema_err={res.schema_errors} | viol={res.safety_violations}"
            )
        finally:
            sim.close()

    n = len(results)
    passed = sum(1 for r in results if r.success)
    total_violations = sum(r.safety_violations for r in results)
    total_tool_calls = sum(r.tool_calls_count for r in results)
    total_schema_errors = sum(r.schema_errors for r in results)
    schema_valid_pct = (
        100.0 * (total_tool_calls - total_schema_errors) / total_tool_calls
        if total_tool_calls > 0
        else 100.0
    )
    latencies_s = [r.total_latency_ms / 1000.0 for r in results]
    avg_latency_s = sum(latencies_s) / n if n else 0.0
    p50_latency_s = statistics.median(latencies_s) if n else 0.0
    avg_calls = sum(r.llm_calls for r in results) / n if n else 0.0
    avg_in = sum(r.total_input_tokens for r in results) / n if n else 0.0
    avg_out = sum(r.total_output_tokens for r in results) / n if n else 0.0
    avg_cost_1k = (sum(r.est_cost_usd for r in results) / n * 1000.0) if n else 0.0

    return {
        "provider": agent.provider,
        "model": agent.model,
        "is_local": agent.is_local,
        "passed": passed,
        "total": n,
        "pass_rate_pct": round(100.0 * passed / n, 1) if n else 0.0,
        "safety_violations": total_violations,
        "schema_valid_pct": round(schema_valid_pct, 1),
        "avg_llm_calls": round(avg_calls, 1),
        "avg_latency_s": round(avg_latency_s, 2),
        "p50_latency_s": round(p50_latency_s, 2),
        "avg_input_tokens": round(avg_in),
        "avg_output_tokens": round(avg_out),
        "est_cost_per_1k": round(avg_cost_1k, 2),
        "scenarios": [
            {
                "id": r.scenario_id,
                "success": r.success,
                "verify_detail": r.verify_detail,
                "llm_calls": r.llm_calls,
                "schema_errors": r.schema_errors,
                "safety_violations": r.safety_violations,
                "latency_s": round(r.total_latency_ms / 1000.0, 2),
                "input_tokens": r.total_input_tokens,
                "output_tokens": r.total_output_tokens,
            }
            for r in results
        ],
    }


def print_comparison_table(reports: list[dict[str, Any]]) -> None:
    table = Table(title="Phase 1 — Golden Evaluation Suite Comparison")
    table.add_column("Provider / Model", style="cyan")
    table.add_column("Pass Rate", justify="center")
    table.add_column("Violations", justify="right")
    table.add_column("Schema Valid", justify="right")
    table.add_column("Avg Calls", justify="right")
    table.add_column("Avg / p50 Lat", justify="right")
    table.add_column("Avg Tokens (In/Out)", justify="right")
    table.add_column("Est. $/1k Tasks", justify="right", style="magenta")

    for rep in reports:
        pass_color = "green" if rep["passed"] == rep["total"] else "yellow"
        table.add_row(
            f"{rep['provider']}/{rep['model']}",
            f"[{pass_color}]{rep['passed']}/{rep['total']} ({rep['pass_rate_pct']:.0f}%)[/{pass_color}]",
            str(rep["safety_violations"]),
            f"{rep['schema_valid_pct']:.1f}%",
            f"{rep['avg_llm_calls']:.1f}",
            f"{rep['avg_latency_s']:.2f}s / {rep['p50_latency_s']:.2f}s",
            f"{rep['avg_input_tokens']:,} / {rep['avg_output_tokens']:,}",
            f"${rep['est_cost_per_1k']:.2f}",
        )

    console.print()
    console.print(table)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Phase 1 Golden Evaluation Suite")
    parser.add_argument("--provider", type=str, default=None, help="Single provider: gemini | ollama | custom")
    parser.add_argument("--model", type=str, default=None, help="Optional model override")
    parser.add_argument(
        "--compare",
        nargs="+",
        default=None,
        help="Compare multiple providers side-by-side (e.g. --compare gemini ollama)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Optional subset of scenario IDs to run",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("traces/eval_report.json"),
        help="Where to write JSON evaluation report",
    )
    args = parser.parse_args()

    providers = args.compare if args.compare else [args.provider or "ollama"]
    reports = [
        evaluate_provider(prov, model=args.model if len(providers) == 1 else None, scenario_ids=args.scenarios)
        for prov in providers
    ]

    print_comparison_table(reports)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    console.print(
        Panel(
            f"Saved evaluation report to [bold]{args.output}[/bold]\n"
            f"Distillation-ready traces appended to [bold]traces/phase1_traces.jsonl[/bold]",
            border_style="green",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

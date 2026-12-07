"""CLI entrypoint for Phase 1: Vendor-Agnostic Gateway Robotics Agent."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent import EpisodeResult, StepMetric, create_agent
from src.robot_sim import TabletopRobotSim
from src.scenarios import SCENARIOS

console = Console()


def _print_step(step: StepMetric, final_text: str | None) -> None:
    badge = "[green]LOCAL[/green]" if step.is_local else "[magenta]CLOUD[/magenta]"
    reason_str = f" [dim]({step.route_reason})[/dim]" if step.route_reason else ""
    if step.tool_calls:
        for tc in step.tool_calls:
            status = tc["result"].get("status", "ok")
            color = "green" if status == "ok" else "yellow" if status == "slipped" else "red"
            console.print(
                f"  [dim]Turn {step.turn:02d}[/dim] {badge} [dim]({step.latency_ms:.0f}ms | "
                f"{step.input_tokens}in/{step.output_tokens}out)[/dim] "
                f"-> [bold cyan]{tc['name']}[/bold cyan]({tc['args']}) "
                f"[{color}]{status}[/{color}]{reason_str}"
            )
    elif final_text:
        console.print(
            f"  [dim]Turn {step.turn:02d}[/dim] {badge} [dim]({step.latency_ms:.0f}ms | "
            f"{step.input_tokens}in/{step.output_tokens}out)[/dim] "
            f"[bold green]DONE[/bold green]{reason_str}"
        )


def _print_summary_table(results: list[EpisodeResult], provider: str, model: str) -> None:
    table = Table(title=f"Phase 1 — Gateway Results ({provider}/{model})")
    table.add_column("Scenario", style="cyan")
    table.add_column("Pass", justify="center")
    table.add_column("LLM Calls", justify="right")
    table.add_column("Tool Calls", justify="right")
    table.add_column("Schema Err", justify="right")
    table.add_column("Violations", justify="right")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Tokens (In/Out)", justify="right")
    table.add_column("Est. $/1k Tasks", justify="right", style="magenta")

    for r in results:
        pass_str = (
            "[green]PASS[/green]"
            if r.success is True
            else "[red]FAIL[/red]"
            if r.success is False
            else "[dim]N/A[/dim]"
        )
        table.add_row(
            r.scenario_id,
            pass_str,
            str(r.llm_calls),
            str(r.tool_calls_count),
            str(r.schema_errors),
            str(r.safety_violations),
            f"{r.total_latency_ms / 1000:.2f}s",
            f"{r.total_input_tokens:,} / {r.total_output_tokens:,}",
            f"${r.est_cost_usd * 1000:.2f}",
        )

    console.print()
    console.print(table)

    if len(results) > 1:
        n = len(results)
        passed = sum(1 for r in results if r.success)
        avg_calls = sum(r.llm_calls for r in results) / n
        avg_lat = sum(r.total_latency_ms for r in results) / n / 1000.0
        avg_cost_1k = sum(r.est_cost_usd for r in results) / n * 1000.0
        console.print(
            Panel(
                f"[bold]Provider / Model:[/bold] {provider}/{model}\n"
                f"[bold]Success Rate:[/bold] {passed}/{n} ({100 * passed / n:.0f}%)\n"
                f"[bold]Avg LLM Calls / Task:[/bold] {avg_calls:.1f}\n"
                f"[bold]Avg Latency / Task:[/bold] {avg_lat:.2f}s\n"
                f"[bold]Avg Est. Cost / 1,000 Tasks:[/bold] ${avg_cost_1k:.2f}\n"
                f"[dim]Distillation-ready traces appended to traces/phase1_traces.jsonl[/dim]",
                title="Phase 1 Gateway Summary",
                border_style="cyan",
            )
        )


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Phase 1: Vendor-Agnostic Gateway Robotics Agent (MuJoCo Physics)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="hybrid",
        help="Provider mode: hybrid | ollama | gemini | custom (default: hybrid)",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional model override")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Hybrid router cloud escalation threshold in [0.0, 1.0] (default: 0.75)",
    )
    parser.add_argument("--scenario", type=str, choices=list(SCENARIOS.keys()))
    parser.add_argument("--benchmark", action="store_true", help="Run all 5 benchmark scenarios")
    parser.add_argument("--goal", type=str, help="Run a custom natural-language robot goal")
    parser.add_argument("--list-scenarios", action="store_true")
    args = parser.parse_args()

    if args.list_scenarios:
        for sc in SCENARIOS.values():
            console.print(f"- [bold cyan]{sc.id}[/bold cyan] ({sc.complexity}): {sc.goal}")
        return 0

    if not (args.benchmark or args.scenario or args.goal):
        parser.print_help()
        return 0

    agent = create_agent(
        provider=args.provider, model=args.model, cloud_threshold=args.threshold
    )
    console.print(
        f"[bold]Phase 2 Compound Agent[/bold] | Mode: [cyan]{agent.provider}[/cyan] "
        f"| Model: [cyan]{agent.model}[/cyan]\n"
    )

    results: list[EpisodeResult] = []
    if args.goal:
        sim = TabletopRobotSim.default_workspace()
        try:
            console.print(Panel(args.goal, title="Custom Goal", border_style="blue"))
            res = agent.run(sim=sim, goal=args.goal, scenario_id="custom", on_step=_print_step)
            console.print(f"\n[bold]Agent Summary:[/bold] {res.final_response}")
            results.append(res)
        finally:
            sim.close()
    else:
        targets = list(SCENARIOS.values()) if args.benchmark else [SCENARIOS[args.scenario]]
        for sc in targets:
            console.print(f"\n[bold]Scenario:[/bold] {sc.title}")
            sim = sc.make_sim()
            try:
                res = agent.run(
                    sim=sim,
                    goal=sc.goal,
                    scenario_id=sc.id,
                    verify_fn=sc.verify,
                    on_step=_print_step,
                )
                console.print(f"  [dim]Verify: {res.verify_detail}[/dim]")
                results.append(res)
            finally:
                sim.close()

    _print_summary_table(results, agent.provider, agent.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())

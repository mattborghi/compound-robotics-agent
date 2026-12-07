"""CLI entrypoint for Phase 0: Monolithic Cloud LLM Robotics Agent."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.agent import EpisodeResult, MonolithicRobotAgent, StepMetric
from src.robot_sim import TabletopRobotSim
from src.scenarios import SCENARIOS

console = Console()


def _print_step(step: StepMetric, final_text: str | None) -> None:
    if step.tool_calls:
        for tc in step.tool_calls:
            status = tc["result"].get("status", "ok")
            color = "green" if status == "ok" else "yellow" if status == "slipped" else "red"
            console.print(
                f"  [dim]Turn {step.turn:02d} ({step.latency_ms:.0f}ms | "
                f"{step.input_tokens}in/{step.output_tokens}out)[/dim] "
                f"-> [bold cyan]{tc['name']}[/bold cyan]({tc['args']}) "
                f"[{color}]{status}[/{color}]"
            )
    elif final_text:
        console.print(
            f"  [dim]Turn {step.turn:02d} ({step.latency_ms:.0f}ms | "
            f"{step.input_tokens}in/{step.output_tokens}out)[/dim] "
            f"[bold green]DONE[/bold green]"
        )


def _print_summary_table(results: list[EpisodeResult]) -> None:
    table = Table(title="Phase 0 — Monolithic Cloud Baseline Results")
    table.add_column("Scenario", style="cyan")
    table.add_column("Pass", justify="center")
    table.add_column("LLM Calls", justify="right")
    table.add_column("Tool Calls", justify="right")
    table.add_column("Violations", justify="right")
    table.add_column("Latency (s)", justify="right")
    table.add_column("Tokens (In/Out)", justify="right")
    table.add_column("Est. $/1k Tasks", justify="right", style="magenta")

    for r in results:
        pass_str = "[green]PASS[/green]" if r.success else "[red]FAIL[/red]" if r.success is False else "-"
        table.add_row(
            r.scenario_id,
            pass_str,
            str(r.llm_calls),
            str(r.tool_calls_count),
            str(r.safety_violations),
            f"{r.total_latency_ms / 1000:.2f}s",
            f"{r.total_input_tokens:,} / {r.total_output_tokens:,}",
            f"${r.est_cost_usd * 1000:.2f}",
        )

    console.print()
    console.print(table)

    if len(results) > 1:
        passed = sum(1 for r in results if r.success)
        avg_lat = sum(r.total_latency_ms for r in results) / len(results) / 1000.0
        avg_calls = sum(r.llm_calls for r in results) / len(results)
        avg_cost_1k = (sum(r.est_cost_usd for r in results) / len(results)) * 1000.0
        console.print(
            Panel(
                f"[bold]Success Rate:[/bold] {passed}/{len(results)} "
                f"({passed / len(results) * 100:.0f}%)\n"
                f"[bold]Avg LLM Calls / Task:[/bold] {avg_calls:.1f}  "
                f"[dim](agentic token multiplication)[/dim]\n"
                f"[bold]Avg Latency / Task:[/bold] {avg_lat:.2f}s\n"
                f"[bold]Avg Est. Cost / 1,000 Tasks:[/bold] ${avg_cost_1k:.2f}\n"
                f"[dim]Traces appended to traces/phase0_traces.jsonl[/dim]",
                title="Phase 0 Baseline Summary",
                border_style="blue",
            )
        )


def main() -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Phase 0: Monolithic Cloud LLM Robotics Manipulation Agent"
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        help="Run a single benchmark scenario",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run all 5 standardized robotics scenarios",
    )
    parser.add_argument(
        "--goal",
        type=str,
        help="Run a custom natural-language goal on the default tabletop workspace",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="List all available benchmark scenarios",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override GEMINI_MODEL from .env (e.g., gemini-2.5-flash, gemini-2.5-pro)",
    )
    args = parser.parse_args()

    if args.list_scenarios:
        for s in SCENARIOS.values():
            console.print(f"- [bold cyan]{s.id}[/bold cyan] ({s.complexity}): {s.goal}")
        return 0

    if not (args.scenario or args.benchmark or args.goal):
        parser.print_help()
        return 0

    try:
        agent = MonolithicRobotAgent(model=args.model)
    except ValueError as exc:
        console.print(f"[bold red]Configuration Error:[/bold red] {exc}")
        return 1

    console.print(
        f"[bold]Phase 0 Monolithic Agent[/bold] | Model: [cyan]{agent.model}[/cyan]\n"
    )

    results: list[EpisodeResult] = []

    if args.goal:
        sim = TabletopRobotSim.default_workspace()
        console.print(f"[bold]Custom Goal:[/bold] {args.goal}")
        res = agent.run(sim=sim, goal=args.goal, scenario_id="custom", on_step=_print_step)
        console.print(Panel(res.final_response, title="Agent Response"))
        results.append(res)
    elif args.scenario:
        sc = SCENARIOS[args.scenario]
        console.print(f"[bold]Scenario:[/bold] {sc.title}\n[dim]{sc.goal}[/dim]")
        res = agent.run(
            sim=sc.make_sim(),
            goal=sc.goal,
            scenario_id=sc.id,
            verify_fn=sc.verify,
            on_step=_print_step,
        )
        console.print(f"  [dim]Verify: {res.verify_detail}[/dim]")
        results.append(res)
    elif args.benchmark:
        for sc in SCENARIOS.values():
            console.print(f"\n[bold]Scenario:[/bold] {sc.title}")
            res = agent.run(
                sim=sc.make_sim(),
                goal=sc.goal,
                scenario_id=sc.id,
                verify_fn=sc.verify,
                on_step=_print_step,
            )
            console.print(f"  [dim]Verify: {res.verify_detail}[/dim]")
            results.append(res)

    _print_summary_table(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())

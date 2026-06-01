from __future__ import annotations

from contextlib import contextmanager
from typing import Generator

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.padding import Padding
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text
from rich import box

from engine.models import EngineResponse, IterationTrace, RetrievedItem
from engine.config.settings import Settings

console = Console()


BANNER = (
    "██╗████████╗███████╗██████╗ ██╗ █████╗\n"
    "██║╚══██╔══╝██╔════╝██╔══██╗██║██╔══██╗\n"
    "██║   ██║   █████╗  ██████╔╝██║███████║\n"
    "██║   ██║   ██╔══╝  ██╔══██╗██║██╔══██║\n"
    "██║   ██║   ███████╗██║  ██║██║██║  ██║\n"
    "╚═╝   ╚═╝   ╚══════╝╚═╝  ╚═╝╚═╝╚═╝  ╚═╝"
)


def print_banner() -> None:
    console.print(Padding(Text(BANNER, style="bold cyan", justify="left"), (2, 1, 0, 1)))
    console.print(Padding(Text("Agentic RAG with iterative self-correction", style="bold white"), (0, 1, 2, 1)))


def print_answer(response: EngineResponse, *, debug: bool = False) -> None:
    status_style = "bold green" if response.accepted else "bold yellow"
    status_text = "✓ Accepted" if response.accepted else "⚠ Not accepted (max iterations reached)"

    console.print()
    console.print(
        Panel(
            response.answer,
            title=f"[bold cyan]Answer[/bold cyan]",
            subtitle=f"[{status_style}]{status_text}[/{status_style}]  "
                     f"[dim]iterations: {response.iteration_count}[/dim]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    if response.warnings:
        for w in response.warnings:
            console.print(f"  [yellow]⚠ {w}[/yellow]")

    if debug and response.trace:
        print_trace(response.trace)


def print_trace(trace: list[IterationTrace]) -> None:
    console.print()
    console.rule("[bold dim]Iteration Trace[/bold dim]")

    for t in trace:
        table = Table(
            title=f"[bold]Iteration {t.iteration}[/bold]  [dim]query: {t.query[:80]}[/dim]",
            box=box.SIMPLE_HEAD,
            show_header=True,
            header_style="bold magenta",
            padding=(0, 1),
        )
        table.add_column("Stage", style="dim", width=12)
        table.add_column("Value", overflow="fold")

        # Timings
        for stage, ms in t.timings_ms.items():
            table.add_row(f"⏱ {stage}", f"{ms} ms")

        # Critic scores
        scores = t.critic.scores
        table.add_row("", "")
        table.add_row("[bold]groundedness[/bold]", _score_bar(scores.groundedness))
        table.add_row("[bold]relevance[/bold]", _score_bar(scores.relevance))
        table.add_row("[bold]completeness[/bold]", _score_bar(scores.completeness))
        table.add_row("[bold]overall[/bold]", _score_bar(scores.overall))

        # Critic feedback
        if t.critic.feedback:
            table.add_row("", "")
            table.add_row("[dim]feedback[/dim]", t.critic.feedback[:200])

        if t.rewritten_query:
            table.add_row("[dim]rewritten →[/dim]", t.rewritten_query)

        console.print(table)


def print_retrieved_chunks(items: list[RetrievedItem], *, show_full_text: bool = False) -> None:
    table = Table(
        title=f"[bold cyan]Retrieved {len(items)} chunk(s)[/bold cyan]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        padding=(0, 1),
    )
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("Score", width=7, justify="right")
    table.add_column("Source", width=24, overflow="fold")
    table.add_column("Text", overflow="fold")

    for i, item in enumerate(items, start=1):
        text = item.text if show_full_text else (item.text[:160] + "…" if len(item.text) > 160 else item.text)
        score_str = f"{item.score:.4f}"
        source = (item.source or "—")[-24:]
        table.add_row(str(i), score_str, source, text)

    console.print()
    console.print(table)


def print_engine_config(settings: Settings) -> None:
    table = Table(
        title="[bold cyan]Iteria — Active Engine Configuration[/bold cyan]",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
        padding=(0, 2),
    )
    table.add_column("Setting", style="bold dim", width=30)
    table.add_column("Value", overflow="fold")

    rows = [
        ("Embedding provider", settings.embedding_provider),
        ("Embedding model (local)", settings.embedding_model_name),
        ("Gemini embedding model", settings.gemini_embedding_model),
        ("Use Chroma retriever", str(settings.use_chroma_retriever)),
        ("Chroma collection", settings.chroma_collection_name),
        ("Chroma persist dir", settings.chroma_persist_dir),
        ("LLM generator", "ON" if settings.use_llm_generator else "OFF"),
        ("LLM model", settings.llm_model),
        ("Memory", f"ON (max {settings.memory_max_turns} turns)" if settings.llm_use_memory else "OFF"),
        ("Critic type", settings.critic_type),
        ("Critic model", settings.critic_llm_model),
        ("Ranker", f"ON ({settings.ranker_model})" if settings.use_ranker else "OFF"),
        ("Max iterations", str(settings.max_iterations)),
        ("Top-k (retrieval)", str(settings.top_k)),
        ("Ranker top-k (final)", str(settings.ranker_top_k)),
        ("Broad retrieval top-k", str(settings.retriever_broad_top_k)),
    ]

    for key, val in rows:
        table.add_row(key, val)

    console.print()
    console.print(table)


@contextmanager
def spinner(label: str) -> Generator[None, None, None]:
    with console.status(f"[cyan]{label}[/cyan]", spinner="dots"):
        yield


def _score_bar(score: float) -> str:
    filled = int(score * 20)
    bar = "█" * filled + "░" * (20 - filled)
    color = "green" if score >= 0.6 else "yellow" if score >= 0.35 else "red"
    return f"[{color}]{bar}[/{color}]  {score:.2f}"

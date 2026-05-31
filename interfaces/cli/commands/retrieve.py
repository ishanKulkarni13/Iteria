from __future__ import annotations

import typer
from typing import Optional

from interfaces.cli.display import console, print_retrieved_chunks, spinner

app = typer.Typer(help="Debug retrieval: inspect which chunks are fetched for a query.")


@app.callback(invoke_without_command=True)
def retrieve(
    ctx: typer.Context,
    query: str = typer.Argument(..., help="The query to retrieve chunks for."),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Number of chunks to retrieve."),
    show_full: bool = typer.Option(False, "--show-text", help="Show full chunk text instead of a preview."),
) -> None:
    """Retrieve and display the top document chunks for a given query."""
    from dotenv import load_dotenv
    load_dotenv()

    from engine.core.engine import build_default_engine
    with spinner("Building engine…"):
        engine = build_default_engine()

    k = top_k or engine.settings.top_k

    with spinner(f"Retrieving top-{k} chunks for: [bold]{query}[/bold]"):
        results = engine.retriever.retrieve(query, top_k=k)

    if not results:
        console.print("[yellow]No chunks retrieved. Have you ingested documents?[/yellow]")
        raise typer.Exit(1)

    print_retrieved_chunks(results, show_full_text=show_full)
    console.print()

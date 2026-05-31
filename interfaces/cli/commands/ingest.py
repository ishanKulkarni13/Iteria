from __future__ import annotations

import typer
from typing import Optional

from interfaces.cli.display import console

app = typer.Typer(help="Ingest documents into the Chroma vector store.")


@app.callback(invoke_without_command=True)
def ingest(
    ctx: typer.Context,
    docs_dir: str = typer.Option("data/docs", "--docs-dir", help="Directory of documents to ingest."),
    glob: str = typer.Option("**/*.txt", "--glob", help="File glob pattern."),
    persist_dir: str = typer.Option("data/vector_db", "--persist-dir", help="Chroma persistence directory."),
    collection: str = typer.Option("iteria", "--collection", help="Chroma collection name."),
    reset: bool = typer.Option(False, "--reset", help="Clear the collection before ingestion."),
    provider: str = typer.Option("gemini", "--provider", help="Embedding provider: gemini | local."),
    model: str = typer.Option("gemini-embedding-2", "--model", help="Embedding model name."),
    spacy_model: str = typer.Option("en_core_web_sm", "--spacy-model", help="spaCy model for sentence segmentation."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show per-chunk and per-embedding logs."),
) -> None:
    """Ingest documents from a directory into the Chroma vector store using Gemini or local embeddings."""
    from dotenv import load_dotenv
    load_dotenv()

    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from engine.rag.ingest import run_ingest

    console.print(f"\n[bold cyan]Ingestion starting…[/bold cyan]")
    console.print(f"  [dim]docs_dir:[/dim]  {docs_dir}")
    console.print(f"  [dim]provider:[/dim]  {provider}")
    console.print(f"  [dim]model:   [/dim]  {model}")
    console.print(f"  [dim]reset:   [/dim]  {reset}")
    console.print()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Ingesting…", total=None)
        result = run_ingest(
            docs_dir=docs_dir,
            glob=glob,
            persist_dir=persist_dir,
            collection=collection,
            reset=reset,
            spacy_model=spacy_model,
            embedding_provider=provider,
            embedding_model=model,
            log_file=None,
            log_stdout=False,
            log_stdout_human=verbose,
            embed_preview=6,
        )
        progress.update(task, completed=True)

    console.print(
        f"\n[bold green]✓ Ingestion complete![/bold green]  "
        f"[dim]documents: {result['documents']}  "
        f"chunks: {result['chunks']}  "
        f"stored: {result['stored_count']}[/dim]"
    )
    console.print()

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
    persist_dir: Optional[str] = typer.Option(None, "--persist-dir", help="Chroma persistence directory. Defaults to config."),
    collection: Optional[str] = typer.Option(None, "--collection", help="Chroma collection name. Defaults to config."),
    reset: bool = typer.Option(False, "--reset", help="Clear the collection before ingestion."),
    provider: Optional[str] = typer.Option(None, "--provider", help="Embedding provider: gemini | local. Defaults to config."),
    model: Optional[str] = typer.Option(None, "--model", help="Embedding model name. Defaults to config."),
    spacy_model: str = typer.Option("en_core_web_sm", "--spacy-model", help="spaCy model for sentence segmentation."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show per-chunk and per-embedding logs."),
) -> None:
    """Ingest documents from a directory into the Chroma vector store using Gemini or local embeddings."""
    from dotenv import load_dotenv
    load_dotenv()

    from engine.config.settings import get_settings
    settings = get_settings()

    # Resolve defaults from settings if not explicitly provided
    actual_persist_dir = persist_dir or settings.chroma_persist_dir
    actual_collection = collection or settings.chroma_collection_name
    actual_provider = provider or settings.embedding_provider
    
    if model:
        actual_model = model
    else:
        actual_model = settings.gemini_embedding_model if actual_provider.lower() == "gemini" else settings.embedding_model_name

    from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from engine.rag.ingest import run_ingest

    console.print(f"\n[bold cyan]Ingestion starting…[/bold cyan]")
    console.print(f"  [dim]docs_dir:[/dim]  {docs_dir}")
    console.print(f"  [dim]provider:[/dim]  {actual_provider}")
    console.print(f"  [dim]model:   [/dim]  {actual_model}")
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
            persist_dir=actual_persist_dir,
            collection=actual_collection,
            reset=reset,
            spacy_model=spacy_model,
            embedding_provider=actual_provider,
            embedding_model=actual_model,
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

from __future__ import annotations

from typing import Optional

import typer

from interfaces.cli.display import console, print_answer, print_banner, print_engine_config, spinner

app = typer.Typer(help="Ask Iteria a question. Omit QUERY to enter interactive REPL mode.")


@app.callback(invoke_without_command=True)
def ask(
    ctx: typer.Context,
    query: Optional[str] = typer.Argument(None, help="Question to ask. Omit to enter interactive mode."),
    debug: bool = typer.Option(False, "--debug", "-d", help="Show full per-iteration trace."),
    max_iterations: Optional[int] = typer.Option(None, "--max-iterations", "-n", help="Override max iterations."),
    top_k: Optional[int] = typer.Option(None, "--top-k", "-k", help="Override top-k retrieval."),
) -> None:
    """Ask Iteria a question using the full iterative RAG pipeline.

    If no QUERY is given, drops into an interactive REPL loop.
    Type 'exit' or press Ctrl+C to quit.
    """
    from dotenv import load_dotenv
    load_dotenv()

    from engine.core.engine import build_default_engine

    print_banner()

    with spinner("Initializing engine…"):
        engine = build_default_engine()

    # Show a compact config summary
    console.print(
        f"  [dim]LLM:[/dim] {engine.settings.llm_model}  "
        f"[dim]Critic:[/dim] {engine.settings.critic_type}  "
        f"[dim]Embeddings:[/dim] {engine.settings.embedding_provider}/{engine.settings.gemini_embedding_model}  "
        f"[dim]Ranker:[/dim] {'ON' if engine.settings.use_ranker else 'OFF'}"
    )
    console.print()

    def _run_query(q: str) -> None:
        with spinner(f"Thinking…"):
            response = engine.answer(
                q,
                max_iterations=max_iterations,
                top_k=top_k,
                debug=debug,
            )
        print_answer(response, debug=debug)

    if query:
        # Single-shot mode
        _run_query(query)
    else:
        # Interactive REPL mode
        console.print("[bold cyan]Interactive mode[/bold cyan] — type [bold]exit[/bold] or press [bold]Ctrl+C[/bold] to quit.\n")
        while True:
            try:
                q = console.input("[bold cyan]>>> [/bold cyan]").strip()
                if not q:
                    continue
                if q.lower() in {"exit", "quit", "q"}:
                    console.print("\n[dim]Goodbye![/dim]")
                    break
                
                if q.startswith("/config"):
                    from interfaces.cli.commands.config import app as config_app
                    args = q.split()[1:]
                    try:
                        # Call the Typer app directly instead of via CliRunner to preserve 
                        # exact Rich terminal formatting and colors, catching SystemExit 
                        # so that Typer errors don't crash the interactive loop.
                        config_app(args, prog_name="iteria config")
                    except SystemExit:
                        pass
                    
                    # Rebuild the engine completely so that all sub-components (like Critic, Retriever)
                    # are re-initialized with the newly saved settings.
                    if args and args[0] == "set":
                        from engine.config.settings import get_settings
                        get_settings.cache_clear()
                        engine = build_default_engine(settings=get_settings())
                        console.print("[dim]Engine rebuilt with new settings.[/dim]")
                    continue

                _run_query(q)
                console.print()
            except KeyboardInterrupt:
                console.print("\n\n[dim]Interrupted. Goodbye![/dim]")
                break
            except EOFError:
                break

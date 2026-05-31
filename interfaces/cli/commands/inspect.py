from __future__ import annotations

import typer

from interfaces.cli.display import console, print_engine_config

app = typer.Typer(help="Show active engine configuration.")


@app.callback(invoke_without_command=True)
def inspect(ctx: typer.Context) -> None:
    """Display the active Iteria engine configuration loaded from settings and .env."""
    from dotenv import load_dotenv
    load_dotenv()

    from engine.config.settings import get_settings
    settings = get_settings()
    print_engine_config(settings)
    console.print()

from __future__ import annotations

import logging

# Silence the google-genai SDK's "Both GOOGLE_API_KEY and GEMINI_API_KEY are
# set" message — it uses logger.warning(), not Python warnings, so we suppress
# it at the logging level directly.
logging.getLogger("google_genai._api_client").setLevel(logging.ERROR)

import typer

from interfaces.cli.commands.ask import app as ask_app
from interfaces.cli.commands.ingest import app as ingest_app
from interfaces.cli.commands.inspect import app as inspect_app
from interfaces.cli.commands.retrieve import app as retrieve_app
from interfaces.cli.commands.config import app as config_app

app = typer.Typer(
    name="iteria",
    help="[bold cyan]Iteria[/bold cyan] — Agentic RAG with iterative self-correction.",
    rich_markup_mode="rich",
    no_args_is_help=True,
)

app.add_typer(ask_app, name="ask")
app.add_typer(ingest_app, name="ingest")
app.add_typer(inspect_app, name="inspect")
app.add_typer(retrieve_app, name="retrieve")
app.add_typer(config_app, name="config")


if __name__ == "__main__":
    app()

import typer
import dotenv
from pathlib import Path
from rich.console import Console
from rich.table import Table

from engine.config.settings import Settings, get_settings, GLOBAL_ENV_PATH

app = typer.Typer(
    help="Manage user configuration settings.",
    no_args_is_help=True,
)
console = Console()

@app.command("set")
def set_config(
    key: str = typer.Argument(..., help="The configuration key to set"),
    value: str = typer.Argument(..., help="The value to set"),
    local: bool = typer.Option(False, "--local", help="Save the setting only to the local project .env file")
):
    """Set a configuration value."""
    if key not in Settings.model_fields:
        console.print(f"[bold red]Error:[/bold red] Invalid configuration key '{key}'.")
        raise typer.Exit(1)
        
    env_prefix = Settings.model_config.get("env_prefix", "")
    env_key = f"{env_prefix}{key}".upper()
    
    env_path = Path(".env") if local else GLOBAL_ENV_PATH
    
    if not env_path.exists():
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.touch()
        
    dotenv.set_key(str(env_path), env_key, value)
    
    scope = "local" if local else "global"
    console.print(f"[bold green]Success:[/bold green] Set [cyan]{key}[/cyan] = [magenta]{value}[/magenta] ({scope})")

@app.command("get")
def get_config(
    key: str = typer.Argument(..., help="The configuration key to retrieve")
):
    """Get a specific configuration value."""
    if key not in Settings.model_fields:
        console.print(f"[bold red]Error:[/bold red] Invalid configuration key '{key}'.")
        raise typer.Exit(1)
        
    settings = get_settings()
    value = getattr(settings, key)
    console.print(f"[cyan]{key}[/cyan]: [bold magenta]{value}[/bold magenta]")

@app.command("list")
def list_config():
    """List all active configuration values."""
    settings = get_settings()
    
    table = Table(title="Iteria Active Configuration")
    table.add_column("Key", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_column("Env Var Name", style="bright_black")
    
    env_prefix = Settings.model_config.get("env_prefix", "")
    for key in Settings.model_fields.keys():
        val = getattr(settings, key)
        env_key = f"{env_prefix}{key}".upper()
        table.add_row(key, str(val), env_key)
        
    console.print(table)

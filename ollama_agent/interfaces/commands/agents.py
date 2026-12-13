"""Subagent listing command shared by CLI and REPL interfaces."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ...i18n import _
from ...settings import SETTINGS_PATH, Settings


def list_subagents(
    console: Console,
    settings: Settings,
) -> None:
    """List all configured subagents and their properties in a table."""
    if not settings.subagents:
        console.print(
            f"[yellow]{_('No subagents configured.')}[/yellow]\n"
            f"[dim]{escape(_('Configure subagents in {path}', path=SETTINGS_PATH))}[/dim]"
        )
        return

    table = Table(
        title=_("Configured Subagents"),
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column(_("Name"), style="bold cyan", no_wrap=True)
    table.add_column(_("Description"), style="white")
    table.add_column(_("Model"), style="green", no_wrap=True)
    table.add_column(_("Context"), style="yellow", no_wrap=True)
    table.add_column(_("RAG"), style="magenta", no_wrap=True)
    table.add_column(_("MCP Servers"), style="blue")

    for sa in settings.subagents:
        model_str = escape(sa.model) if sa.model else f"[dim]{escape(settings.model.name)} ({_('inherited')})[/dim]"
        ctx_str = (
            escape(str(sa.context_window))
            if sa.context_window
            else f"[dim]{escape(str(settings.model.context_window))} ({_('inherited')})[/dim]"
        )
        rag_str = f"[green]{escape(_('yes'))}[/green]" if sa.use_rag else "[dim]-[/dim]"
        mcp_str = ", ".join(escape(srv.name) for srv in sa.mcp_servers) if sa.mcp_servers else "[dim]-[/dim]"

        table.add_row(
            escape(sa.name),
            escape(sa.description),
            model_str,
            ctx_str,
            rag_str,
            mcp_str,
        )

    console.print(table)

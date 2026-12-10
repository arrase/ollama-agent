"""Shared MCP management commands used by CLI and REPL."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ..i18n import _
from ..settings import MCP_PATH, Settings
from .loader import (
    MCPConfigError,
    MCPServerStatus,
    build_mcp_connection,
    capture_mcp_statuses,
    connect_and_load,
    format_mcp_target,
    read_main_config,
    validate_subagent_mcp_servers,
)

if TYPE_CHECKING:
    from ..agent.agent import AgentRuntime


async def check_mcp_server(
    name: str,
    cfg: dict[str, Any],
) -> MCPServerStatus:
    """Connect to an MCP server and probe available tools."""
    try:
        conn = build_mcp_connection(name, cfg)
    except MCPConfigError as exc:
        return MCPServerStatus(name=name, transport="", target="", status="failed", tools=[], error=str(exc))

    transport = conn["transport"]
    target = format_mcp_target(cfg, conn)

    try:
        tools = await connect_and_load(name, conn)
    except MCPConfigError as exc:
        return MCPServerStatus(name=name, transport=transport, target=target, status="failed", tools=[], error=str(exc))

    return MCPServerStatus(
        name=name,
        transport=transport,
        target=target,
        status="active",
        tools=[t.name for t in tools],
        error="",
    )


def _render_mcp_statuses(console: Console, statuses: Sequence[MCPServerStatus]) -> None:
    if not statuses:
        console.print(
            f"[yellow]{_('No MCP servers configured.')}[/yellow]\n"
            f"[dim]{_('Configure servers in {path}', path=MCP_PATH)}[/dim]"
        )
        return

    table = Table(
        title=_("Model Context Protocol (MCP) Servers"),
        box=box.ROUNDED,
        show_header=True,
        header_style="bold magenta",
    )
    table.add_column(_("Status"), style="bold", justify="center")
    table.add_column(_("Server"), style="bold cyan")
    table.add_column(_("Type"), style="blue")
    table.add_column(_("Target / Command"), style="dim")
    table.add_column(_("Tools / Details"))

    for st in statuses:
        if st.status == "active":
            status_text = f"[bold green]● {_('Active')}[/bold green]"
            if st.tools:
                escaped_tools = [escape(t) for t in st.tools]
                tools_str = f"[green]{len(st.tools)} {_('tools')}:[/green] [dim]{', '.join(escaped_tools)}[/dim]"
            else:
                tools_str = f"[green]{_('0 tools available')}[/green]"
        else:
            status_text = f"[bold red]● {_('Failed')}[/bold red]"
            tools_str = f"[red]{escape(st.error)}[/red]"

        table.add_row(
            status_text,
            escape(st.name),
            escape(st.transport),
            escape(st.target),
            tools_str,
        )

    console.print(table)


async def list_mcp_servers(
    console: Console,
    settings: Settings,
) -> None:
    """List all configured MCP servers and display their connection status."""
    servers_cfg = await read_main_config()

    all_servers: list[tuple[str, dict[str, Any]]] = list(servers_cfg.items())
    for sa in settings.subagents:
        for name, cfg in validate_subagent_mcp_servers(sa.name, sa.mcp_servers):
            all_servers.append((f"{name} ({sa.name})", cfg))

    if not all_servers:
        _render_mcp_statuses(console, ())
        return

    tasks = [check_mcp_server(name, cfg) for name, cfg in all_servers]
    statuses: list[MCPServerStatus] = await asyncio.gather(*tasks)
    _render_mcp_statuses(console, statuses)


async def reload_mcp_servers(
    console: Console,
    runtime: AgentRuntime,
) -> None:
    """Reload MCP servers and rebuild the agent graph without double-probing servers."""
    with capture_mcp_statuses() as statuses:
        await runtime.reload()
    statuses.sort(key=lambda s: (" (" in s.name, s.name))
    _render_mcp_statuses(console, statuses)

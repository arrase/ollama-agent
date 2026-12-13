"""Shared RAG management commands used by CLI and REPL."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ..core import require_text, resolve_unique_match
from ..i18n import _
from .manager import MAX_INDEXED_FILES, RAGError, RAGManager


@dataclass
class RAGContext:
    """Holds shared resources for RAG commands."""

    rag_manager: RAGManager
    console: Console = field(default_factory=Console)

    def resolve_database(self, name: str) -> str:
        """Find a database by name/prefix or raise RAGError."""
        target = require_text(name, _("Database name"), RAGError)
        names = self.rag_manager.list_database_names()
        return resolve_unique_match(
            [(n, n) for n in names if n.startswith(target)],
            target,
            label=_("Database"),
            error=RAGError,
        )[0]

    async def aresolve_database(self, name: str) -> str:
        """Find a database by name/prefix without blocking the event loop."""
        return await asyncio.to_thread(self.resolve_database, name)


async def list_rag_databases(ctx: RAGContext) -> None:
    """List all RAG databases."""
    dbs = await ctx.rag_manager.alist_databases()
    if not dbs:
        ctx.console.print(f"[yellow]{_('No RAG databases found.')}[/yellow]")
        ctx.console.print(f"[dim]{_('Create one with /rag create <name>')}[/dim]")
        return

    table = Table(title=_("RAG Databases"), show_header=True, header_style="bold magenta")
    for col, style in [(_("Name"), "cyan"), (_("Chunks"), "green"), (_("Status"), "yellow")]:
        table.add_column(col, style=style)

    for db in dbs:
        status = f"[green]◀ {_('active')}[/green]" if db["active"] else ""
        table.add_row(db["name"], str(db["chunks"]) if db["chunks"] is not None else "-", status)

    ctx.console.print(table)


async def create_rag_database(ctx: RAGContext, name: str) -> None:
    """Create a new RAG database."""
    created = await ctx.rag_manager.acreate_database(name)
    ctx.console.print(f"[green]✓ {_('RAG database created: {created}', created=created)}[/green]")
    ctx.console.print(f"[dim]{_('Load it with /rag load {created}', created=created)}[/dim]")


async def delete_rag_database(ctx: RAGContext, name: str) -> None:
    """Delete a RAG database."""
    full_name = await ctx.aresolve_database(name)
    await ctx.rag_manager.adelete_database(full_name)
    ctx.console.print(f"[green]✓ {_('Deleted RAG database: {full_name}', full_name=full_name)}[/green]")


async def load_rag_database(ctx: RAGContext, name: str) -> None:
    """Load a RAG database."""
    full_name = await ctx.aresolve_database(name)
    await ctx.rag_manager.aload_database(full_name)
    ctx.console.print(f"[green]✓ {_('Loaded RAG database: {full_name}', full_name=full_name)}[/green]")
    if warning := ctx.rag_manager.model_mismatch_warning:
        ctx.console.print(f"[yellow]⚠ {escape(warning)}[/yellow]")


async def unload_rag_database(ctx: RAGContext) -> None:
    """Unload the current RAG database."""
    name = ctx.rag_manager.current_database
    if name is None:
        ctx.console.print(f"[yellow]{_('No RAG database is currently loaded.')}[/yellow]")
        return
    await ctx.rag_manager.aunload()
    ctx.console.print(f"[green]✓ {_('Unloaded RAG database: {name}', name=name)}[/green]")


async def add_rag_file(ctx: RAGContext, file_path: str) -> None:
    """Add a file to the current RAG database."""
    result = await ctx.rag_manager.add_file(file_path)
    if result["unchanged"]:
        msg = _("Unchanged in RAG: {file} ({chunks} chunks)", file=escape(result["file"]), chunks=result["chunks"])
        ctx.console.print(f"[dim]• {msg}[/dim]")
        return
    msg = _("Added to RAG: {file} ({chunks} chunks)", file=escape(result["file"]), chunks=result["chunks"])
    ctx.console.print(f"[green]✓ {msg}[/green]")


async def add_rag_directory(ctx: RAGContext, dir_path: str, *, prune: bool = False) -> bool:
    """Add all files from a directory to the current RAG database.

    Returns ``False`` when at least one file failed and none succeeded.
    """
    result = await ctx.rag_manager.add_directory(dir_path, prune=prune)
    added = result["added"]
    unchanged = result["unchanged"]
    skipped = result["skipped"]
    failed = result["failed"]
    pruned = result["pruned"]
    truncated = result["truncated"]
    total_failure = failed > 0 and added == 0 and unchanged == 0
    if prune or pruned > 0:
        msg = _(
            "Added {added} files (unchanged: {unchanged}, skipped: {skipped}, failed: {failed}, pruned: {pruned})",
            added=added,
            unchanged=unchanged,
            skipped=skipped,
            failed=failed,
            pruned=pruned,
        )
    else:
        msg = _(
            "Added {added} files (unchanged: {unchanged}, skipped: {skipped}, failed: {failed})",
            added=added,
            unchanged=unchanged,
            skipped=skipped,
            failed=failed,
        )
    if total_failure:
        ctx.console.print(f"[red]✕ {msg}[/red]")
    elif failed > 0 or truncated:
        ctx.console.print(f"[yellow]⚠ {msg}[/yellow]")
    else:
        ctx.console.print(f"[green]✓ {msg}[/green]")
    if truncated:
        cap_msg = _(
            "Indexing stopped at the {limit} file limit; remaining files were skipped.",
            limit=MAX_INDEXED_FILES,
        )
        ctx.console.print(f"[yellow]{cap_msg}[/yellow]")
    return not total_failure


async def list_rag_files(ctx: RAGContext) -> None:
    """List all indexed source files in the active RAG database."""
    sources = await ctx.rag_manager.alist_sources()
    if not sources:
        ctx.console.print(f"[yellow]{_('No indexed files in active RAG database.')}[/yellow]")
        return

    table = Table(title=_("Indexed RAG Files"), show_header=True, header_style="bold magenta")
    table.add_column(_("Source"), style="cyan")
    table.add_column(_("Chunks"), style="green")

    for entry in sources:
        table.add_row(escape(entry["source"]), str(entry["chunks"]))

    ctx.console.print(table)


async def remove_rag_source(ctx: RAGContext, source_path: str) -> None:
    """Remove an indexed source file from the active RAG database."""
    deleted = await ctx.rag_manager.aremove_source(source_path)
    msg = _("Removed from RAG: {source} ({chunks} chunks)", source=escape(source_path), chunks=deleted)
    ctx.console.print(f"[green]✓ {msg}[/green]")


def show_rag_status(ctx: RAGContext) -> None:
    """Show current RAG status."""
    current = ctx.rag_manager.current_database
    if current:
        ctx.console.print(f"[bold]{_('Active RAG database: {current}', current=current)}[/bold]")
        if warning := ctx.rag_manager.model_mismatch_warning:
            ctx.console.print(f"[yellow]⚠ {escape(warning)}[/yellow]")
    else:
        ctx.console.print(f"[yellow]{_('No RAG database is currently loaded.')}[/yellow]")
        ctx.console.print(f"[dim]{_('Use /rag list to see available databases')}[/dim]")

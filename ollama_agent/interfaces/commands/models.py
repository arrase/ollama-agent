"""Model-related commands shared by CLI and REPL interfaces."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable, Collection
from typing import Any

import httpx
import ollama
from rich.console import Console
from rich.markup import escape

from ...agent import AgentRuntime
from ...core import (
    ModelCapabilityError,
    ModelContextWindowError,
    create_ollama_async_client,
    model_supports_tools,
)
from ...i18n import _
from ...settings import Settings, save_settings

__all__ = [
    "apply_runtime_change",
    "ensure_model_configured",
    "format_model_size",
    "list_models",
    "set_model",
]

_MAX_CONCURRENT_PROBES = 8

_OLLAMA_TRANSPORT_ERRORS = (ollama.ResponseError, httpx.HTTPError, OSError)
_MODEL_SWITCH_ERRORS = (
    ollama.ResponseError,
    httpx.HTTPError,
    OSError,
    ValueError,
    ModelCapabilityError,
    ModelContextWindowError,
)


def format_model_size(size: int | None) -> str:
    """Format a model byte size in gigabytes (e.g. '4.7GB'), or '' when unknown."""
    return f"{(size / (1024**3)):.1f}GB" if size else ""


async def apply_runtime_change(
    console: Console,
    action: Callable[[], Awaitable[None]],
    *,
    on_success: Callable[[], str],
    on_error: Callable[[Exception], str],
) -> None:
    """Run a runtime mutation/reload and print a localized success or error message."""
    try:
        await action()
    except _MODEL_SWITCH_ERRORS as exc:
        console.print(f"[red]{escape(on_error(exc))}[/red]")
        return
    console.print(f"[green]✓ {escape(on_success())}[/green]")


async def _list_models(base_url: str) -> list[Any]:
    """Fetch the list of available Ollama models asynchronously."""
    async with create_ollama_async_client(base_url) as client:
        response = await client.list()
        return list(response.models)


async def _probe_single_model_tools(
    sem: asyncio.Semaphore,
    model_name: str,
    base_url: str,
) -> bool | None:
    async with sem:
        try:
            return await model_supports_tools(model_name, base_url)
        except (ModelCapabilityError, *_OLLAMA_TRANSPORT_ERRORS):
            return None


async def _probe_models_tool_support(models: list[Any], base_url: str) -> dict[str, bool | None]:
    sem = asyncio.Semaphore(_MAX_CONCURRENT_PROBES)
    results = await asyncio.gather(*(_probe_single_model_tools(sem, m.model, base_url) for m in models))
    return {m.model: supported for m, supported in zip(models, results, strict=True)}


def _format_tool_icon(*, supported: bool | None) -> str:
    if supported is None:
        return "[yellow]?[/yellow]"
    return "[green]✓[/green]" if supported else "[red]✗[/red]"


def _resolve_available_model(name: str, available: Collection[str]) -> str | None:
    if name in available:
        return name
    latest = f"{name}:latest"
    if latest in available:
        return latest
    return None


async def list_models(
    console: Console,
    current_model: str,
    base_url: str,
) -> None:
    """Print available Ollama models with tool-support indicators."""
    try:
        models = await _list_models(base_url)
        if not models:
            console.print(f"[yellow]{_('No models found in Ollama.')}[/yellow]")
            return

        support_by_model = await _probe_models_tool_support(models, base_url)

        console.print(f"[bold]{_('Available Models:')}[/bold]\n[dim]{'─' * 60}[/dim]")
        for item in models:
            tool_icon = _format_tool_icon(supported=support_by_model[item.model])
            marker = f" [green]◀ {_('current')}[/green]" if item.model == current_model else ""
            size_str = format_model_size(item.size)
            console.print(f"  {tool_icon} [cyan]{escape(item.model)}[/cyan] {size_str}{marker}")
        legend_str = _("supports tools | Use /model set <model> to switch")
        console.print(f"[dim]{'─' * 60}[/dim]\n[dim]✓ = {legend_str}[/dim]")
    except _OLLAMA_TRANSPORT_ERRORS as exc:
        err_msg = _("Error listing models: {exc}", exc=exc)
        console.print(f"[red]{escape(err_msg)}[/red]")


async def _verify_model_switchable(
    console: Console,
    model_name: str,
    base_url: str,
) -> str | None:
    try:
        available = {model.model for model in await _list_models(base_url)}
    except _OLLAMA_TRANSPORT_ERRORS as exc:
        err_msg = _("Error checking model: {exc}", exc=exc)
        console.print(f"[red]{escape(err_msg)}[/red]")
        return None

    resolved = _resolve_available_model(model_name, available)
    if resolved is None:
        not_found_msg = _(
            "Model '{model_name}' not found.\nUse /model to see available models.",
            model_name=model_name,
        )
        console.print(f"[red]{escape(not_found_msg)}[/red]")
        return None

    try:
        supported = await model_supports_tools(resolved, base_url)
    except (ModelCapabilityError, *_OLLAMA_TRANSPORT_ERRORS) as exc:
        err_msg = _("Cannot verify model capabilities: {exc}", exc=exc)
        console.print(f"[red]{escape(err_msg)}[/red]")
        return None

    if not supported:
        no_tools_msg = _(
            "Model '{model_name}' does not support tools.\nThe agent requires tool support.",
            model_name=resolved,
        )
        console.print(f"[red]{escape(no_tools_msg)}[/red]")
        return None

    return resolved


async def set_model(
    console: Console,
    model_name: str,
    *,
    runtime: AgentRuntime,
) -> None:
    """Switch to model_name."""
    base_url = runtime.settings.model.base_url
    current = runtime.settings.model.name
    if current in {model_name, f"{model_name}:latest"}:
        already_msg = _("Already using model '{model_name}'.", model_name=current)
        console.print(f"[yellow]{escape(already_msg)}[/yellow]")
        return

    resolved = await _verify_model_switchable(console, model_name, base_url)
    if resolved is None:
        return

    await apply_runtime_change(
        console,
        lambda: runtime.set_model(resolved),
        on_success=lambda: _(
            "Switched from {current} to {model_name}\nConversation preserved. Continue chatting.",
            current=current,
            model_name=resolved,
        ),
        on_error=lambda exc: _("Failed to switch to model '{model_name}': {exc}", model_name=resolved, exc=exc),
    )


def _match_model_choice(choice: str, available_models: list[Any]) -> str | None:
    if choice.isascii() and choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(available_models):
            return str(available_models[idx - 1].model)
    return _resolve_available_model(choice, {str(m.model) for m in available_models})


def _prompt_user_select_model(
    available_models: list[Any],
    base_url: str,
    console: Console,
) -> str:
    support_by_model = asyncio.run(_probe_models_tool_support(available_models, base_url))

    console.print(f"[bold]{_('Available Ollama models:')}[/bold]")
    for i, item in enumerate(available_models, start=1):
        icon = _format_tool_icon(supported=support_by_model[item.model])
        size_gb = format_model_size(item.size)
        size_str = f" ({size_gb})" if size_gb else ""
        console.print(f"  [cyan]{i})[/cyan] {icon} [bold]{escape(item.model)}[/bold]{size_str}")

    while True:
        try:
            choice = input(_("Select a model [1-{count}]: ", count=len(available_models))).strip()
        except EOFError:
            raise SystemExit(1) from None
        if not choice:
            continue
        selected = _match_model_choice(choice, available_models)
        if selected is None:
            invalid_sel = _(
                "Invalid selection '{choice}'. Please enter a number between 1 and {count} or a model name.",
                choice=choice,
                count=len(available_models),
            )
            console.print(f"[red]{escape(invalid_sel)}[/red]")
            continue
        if support_by_model[selected] is False:
            no_tools_msg = _(
                "Model '{model_name}' does not support tools.\nThe agent requires tool support.",
                model_name=selected,
            )
            console.print(f"[red]{escape(no_tools_msg)}[/red]")
            continue
        return selected


def _matches_persisted_model(target: Settings, settings: Settings, configured: str) -> bool:
    return target is settings or target.model.name.strip() == configured


def ensure_model_configured(
    settings: Settings,
    console: Console,
    *,
    persisted_settings: Settings | None = None,
) -> None:
    """Ensure the configured model is available in Ollama, or prompt the user to choose one."""
    base_url = settings.model.base_url
    try:
        available_models = asyncio.run(_list_models(base_url))
    except _OLLAMA_TRANSPORT_ERRORS as exc:
        raise ModelCapabilityError(
            _("Could not connect to Ollama at '{base_url}': {exc}", base_url=base_url, exc=exc)
        ) from exc

    if not available_models:
        raise ModelCapabilityError(
            _(
                "No models found in Ollama at '{base_url}'. Please pull a model first with 'ollama pull <model>'.",
                base_url=base_url,
            )
        )

    target = persisted_settings if persisted_settings is not None else settings
    model_names = {m.model for m in available_models}
    configured = settings.model.name.strip()
    if configured and (resolved := _resolve_available_model(configured, model_names)) is not None:
        should_persist = _matches_persisted_model(target, settings, configured) and target.model.name != resolved
        settings.model.name = resolved
        if should_persist:
            target.model.name = resolved
            save_settings(target)
        return

    reason = (
        _("Configured model '{configured}' is not available in Ollama.", configured=configured)
        if configured
        else _("No model is currently configured in settings.")
    )
    if not sys.stdin.isatty():
        hint = _("Pass --model <name> or run interactively to select a model.")
        raise ModelCapabilityError(f"{reason} {hint}")

    console.print(f"[yellow]{escape(reason)}[/yellow]")

    selected = _prompt_user_select_model(available_models, base_url, console)

    should_persist = _matches_persisted_model(target, settings, configured) or not target.model.name.strip()
    settings.model.name = selected
    if should_persist:
        target.model.name = selected
        save_settings(target)
        saved_msg = _("Selected model '{selected}' saved to configuration.", selected=selected)
        console.print(f"[green]✓ {escape(saved_msg)}[/green]\n")
    else:
        selected_msg = _("Using model '{selected}' for this session.", selected=selected)
        console.print(f"[green]✓ {escape(selected_msg)}[/green]\n")

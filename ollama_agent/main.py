from __future__ import annotations

import argparse
import asyncio
import copy
import sys
import warnings

import yaml
from langchain_core._api.deprecation import LangChainPendingDeprecationWarning
from rich.console import Console
from rich.markup import escape

from .agent import AgentRuntime
from .agent.builtin_tools import set_tool_timeout
from .core import check_ollama_version, require_text, validate_reasoning_effort
from .i18n import SUPPORTED_LOCALES, _, get_locale, set_locale
from .interfaces.cli import create_argument_parser, handle_subcommand, run_prompt_session
from .interfaces.commands.dispatch import DOMAIN_ERRORS
from .interfaces.commands.models import ensure_model_configured
from .interfaces.tui import OllamaREPL
from .settings import Settings, load_settings, reset_config

# Silence only the known third-party noise, not all deprecations.
warnings.filterwarnings(
    "ignore",
    category=LangChainPendingDeprecationWarning,
    message=".*allowed_objects.*",
)

_LANGUAGE_FLAGS = frozenset({"-l", "--lang", "--language"})
_VALUE_FLAGS = frozenset(
    {
        "-m",
        "--model",
        "-p",
        "--prompt",
        "-e",
        "--effort",
        "-c",
        "--num-ctx",
        "-t",
        "--builtin-tool-timeout",
        "--rag",
        "--config-reset",
        "--title",
        "--task-prompt",
        "--task-model",
        "--task-effort",
        "--var",
        "--description",
        "--instructions",
        "-o",
        "--output",
    }
)


def _extract_early_language(argv: list[str]) -> str | None:
    """Extract language code from CLI arguments if present and supported."""
    lang: str | None = None
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            break
        flag, eq, val = arg.partition("=")
        if eq:
            if flag in _LANGUAGE_FLAGS and val in SUPPORTED_LOCALES:
                lang = val
        elif arg in _LANGUAGE_FLAGS:
            if i + 1 < len(argv) and argv[i + 1] in SUPPORTED_LOCALES:
                lang = argv[i + 1]
            i += 1
        elif arg in _VALUE_FLAGS:
            i += 1
        i += 1
    return lang


def _apply_cli_overrides(settings: Settings, args: argparse.Namespace) -> None:
    """Apply CLI arguments to runtime settings."""
    if args.model is not None:
        settings.model.name = require_text(args.model, _("Model"), ValueError)
    if args.effort is not None:
        settings.model.reasoning_effort = validate_reasoning_effort(args.effort)
    if args.num_ctx is not None:
        settings.model.context_window = args.num_ctx
    if args.builtin_tool_timeout is not None:
        settings.runtime.builtin_tool_timeout = args.builtin_tool_timeout
    if args.allow_traversal is not None:
        settings.runtime.allow_traversal = args.allow_traversal


def _load_and_configure_settings(
    args: argparse.Namespace,
    console: Console,
    *,
    early_lang: str | None = None,
) -> tuple[Settings, Settings]:
    """Load persisted settings and return ``(runtime_settings, persisted_settings)``."""
    try:
        persisted_settings = load_settings()
        runtime_settings = copy.deepcopy(persisted_settings)
        runtime_settings.setup_environment()

        if args.language:
            runtime_settings.runtime.language = args.language
            if args.language != early_lang:
                set_locale(args.language)
        elif runtime_settings.runtime.language and runtime_settings.runtime.language != get_locale():
            set_locale(runtime_settings.runtime.language)

        _apply_cli_overrides(runtime_settings, args)
        set_tool_timeout(runtime_settings.runtime.builtin_tool_timeout)
    except (ValueError, yaml.YAMLError) as exc:
        # Invalid locale, settings.yaml, or reasoning effort coming from settings.yaml / CLI.
        console.print(f"[red]{escape(_('Error: {exc}', exc=exc))}[/red]")
        raise SystemExit(1) from None
    return runtime_settings, persisted_settings


def main() -> None:
    """Main entry point."""
    console = Console()
    try:
        early_lang = _extract_early_language(sys.argv[1:])
        set_locale(early_lang)

        parser = create_argument_parser()
        args = parser.parse_args()

        if args.command and args.prompt is not None:
            parser.error(_("--prompt cannot be used together with a subcommand."))

        if args.prompt is not None and not args.prompt.strip():
            parser.error(_("{name} cannot be empty.", name=_("Prompt")))

        if args.config_reset:
            for msg in reset_config(args.config_reset):
                console.print(msg)
            return

        runtime_settings, persisted_settings = _load_and_configure_settings(args, console, early_lang=early_lang)

        if args.command:
            handle_subcommand(args, runtime_settings)
            return

        check_ollama_version(runtime_settings.model.base_url)
        ensure_model_configured(runtime_settings, console=console, persisted_settings=persisted_settings)

        if args.prompt is not None:
            run_prompt_session(args, runtime_settings, persisted_settings=persisted_settings)
            return

        runtime = AgentRuntime(
            settings=runtime_settings,
            persisted_settings=persisted_settings,
            yolo_mode=args.yolo,
            stealth_mode=args.stealth,
        )
        repl = OllamaREPL(
            runtime=runtime,
            rag_database=args.rag,
        )
        asyncio.run(repl.run())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except DOMAIN_ERRORS as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

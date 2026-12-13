from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import unittest
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from conftest import recording_console

from ollama_agent.core import (
    ModelCapabilityError,
    ModelContextWindowError,
    validate_reasoning_effort,
)
from ollama_agent.interfaces.cli import (
    create_argument_parser,
    handle_subcommand,
    run_prompt_session,
)
from ollama_agent.interfaces.commands.dispatch import dispatch_cli_subcommand
from ollama_agent.main import _apply_cli_overrides, _extract_early_language, main
from ollama_agent.settings import Settings


class TestCLIArgumentParsing(unittest.TestCase):
    """Unit tests for CLI argument parsing and early argv scanning."""

    def test_argument_parser_flags(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(
            ["-m", "llama3:8b", "-e", "high", "-c", "16384", "-y", "-s", "--prompt", "hello", "--rag", "docs_db"]
        )
        assert args.model == "llama3:8b"
        assert args.effort == "high"
        assert args.num_ctx == 16384
        assert args.yolo
        assert args.stealth
        assert args.prompt == "hello"
        assert args.rag == "docs_db"

    def test_argument_parser_num_ctx(self) -> None:
        parser = create_argument_parser()
        assert parser.parse_args(["--num-ctx", "32768"]).num_ctx == 32768
        assert parser.parse_args(["-c", "max"]).num_ctx == "max"

    def test_argument_parser_rejects_invalid_numeric_args(self) -> None:
        """Garbage for -c/-t must be an argparse error, not a later traceback."""
        parser = create_argument_parser()
        with patch("sys.stderr", new_callable=io.StringIO):
            for argv in (["-c", "invalid"], ["-c", "-5"], ["-c", "0"], ["-t", "0"], ["-t", "abc"]):
                with self.subTest(argv=argv), pytest.raises(SystemExit) as ctx:
                    parser.parse_args(argv)
                assert ctx.value.code == 2

    def test_argument_parser_runtime_flags(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(["--builtin-tool-timeout", "45", "--allow-traversal"])
        assert args.builtin_tool_timeout == 45
        assert args.allow_traversal

    def test_argument_parser_config_reset(self) -> None:
        parser = create_argument_parser()
        assert parser.parse_args(["--config-reset", "system-prompt"]).config_reset == "system-prompt"

    def test_task_run_shared_override_flags_before_and_after(self) -> None:
        parser = create_argument_parser()

        after = parser.parse_args(
            ["task", "run", "my-task", "-y", "-s", "--rag", "kb", "-m", "llama3:8b", "-e", "high"]
        )
        assert after.task_id == "my-task"
        assert after.yolo
        assert after.stealth
        assert after.rag == "kb"
        assert after.model == "llama3:8b"
        assert after.effort == "high"

        before = parser.parse_args(
            ["-y", "-s", "--rag", "kb", "-m", "llama3:8b", "-e", "low", "task", "run", "my-task"]
        )
        assert before.task_id == "my-task"
        assert before.yolo
        assert before.stealth
        assert before.rag == "kb"
        assert before.model == "llama3:8b"
        assert before.effort == "low"

        defaults = parser.parse_args(["task", "run", "my-task"])
        assert not defaults.yolo
        assert not defaults.stealth
        assert defaults.rag is None
        assert defaults.model is None
        assert defaults.effort is None

    def test_task_run_vars_argument_parsing(self) -> None:
        parser = create_argument_parser()
        args1 = parser.parse_args(["task", "run", "my-task", "file=app.py", "strict=true"])
        assert args1.vars == ["file=app.py", "strict=true"]
        assert args1.flag_vars == []

        args2 = parser.parse_args(["task", "run", "my-task", "--var", "file=app.py", "--var", "mode=fast"])
        assert args2.vars == []
        assert args2.flag_vars == ["file=app.py", "mode=fast"]

        args3 = parser.parse_args(["task", "run", "my-task", "file=app.py", "--var", "mode=fast", "-y"])
        assert args3.vars == ["file=app.py"]
        assert args3.flag_vars == ["mode=fast"]
        assert args3.yolo

    def test_argument_parser_language_choices(self) -> None:
        parser = create_argument_parser()
        assert parser.parse_args(["-l", "es"]).language == "es"
        with patch("sys.stderr", new_callable=io.StringIO), pytest.raises(SystemExit):
            parser.parse_args(["-l", "klingon"])

    def test_argument_parser_agents_subcommand(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(["agents", "list"])
        assert args.command == "agents"
        assert args.subcommand == "list"

    def test_extract_early_language_respects_value_flags_and_double_dash(self) -> None:
        assert _extract_early_language(["-l", "es"]) == "es"
        assert _extract_early_language(["--lang", "fr"]) == "fr"
        assert _extract_early_language(["--language=de"]) == "de"
        assert _extract_early_language(["-l=it"]) == "it"
        assert _extract_early_language(["-l", "es", "-l", "fr"]) == "fr"
        assert _extract_early_language(["--unknown", "val"]) is None
        assert _extract_early_language(["-l", "unsupported_lang"]) is None
        assert _extract_early_language([]) is None
        # Must stop at `--` and skip values of value-taking flags.
        assert _extract_early_language(["--", "-l", "es"]) is None
        assert _extract_early_language(["-p", "-l", "es"]) is None
        assert _extract_early_language(["--prompt", "--language=es"]) is None
        assert _extract_early_language(["-m", "-l", "es"]) is None
        assert _extract_early_language(["-l", "-l", "es"]) is None
        assert _extract_early_language(["-p", "hello", "-l", "es"]) == "es"
        assert _extract_early_language(["-p=-l", "-l", "es"]) == "es"

    def test_apply_cli_overrides_propagates_every_flag(self) -> None:
        """Every CLI flag must reach the settings object, not just be parsed."""
        parser = create_argument_parser()
        settings = Settings()
        _apply_cli_overrides(
            settings,
            parser.parse_args(["-m", "llama3:8b", "-e", "high", "-c", "16384", "-t", "42", "--allow-traversal"]),
        )
        assert settings.model.name == "llama3:8b"
        assert settings.model.reasoning_effort == "high"
        assert settings.model.context_window == 16384
        assert settings.runtime.builtin_tool_timeout == 42
        assert settings.runtime.allow_traversal

    def test_apply_cli_overrides_num_ctx_max_and_traversal_off(self) -> None:
        parser = create_argument_parser()
        settings = Settings()
        _apply_cli_overrides(settings, parser.parse_args(["-c", "max"]))
        assert settings.model.context_window == "max"

        settings2 = Settings()
        settings2.runtime.allow_traversal = True
        _apply_cli_overrides(settings2, parser.parse_args(["--no-allow-traversal"]))
        assert not settings2.runtime.allow_traversal


class TestMainAndCLIDispatch(unittest.TestCase):
    """Unit tests for main() entry point, subcommand dispatch, and prompt sessions."""

    def test_main_config_reset(self) -> None:
        mock_console = MagicMock()
        with (
            patch("sys.argv", ["ollama-agent", "--config-reset", "config-file"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.reset_config", return_value=["Reset successful"]) as mock_reset,
            patch("ollama_agent.main.Console", return_value=mock_console),
        ):
            main()
            mock_reset.assert_called_once_with("config-file")
            mock_console.print.assert_called_once_with("Reset successful")

    def test_main_cli_commands_handled(self) -> None:
        with (
            patch("sys.argv", ["ollama-agent", "task", "list"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.load_settings", return_value=Settings()),
            patch("ollama_agent.main.handle_subcommand") as mock_handle,
        ):
            main()
            mock_handle.assert_called_once()
            parsed_args = mock_handle.call_args.args[0]
            assert parsed_args.command == "task"
            assert parsed_args.subcommand == "list"

    def test_main_rejects_prompt_with_subcommand(self) -> None:
        with (
            patch("sys.argv", ["ollama-agent", "task", "list", "-p", "hello"]),
            patch("ollama_agent.main.set_locale"),
            patch("sys.stderr", new_callable=io.StringIO),
            pytest.raises(SystemExit) as cm,
        ):
            main()
        assert cm.value.code == 2

    def test_main_repl_flow_isolates_cli_overrides_from_persisted_settings(self) -> None:
        persisted = Settings()
        persisted.model.name = "disk-model:7b"
        persisted.model.reasoning_effort = "default"
        persisted.runtime.builtin_tool_timeout = 30
        persisted.runtime.allow_traversal = False

        with (
            patch(
                "sys.argv",
                [
                    "ollama-agent",
                    "-m",
                    "qwen3:32b",
                    "-e",
                    "high",
                    "-c",
                    "32768",
                    "--builtin-tool-timeout",
                    "40",
                    "--allow-traversal",
                    "-l",
                    "es",
                ],
            ),
            patch("ollama_agent.main.set_locale") as mock_set_locale,
            patch("ollama_agent.main.validate_reasoning_effort", wraps=validate_reasoning_effort) as mock_val_effort,
            patch("ollama_agent.main.load_settings", return_value=persisted),
            patch("ollama_agent.main.check_ollama_version", return_value="0.34.3") as mock_check_version,
            patch("ollama_agent.main.ensure_model_configured") as mock_ensure,
            patch("ollama_agent.main.AgentRuntime") as mock_runtime_cls,
            patch("ollama_agent.main.OllamaREPL") as mock_repl_cls,
            patch("asyncio.run") as mock_asyncio_run,
        ):
            main()
            # Locale loaded once and effort validated once.
            mock_set_locale.assert_called_once_with("es")
            mock_val_effort.assert_called_once_with("high")

            mock_check_version.assert_called_once_with(persisted.model.base_url)
            mock_ensure.assert_called_once()
            runtime_settings = mock_ensure.call_args.args[0]
            assert mock_ensure.call_args.kwargs["persisted_settings"] is persisted
            assert runtime_settings is not persisted

            # CLI overrides live ONLY on runtime_settings.
            assert runtime_settings.model.name == "qwen3:32b"
            assert runtime_settings.model.reasoning_effort == "high"
            assert runtime_settings.model.context_window == 32768
            assert runtime_settings.runtime.builtin_tool_timeout == 40
            assert runtime_settings.runtime.allow_traversal is True
            assert runtime_settings.runtime.language == "es"

            # Persisted settings from disk remain untouched.
            assert persisted.model.name == "disk-model:7b"
            assert persisted.model.reasoning_effort == "default"
            assert persisted.model.context_window == 10000
            assert persisted.runtime.builtin_tool_timeout == 30
            assert persisted.runtime.allow_traversal is False
            assert persisted.runtime.language == ""

            mock_runtime_cls.assert_called_once_with(
                settings=runtime_settings,
                persisted_settings=persisted,
                yolo_mode=False,
                stealth_mode=False,
            )
            mock_repl_cls.assert_called_once()
            mock_asyncio_run.assert_called_once()

    def test_main_prompt_flow_passes_persisted_settings(self) -> None:
        persisted = Settings()
        with (
            patch("sys.argv", ["ollama-agent", "-p", "hello world"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.load_settings", return_value=persisted),
            patch("ollama_agent.main.check_ollama_version", return_value="0.34.3") as mock_check_version,
            patch("ollama_agent.main.ensure_model_configured") as mock_ensure,
            patch("ollama_agent.main.run_prompt_session") as mock_prompt_session,
        ):
            main()
            mock_check_version.assert_called_once_with(persisted.model.base_url)
            mock_ensure.assert_called_once_with(ANY, console=ANY, persisted_settings=persisted)
            mock_prompt_session.assert_called_once()
            assert mock_prompt_session.call_args.args[0].prompt == "hello world"
            assert mock_prompt_session.call_args.kwargs["persisted_settings"] is persisted

    def test_main_model_capability_and_context_window_errors_exit(self) -> None:
        with (
            patch("sys.argv", ["ollama-agent"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.Console"),
            patch("ollama_agent.main.load_settings", return_value=Settings()),
            patch("ollama_agent.main.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.main.ensure_model_configured", side_effect=ModelCapabilityError("Model unsupported")),
            pytest.raises(SystemExit) as cm1,
        ):
            main()
        assert cm1.value.code == 1

        with (
            patch("sys.argv", ["ollama-agent"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.Console"),
            patch("ollama_agent.main.load_settings", return_value=Settings()),
            patch("ollama_agent.main.check_ollama_version", return_value="0.34.3"),
            patch("ollama_agent.main.ensure_model_configured"),
            patch("ollama_agent.main.AgentRuntime", side_effect=ModelContextWindowError("Invalid context window")),
            pytest.raises(SystemExit) as cm2,
        ):
            main()
        assert cm2.value.code == 1

    def test_main_ollama_version_and_connection_errors_exit(self) -> None:
        mock_console = MagicMock()
        err_msg = "Ollama version 0.33.0 is lower than required 0.34.3. Please update your Ollama installation."
        with (
            patch("sys.argv", ["ollama-agent"]),
            patch("ollama_agent.main.set_locale"),
            patch("ollama_agent.main.Console", return_value=mock_console),
            patch("ollama_agent.main.load_settings", return_value=Settings()),
            patch("ollama_agent.main.check_ollama_version", side_effect=ModelCapabilityError(err_msg)),
            patch("ollama_agent.main.ensure_model_configured") as mock_ensure,
            pytest.raises(SystemExit) as cm,
        ):
            main()
        assert cm.value.code == 1
        mock_ensure.assert_not_called()
        printed = mock_console.print.call_args[0][0]
        assert "0.33.0" in printed
        assert "0.34.3" in printed

    def test_main_help_localization(self) -> None:
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["ollama-agent", "-l", "es", "--help"]),
            patch("sys.stdout", stdout),
            pytest.raises(SystemExit) as cm,
        ):
            main()
        assert cm.value.code == 0
        assert "Agente de IA" in stdout.getvalue()

    def test_handle_subcommand_lazy_context_initialization(self) -> None:
        """Commands like mcp list / session list / agents list must not construct task/skill/rag managers."""
        parser = create_argument_parser()
        settings = Settings()

        with (
            patch("ollama_agent.interfaces.commands.dispatch.TasksContext") as mock_task_ctx,
            patch("ollama_agent.interfaces.commands.dispatch.SkillManager") as mock_skill_mgr,
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager") as mock_rag_mgr,
            patch("ollama_agent.interfaces.commands.dispatch.list_mcp_servers", AsyncMock()) as mock_mcp,
            patch("ollama_agent.interfaces.commands.dispatch.list_sessions") as mock_sess,
            patch("ollama_agent.interfaces.commands.dispatch.list_subagents") as mock_agents,
        ):
            handle_subcommand(parser.parse_args(["mcp", "list"]), settings)
            mock_mcp.assert_awaited_once_with(ANY, settings=settings)

            handle_subcommand(parser.parse_args(["session", "list"]), settings)
            mock_sess.assert_called_once_with(ANY)

            handle_subcommand(parser.parse_args(["agents", "list"]), settings)
            mock_agents.assert_called_once_with(ANY, settings=settings)

            mock_task_ctx.assert_not_called()
            mock_skill_mgr.assert_not_called()
            mock_rag_mgr.assert_not_called()

    def test_cli_rag_add_file_and_directory_and_aclose_on_same_loop(self) -> None:
        parser = create_argument_parser()
        loops: list[asyncio.AbstractEventLoop] = []

        async def fake_add_file(_ctx: object, _path: str) -> None:
            loops.append(asyncio.get_running_loop())

        async def fake_aclose() -> None:
            loops.append(asyncio.get_running_loop())

        mock_mgr = MagicMock()
        mock_mgr.aclose = AsyncMock(side_effect=fake_aclose)

        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_file", AsyncMock(side_effect=fake_add_file)) as af,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_directory", AsyncMock()) as ad,
        ):
            handle_subcommand(parser.parse_args(["rag", "add", "docs_db", "file.md"]), Settings())
            mock_load.assert_awaited_once_with(ANY, "docs_db")
            af.assert_awaited_once_with(ANY, "file.md")
            ad.assert_not_awaited()

        assert len(loops) == 2
        assert loops[0] is loops[1]

        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load_dir,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_file", AsyncMock()) as af2,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_directory", AsyncMock(return_value=True)) as ad2,
        ):
            handle_subcommand(parser.parse_args(["rag", "add", "docs_db", "./docs", "--dir"]), Settings())
            mock_load_dir.assert_awaited_once_with(ANY, "docs_db")
            af2.assert_not_awaited()
            ad2.assert_awaited_once_with(ANY, "./docs", prune=False)

        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load_prune,
            patch(
                "ollama_agent.interfaces.commands.dispatch.add_rag_directory", AsyncMock(return_value=True)
            ) as ad_prune,
        ):
            handle_subcommand(parser.parse_args(["rag", "add", "docs_db", "./docs", "--dir", "--prune"]), Settings())
            mock_load_prune.assert_awaited_once_with(ANY, "docs_db")
            ad_prune.assert_awaited_once_with(ANY, "./docs", prune=True)

        # --prune without --dir raises RAGError -> CLI exits 1 after closing RAGManager.
        mock_mgr.aclose.reset_mock()
        args_bad_prune = parser.parse_args(["rag", "add", "docs_db", "file.md", "--prune"])
        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load_bad,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_file", AsyncMock()) as af_bad,
            patch("sys.stdout", new_callable=io.StringIO),
            pytest.raises(SystemExit) as cm_prune,
        ):
            handle_subcommand(args_bad_prune, Settings())
        assert cm_prune.value.code == 1
        mock_load_bad.assert_not_awaited()
        af_bad.assert_not_awaited()
        mock_mgr.aclose.assert_awaited_once()

        # Total directory indexing failure returns False -> CLI exits 1 after closing RAGManager.
        mock_mgr.aclose.reset_mock()
        args_fail = parser.parse_args(["rag", "add", "docs_db", "./docs", "--dir"])
        settings_fail = Settings()
        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load_fail,
            patch("ollama_agent.interfaces.commands.dispatch.add_rag_directory", AsyncMock(return_value=False)),
            pytest.raises(SystemExit) as cm,
        ):
            handle_subcommand(args_fail, settings_fail)
        assert cm.value.code == 1
        mock_load_fail.assert_awaited_once_with(ANY, "docs_db")
        mock_mgr.aclose.assert_awaited_once()

    def test_cli_rag_list_create_delete_files_remove_await_async_handlers(self) -> None:
        parser = create_argument_parser()
        mock_mgr = MagicMock()
        mock_mgr.aclose = AsyncMock()

        with (
            patch("ollama_agent.interfaces.commands.dispatch.RAGManager", return_value=mock_mgr),
            patch("ollama_agent.interfaces.commands.dispatch.list_rag_databases", AsyncMock()) as mock_list,
            patch("ollama_agent.interfaces.commands.dispatch.create_rag_database", AsyncMock()) as mock_create,
            patch("ollama_agent.interfaces.commands.dispatch.delete_rag_database", AsyncMock()) as mock_delete,
            patch("ollama_agent.interfaces.commands.dispatch.load_rag_database", AsyncMock()) as mock_load,
            patch("ollama_agent.interfaces.commands.dispatch.list_rag_files", AsyncMock()) as mock_files,
            patch("ollama_agent.interfaces.commands.dispatch.remove_rag_source", AsyncMock()) as mock_remove,
        ):
            handle_subcommand(parser.parse_args(["rag", "list"]), Settings())
            mock_list.assert_awaited_once_with(ANY)

            handle_subcommand(parser.parse_args(["rag", "create", "kb"]), Settings())
            mock_create.assert_awaited_once_with(ANY, "kb")

            handle_subcommand(parser.parse_args(["rag", "delete", "kb"]), Settings())
            mock_delete.assert_awaited_once_with(ANY, "kb")

            handle_subcommand(parser.parse_args(["rag", "files", "kb"]), Settings())
            mock_load.assert_awaited_once_with(ANY, "kb")
            mock_files.assert_awaited_once_with(ANY)

            mock_load.reset_mock()
            handle_subcommand(parser.parse_args(["rag", "remove", "kb", "src/app.py"]), Settings())
            mock_load.assert_awaited_once_with(ANY, "kb")
            mock_remove.assert_awaited_once_with(ANY, "src/app.py")

        assert mock_mgr.aclose.await_count == 5

    def test_cli_session_export_is_offline_and_exits_nonzero_on_failure(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(["session", "export", "sess-123", "-o", "export.md"])
        settings = Settings()

        with (
            patch("ollama_agent.interfaces.commands.dispatch.AgentRuntime") as mock_runtime_cls,
            patch(
                "ollama_agent.interfaces.commands.dispatch.export_session",
                AsyncMock(return_value=Path("export.md")),
            ) as mock_export,
        ):
            handle_subcommand(args, settings)
            mock_runtime_cls.assert_not_called()
            mock_export.assert_awaited_once_with(ANY, None, "sess-123", output_path="export.md")

        # When export_session returns None (not found / write failed), CLI must exit 1.
        with (
            patch(
                "ollama_agent.interfaces.commands.dispatch.export_session",
                AsyncMock(return_value=None),
            ) as mock_export_fail,
            pytest.raises(SystemExit) as cm,
        ):
            handle_subcommand(args, settings)
        assert cm.value.code == 1
        mock_export_fail.assert_awaited_once_with(ANY, None, "sess-123", output_path="export.md")

    def test_cli_session_search_and_delete_exit_codes(self) -> None:
        parser = create_argument_parser()
        settings = Settings()

        with patch("ollama_agent.interfaces.commands.dispatch.search_sessions") as mock_search:
            handle_subcommand(parser.parse_args(["session", "search", "fastapi"]), settings)
            mock_search.assert_called_once_with(ANY, "fastapi")

        with patch("ollama_agent.interfaces.commands.dispatch.delete_session", return_value="session-123") as mock_del:
            handle_subcommand(parser.parse_args(["session", "delete", "session-123"]), settings)
            mock_del.assert_called_once_with(ANY, "session-123")

        args_bogus = parser.parse_args(["session", "delete", "bogus"])
        with (
            patch("ollama_agent.interfaces.commands.dispatch.delete_session", return_value=None) as mock_del_fail,
            pytest.raises(SystemExit) as cm,
        ):
            handle_subcommand(args_bogus, settings)
        assert cm.value.code == 1
        mock_del_fail.assert_called_once_with(ANY, "bogus")

    def test_cli_skill_create_parsing_dispatch_and_rejects_name_flag(self) -> None:
        parser = create_argument_parser()
        args = parser.parse_args(
            [
                "skill",
                "create",
                "git-helper",
                "--description",
                "Assists with git",
                "--instructions",
                "Run git status",
            ]
        )
        assert args.command == "skill"
        assert args.subcommand == "create"
        assert args.name == "git-helper"
        assert not args.force
        assert not hasattr(args, "skill_id")

        with (
            patch("ollama_agent.interfaces.commands.dispatch.SkillManager"),
            patch("ollama_agent.interfaces.commands.dispatch.create_skill") as mock_create,
        ):
            asyncio.run(dispatch_cli_subcommand(args, recording_console(), Settings()))
            mock_create.assert_called_once_with(
                ANY,
                "git-helper",
                description="Assists with git",
                instructions="Run git status",
                force=False,
            )

        args_force = parser.parse_args(
            [
                "skill",
                "create",
                "git-helper",
                "--description",
                "Updated",
                "--instructions",
                "Step 1",
                "--force",
            ]
        )
        with (
            patch("ollama_agent.interfaces.commands.dispatch.SkillManager"),
            patch("ollama_agent.interfaces.commands.dispatch.create_skill") as mock_create_force,
        ):
            asyncio.run(dispatch_cli_subcommand(args_force, recording_console(), Settings()))
            mock_create_force.assert_called_once_with(
                ANY,
                "git-helper",
                description="Updated",
                instructions="Step 1",
                force=True,
            )

        with patch("sys.stderr", new_callable=io.StringIO), pytest.raises(SystemExit) as cm:
            parser.parse_args(
                [
                    "skill",
                    "create",
                    "git-helper",
                    "--name",
                    "Git Helper",
                    "--description",
                    "Assists with git",
                    "--instructions",
                    "Run git status",
                ]
            )
        assert cm.value.code == 2

    def test_cli_task_list_run_and_validation_error(self) -> None:
        parser = create_argument_parser()
        settings = Settings()

        with (
            patch("ollama_agent.interfaces.commands.dispatch.TasksContext") as mock_ctx_cls,
            patch("ollama_agent.interfaces.commands.dispatch.list_tasks") as mock_list,
        ):
            handle_subcommand(parser.parse_args(["task", "list"]), settings)
            mock_list.assert_called_once_with(mock_ctx_cls.return_value)

        args_run = parser.parse_args(
            ["task", "run", "my-task", "file=app.py", "--var", "mode=fast", "-y", "-s", "--rag", "kb", "-m", "m1"]
        )
        with (
            patch("ollama_agent.interfaces.commands.dispatch.TasksContext") as mock_ctx_cls,
            patch("ollama_agent.interfaces.commands.dispatch.run_task", AsyncMock()) as mock_run_task,
        ):
            handle_subcommand(args_run, settings)
            mock_run_task.assert_awaited_once_with(
                mock_ctx_cls.return_value,
                "my-task",
                variables={"file": "app.py", "mode": "fast"},
                yolo=True,
                stealth=True,
                rag="kb",
                preserve_model=True,
                preserve_effort=False,
            )

        args_invalid = parser.parse_args(["task", "run", "my-task", "invalid_var"])
        with (
            patch("sys.stdout", new_callable=io.StringIO),
            patch("sys.stderr", new_callable=io.StringIO),
            pytest.raises(SystemExit) as cm,
        ):
            handle_subcommand(args_invalid, settings)
        assert cm.value.code == 1

    def test_run_prompt_session_without_and_with_rag(self) -> None:
        runtime_settings = Settings()
        persisted_settings = Settings()
        args = argparse.Namespace(command=None, prompt="hello world", yolo=True, stealth=True, rag=None)

        with (
            patch("ollama_agent.interfaces.cli.run_non_interactive", AsyncMock(return_value=True)) as mock_run,
            patch("ollama_agent.agent.agent.AgentRuntime.reload", AsyncMock()) as mock_reload,
            patch("ollama_agent.interfaces.cli.open_rag_session") as mock_open_rag,
        ):
            run_prompt_session(args, runtime_settings, persisted_settings=persisted_settings)
            mock_open_rag.assert_not_called()
            mock_reload.assert_not_awaited()
            mock_run.assert_awaited_once()
            runtime_arg, prompt_arg = mock_run.call_args.args
            assert prompt_arg == "hello world"
            assert runtime_arg.settings is runtime_settings
            assert runtime_arg.persisted_settings is persisted_settings
            assert runtime_arg.yolo_mode is True
            assert runtime_arg.stealth_mode is True

        # Non-zero exit when run_non_interactive reports failure.
        with (
            patch("ollama_agent.interfaces.cli.run_non_interactive", AsyncMock(return_value=False)),
            pytest.raises(SystemExit) as cm,
        ):
            run_prompt_session(args, runtime_settings)
        assert cm.value.code == 1

        # With --rag: delegates RAG lifecycle to open_rag_session with no redundant reload.
        rag_events: list[str] = []

        @contextlib.asynccontextmanager
        async def fake_open_rag(cfg: Settings, db_name: str) -> AsyncIterator[MagicMock]:
            assert cfg is runtime_settings
            assert db_name == "my_db"
            rag_events.append("enter")
            try:
                yield MagicMock()
            finally:
                rag_events.append("exit")

        args_rag = argparse.Namespace(command=None, prompt="query with rag", yolo=False, stealth=False, rag="my_db")
        with (
            patch("ollama_agent.interfaces.cli.open_rag_session", side_effect=fake_open_rag) as mock_open_rag_2,
            patch("ollama_agent.interfaces.cli.run_non_interactive", AsyncMock(return_value=True)) as mock_run_rag,
            patch("ollama_agent.agent.agent.AgentRuntime.reload", AsyncMock()) as mock_reload_rag,
        ):
            run_prompt_session(args_rag, runtime_settings, persisted_settings=persisted_settings)
            mock_open_rag_2.assert_called_once_with(runtime_settings, "my_db")
            mock_reload_rag.assert_not_awaited()
            mock_run_rag.assert_awaited_once()
            assert mock_run_rag.call_args.args[1] == "query with rag"
            assert rag_events == ["enter", "exit"]

        # KeyboardInterrupt propagates out to main() (which exits 130 uniformly).
        with (
            patch("ollama_agent.interfaces.cli.run_non_interactive", AsyncMock(side_effect=KeyboardInterrupt)),
            pytest.raises(KeyboardInterrupt),
        ):
            run_prompt_session(args, runtime_settings)


if __name__ == "__main__":
    unittest.main()

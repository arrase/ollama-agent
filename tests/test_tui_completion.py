"""Tests for slash command completion, @-mention file completion, and autocomplete UI."""

from __future__ import annotations

import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from conftest import make_mock_runtime
from textual import events
from textual.widgets import OptionList

from ollama_agent.interfaces.tui import OllamaREPL
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.completion import (
    AT_MENTION_RE,
    _get_cached_models,
    _list_models_sync,
    _model_cache,
    _model_refresh_inflight,
    file_completions,
    is_exact_completion_match,
    slash_completions,
)
from ollama_agent.interfaces.tui.widgets import ReplInput
from ollama_agent.settings.config import SAMPLING_PARAM_BOUNDS, Settings


class TestCompletionUnit(unittest.TestCase):
    """Unit tests for file_completions, slash_completions, and model cache."""

    def setUp(self) -> None:
        _model_cache.clear()
        _model_refresh_inflight.clear()

    def tearDown(self) -> None:
        _model_cache.clear()
        _model_refresh_inflight.clear()

    def test_file_completions_subdirectory_dotfiles_and_excludes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / ".env").write_text("SECRET=1", encoding="utf-8")
            (root / ".gitignore").write_text("*.pyc", encoding="utf-8")
            (root / "README.md").write_text("# hi", encoding="utf-8")

            subdir = root / "src"
            subdir.mkdir()
            (subdir / "main.py").write_text("print(1)", encoding="utf-8")
            (subdir / "other.py").write_text("print(2)", encoding="utf-8")
            (subdir / ".hidden").write_text("x", encoding="utf-8")

            for noisy in (".git", ".venv", "venv", "node_modules", "__pycache__", "build", "dist"):
                d = root / noisy
                d.mkdir()
                (d / "noise.txt").write_text("ignore", encoding="utf-8")

            with patch("pathlib.Path.cwd", return_value=root):
                # Subdirectory prefix
                sub_paths = [p for p, _ in file_completions("src/m")]
                assert "src/main.py" in sub_paths
                assert "src/other.py" not in sub_paths

                # Root dotfile completion via "@."
                dot_paths = [p for p, _ in file_completions(".")]
                assert ".env" in dot_paths
                assert ".gitignore" in dot_paths
                assert ".git/" not in dot_paths
                assert ".venv/" not in dot_paths

                # Subdirectory dotfile completion via "@src/."
                sub_dot_paths = [p for p, _ in file_completions("src/.")]
                assert "src/.hidden" in sub_dot_paths

                # Excluded directories are never surfaced or traversed
                all_paths = [p for p, _ in file_completions("", max_completions=50)]
                assert "README.md" in all_paths
                assert "src/" in all_paths
                for noisy in (".git/", ".venv/", "venv/", "node_modules/", "__pycache__/", "build/", "dist/"):
                    assert noisy not in all_paths
                assert not any("noise.txt" in p for p in all_paths)

                # Leading "/" and traversing into excluded dirs return empty
                assert list(file_completions("/")) == []
                assert list(file_completions("/etc/passwd")) == []
                assert list(file_completions(".git/")) == []
                assert list(file_completions(".git/n")) == []
                assert list(file_completions("node_modules/")) == []

    def test_file_completions_skips_symlinks_escaping_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            secret_file = outer / "secret.txt"
            secret_file.write_text("top-secret", encoding="utf-8")
            outside_dir = outer / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "leak.txt").write_text("leak", encoding="utf-8")

            workspace = outer / "workspace"
            workspace.mkdir()
            (workspace / "local.txt").write_text("ok", encoding="utf-8")
            (workspace / "escape_file.txt").symlink_to(secret_file)
            (workspace / "escape_dir").symlink_to(outside_dir)
            (workspace / "inside_link.txt").symlink_to(workspace / "local.txt")

            with patch("pathlib.Path.cwd", return_value=workspace):
                entries = [p for p, _ in file_completions("")]
                assert "local.txt" in entries
                assert "inside_link.txt" in entries
                assert "escape_file.txt" not in entries
                assert "escape_dir/" not in entries
                assert list(file_completions("escape_dir/")) == []

    def test_rag_completion_is_read_only_without_disk_or_global_side_effects(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_rag_dir = Path(tmpdir) / "nonexistent_rag"
            settings = Settings()
            settings.rag.rag_dir = str(missing_rag_dir)
            repl = OllamaREPL(runtime=make_mock_runtime(settings=settings))

            # Must NOT create directory or initialize _rag_ctx / global RAGManager
            assert slash_completions("/rag load ", repl, ()) == []
            assert not missing_rag_dir.exists()
            assert repl._rag_ctx is None

            # When directories exist, lists them read-only without initializing _rag_ctx
            (missing_rag_dir / "docs-db").mkdir(parents=True)
            (missing_rag_dir / "code-db").mkdir(parents=True)
            (missing_rag_dir / "not-a-dir.txt").write_text("x", encoding="utf-8")

            comps = slash_completions("/rag load ", repl, ())
            assert [c for c, _ in comps] == ["/rag load code-db", "/rag load docs-db"]
            assert repl._rag_ctx is None

    def test_case_insensitive_and_multispace_slash_completions(self) -> None:
        runtime = make_mock_runtime()
        runtime.model.show_info = MagicMock(thinking={"values": ["low", "high", "max"], "default": "max"})
        repl = OllamaREPL(runtime=runtime)

        root_upper = [cmd for cmd, _ in slash_completions("/MO", repl, ())]
        assert root_upper == ["/model"]

        sub_upper = [cmd for cmd, _ in slash_completions("/TASK  R", repl, ())]
        assert sub_upper == ["/task run"]

        # Registry-synced subcommands (/effort list/set, /mcp status, /queue list, /context list)
        mcp_subs = [cmd for cmd, _ in slash_completions("/mcp ", repl, ())]
        assert "/mcp list" in mcp_subs
        assert "/mcp status" in mcp_subs
        assert "/mcp reload" in mcp_subs

        ctx_subs = [cmd for cmd, _ in slash_completions("/context ", repl, ())]
        assert ctx_subs == ["/context list", "/context set"]

        rag_subs = [cmd for cmd, _ in slash_completions("/rag ", repl, ())]
        assert "/rag files" in rag_subs
        assert "/rag remove" in rag_subs

        effort_comps = {cmd: text.plain for cmd, text in slash_completions("/effort ", repl, ())}
        assert "/effort list" in effort_comps
        assert "/effort set" in effort_comps
        assert "/effort default" in effort_comps
        assert "(model default)" in effort_comps["/effort default"]
        assert "/effort max" in effort_comps
        assert "(default)" in effort_comps["/effort max"]
        assert "/effort low" in effort_comps
        assert "/effort high" in effort_comps

        effort_set_comps = [cmd for cmd, _ in slash_completions("/effort set ", repl, ())]
        assert "/effort set default" in effort_set_comps
        assert "/effort set high" in effort_set_comps

        # Non-sequence thinking["values"] (e.g. None or str) must not crash effort completion
        for bad_values in (None, "invalid"):
            with self.subTest(bad_values=bad_values):
                runtime.model.show_info = MagicMock(thinking={"values": bad_values, "default": "low"})
                assert [cmd for cmd, _ in slash_completions("/effort set ", repl, ())] == ["/effort set default"]

        # /params set completes all SAMPLING_PARAM_BOUNDS with low..high metadata
        param_comps = {cmd: text.plain for cmd, text in slash_completions("/params set ", repl, ())}
        for name, (low, high) in SAMPLING_PARAM_BOUNDS.items():
            key = f"/params set {name}"
            assert key in param_comps
            assert f"{low}..{high}" in param_comps[key]
        assert [cmd for cmd, _ in slash_completions("/params set TEMP", repl, ())] == ["/params set temperature"]

    def test_model_cache_does_not_cache_empty_on_transient_error_and_refreshes_stale(self) -> None:
        mock_m1 = MagicMock(model="qwen3:8b", size=4 * 1024**3)
        mock_m2 = MagicMock(model="gemma4:26b", size=8 * 1024**3)
        url = "http://transient:11434"

        # 1. Transient failure must NOT poison _model_cache with [] for 10s
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            side_effect=OSError("Connection refused"),
        ):
            assert _get_cached_models(url) == []
            for _ in range(40):
                if url not in _model_refresh_inflight:
                    break
                time.sleep(0.005)
            assert url not in _model_cache

        # 2. Subsequent call retries immediately once Ollama recovers
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            return_value=[mock_m1],
        ):
            _get_cached_models(url)
            for _ in range(40):
                if url in _model_cache:
                    break
                time.sleep(0.005)
            assert _model_cache[url][1] == [mock_m1]

        # 3. Stale cache returns previous list immediately and refreshes in background
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            return_value=[mock_m2],
        ):
            _model_cache[url] = (time.monotonic() - 20.0, [mock_m1])
            assert _get_cached_models(url) == [mock_m1]
            for _ in range(40):
                if _model_cache[url][1] == [mock_m2]:
                    break
                time.sleep(0.005)
            assert _model_cache[url][1] == [mock_m2]

        # 4. Stale refresh failure preserves the previously cached models
        with patch(
            "ollama_agent.interfaces.tui.completion._list_models_sync",
            side_effect=OSError("Temporary blip"),
        ):
            _model_cache[url] = (time.monotonic() - 20.0, [mock_m2])
            assert _get_cached_models(url) == [mock_m2]
            for _ in range(40):
                if url not in _model_refresh_inflight:
                    break
                time.sleep(0.005)
            assert _model_cache[url][1] == [mock_m2]

    @patch("ollama.Client")
    def test_list_models_sync_passes_host_and_timeout(self, mock_client_cls: MagicMock) -> None:
        mock_client = MagicMock()
        models_list = [MagicMock(model="gemma4:26b"), MagicMock(model="qwen3:32b")]
        mock_client.list.return_value = MagicMock(models=models_list)
        mock_client_cls.return_value = mock_client

        result = _list_models_sync("http://ollama.local:11434")
        mock_client_cls.assert_called_once_with(host="http://ollama.local:11434", timeout=2.0)
        mock_client.list.assert_called_once_with()
        mock_client.close.assert_called_once_with()
        assert result == models_list

    def test_is_exact_completion_match_and_at_mention_delimiters(self) -> None:
        assert is_exact_completion_match("/model", "/model")
        assert is_exact_completion_match("/MODEL", "/model")
        assert is_exact_completion_match("  /TASK   RUN  ", "/task run")
        assert is_exact_completion_match("Review @src/main.py", "src/main.py")
        assert is_exact_completion_match("@README.md", "README.md")
        assert not is_exact_completion_match("Review @src/ma", "src/main.py")
        assert not is_exact_completion_match("Review @src/", "src/")
        assert not is_exact_completion_match('Review @"my file.txt', "my file.txt")

        # Closing delimiters terminate bare @-mentions
        assert AT_MENTION_RE.search("(@README.md)") is None
        assert AT_MENTION_RE.search("[@README.md]") is None
        assert AT_MENTION_RE.search("{@README.md}") is None
        open_match = AT_MENTION_RE.search("(@README.md")
        assert open_match is not None
        assert open_match.group(3) == "README.md"


class TestAutocompleteUI(unittest.IsolatedAsyncioTestCase):
    """Pilot tests for autocomplete popup interaction, clicking, quoting, and cursor placement."""

    def setUp(self) -> None:
        _model_cache.clear()
        _model_refresh_inflight.clear()

    def tearDown(self) -> None:
        _model_cache.clear()
        _model_refresh_inflight.clear()

    async def test_slash_and_subcommand_completions_and_mouse_click(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test() as pilot:
            autolist = app.query_one("#autocomplete-list", OptionList)
            inp = app.query_one(ReplInput)
            assert not autolist.display

            app.update_autocomplete("/m")
            assert autolist.display
            assert autolist.option_count == 2  # /model, /mcp

            # Clicking an option in #autocomplete-list accepts it and returns focus to ReplInput
            autolist.focus()
            autolist.post_message(OptionList.OptionSelected(autolist, autolist.get_option_at_index(0), 0))
            await pilot.pause()
            assert inp.text == "/model "
            assert app.focused is inp

            app.update_autocomplete("/")
            all_ids = {autolist.get_option_at_index(i).id for i in range(autolist.option_count)}
            assert "/clear" in all_ids
            assert "/quit" in all_ids

            app.update_autocomplete("/task ")
            assert autolist.option_count == 4
            app.update_autocomplete("/session ")
            assert autolist.option_count == 7
            app.update_autocomplete("/agents ")
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/agents list "

            app.update_autocomplete("/queue ")
            assert autolist.option_count == 5  # list, clear, rm, remove, delete
            app.accept_completion(0)
            assert inp.text == "/queue list "

            app.update_autocomplete("/session sea")
            assert autolist.option_count == 1
            app.accept_completion(0)
            assert inp.text == "/session search "

            app.hide_autocomplete()
            assert not autolist.display

    async def test_dynamic_entity_and_model_completions(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        mock_task = MagicMock(title="My Test Task")
        mock_skill = MagicMock(name="test-skill", description="My test skill description")

        with (
            patch.object(repl.task_ctx.task_manager, "list_all", return_value=[("test-task", mock_task)]),
            patch.object(repl.skills_ctx.skill_manager, "list_all", return_value=[("test-skill", mock_skill)]),
            patch.object(repl, "list_rag_database_names", return_value=["docs-db"]),
        ):
            app = OllamaAgentApp(repl)
            async with app.run_test() as pilot:
                autolist = app.query_one("#autocomplete-list", OptionList)
                inp = app.query_one(ReplInput)

                app.update_autocomplete("/task run ")
                assert autolist.option_count == 1
                app.accept_completion(0)
                assert inp.text == "/task run test-task "

                app.update_autocomplete("/skill show ")
                assert autolist.option_count == 1
                app.accept_completion(0)
                assert inp.text == "/skill show test-skill "

                app.update_autocomplete("/rag load ")
                assert autolist.option_count == 1
                app.accept_completion(0)
                assert inp.text == "/rag load docs-db "

                with patch(
                    "ollama_agent.interfaces.tui.completion.get_available_sessions",
                    return_value=[{"thread_id": "session-12345678", "steps": 5}],
                ):
                    app.update_autocomplete("/session resume ")
                    assert autolist.option_count == 1
                    app.accept_completion(0)
                    assert inp.text == "/session resume session-12345678 "

                    app.update_autocomplete("/session resume nonexistent")
                    assert not autolist.display

                # Background model refresh automatically repopulates popup when ready
                mock_m1 = MagicMock(model="llama3.2:latest", size=4 * 1024**3)
                mock_m2 = MagicMock(model="mistral:latest", size=5 * 1024**3)
                with patch("ollama_agent.interfaces.tui.completion._list_models_sync", return_value=[mock_m1, mock_m2]):
                    inp.text = "/model set "
                    await pilot.pause()
                    await asyncio.sleep(0.02)
                    await pilot.pause()
                    assert autolist.display
                    assert autolist.option_count == 2

                    app.update_autocomplete("/model set llam")
                    assert autolist.option_count == 1
                    app.accept_completion(0)
                    assert inp.text == "/model set llama3.2:latest "

    async def test_multiline_mention_cursor_directory_traversal_and_delimiter_quoting(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test():
            inp = app.query_one(ReplInput)

            # 1. Multiline prompt: cursor lands on line 1 end, NOT line 0!
            inp.text = "First line context\nInspect @src/m"
            with patch("ollama_agent.interfaces.tui.app.file_completions", return_value=[("src/main.py", "1.2 KB")]):
                app.update_autocomplete(inp.text)
                app.accept_completion(0)
                assert inp.text == "First line context\nInspect @src/main.py "
                assert inp.cursor_location == (1, len("Inspect @src/main.py "))

            # 2. Directory completion omits trailing space so user can keep traversing
            inp.text = "Check @sr"
            with patch(
                "ollama_agent.interfaces.tui.app.file_completions",
                side_effect=[[("src/", "dir")], [("src/app.py", "2.0 KB")]],
            ):
                app.update_autocomplete(inp.text)
                app.accept_completion(0)
                assert inp.text == "Check @src/"
                assert app.query_one("#autocomplete-list", OptionList).display

            # 3. Paths with spaces OR bare-mention delimiters get quoted
            for special in ("my file.txt", "notes(1).md", "arr[0].py", "a,b.csv", "it's.txt"):
                with self.subTest(special=special):
                    inp.text = "Open @f"
                    with patch("ollama_agent.interfaces.tui.app.file_completions", return_value=[(special, "1.0 KB")]):
                        app.update_autocomplete(inp.text)
                        app.accept_completion(0)
                        assert inp.text == f'Open @"{special}" '

    async def test_enter_submits_exact_slash_and_exact_at_mention_without_double_enter(self) -> None:
        repl = OllamaREPL(runtime=make_mock_runtime())
        app = OllamaAgentApp(repl)
        async with app.run_test() as pilot:
            inp = app.query_one(ReplInput)
            autolist = app.query_one("#autocomplete-list", OptionList)

            # Complete no-arg command -> popup stays hidden
            inp.text = "/cl"
            app.update_autocomplete("/cl")
            app.accept_completion(0)
            await pilot.pause()
            assert inp.text == "/clear"
            assert not autolist.display

            # Exact slash command submits on single Enter
            inp.text = "/model"
            app.update_autocomplete("/model")
            assert autolist.display
            with patch.object(inp, "post_message") as mock_post:
                inp.on_key(events.Key("enter", "\r"))
                assert not autolist.display
                mock_post.assert_called_once()
                submitted = mock_post.call_args[0][0]
                assert isinstance(submitted, ReplInput.Submitted)
                assert submitted.value == "/model"

            # Exact @-mention submits on single Enter without requiring a second Enter
            inp.text = "Review @README.md"
            with patch("ollama_agent.interfaces.tui.app.file_completions", return_value=[("README.md", "1.0 KB")]):
                app.update_autocomplete(inp.text)
                assert autolist.display
                with patch.object(inp, "post_message") as mock_post:
                    inp.on_key(events.Key("enter", "\r"))
                    assert not autolist.display
                    mock_post.assert_called_once()
                    submitted = mock_post.call_args[0][0]
                    assert isinstance(submitted, ReplInput.Submitted)
                    assert submitted.value == "Review @README.md"

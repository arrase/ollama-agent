from __future__ import annotations

import subprocess
import unittest
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from conftest import make_mock_repl
from textual import events

from ollama_agent.interfaces.clipboard import (
    ClipboardError,
    _get_win32_libs,
    copy_to_system_clipboard,
    copy_to_system_clipboard_async,
    get_system_clipboard,
)
from ollama_agent.interfaces.tui.app import OllamaAgentApp
from ollama_agent.interfaces.tui.widgets import UserMessage


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> MagicMock:
    proc = MagicMock()
    proc.returncode = returncode
    proc.stdout = stdout
    proc.stderr = stderr
    return proc


@contextmanager
def _mock_win32_clipboard(
    *,
    open_result: int | Sequence[int] = 1,
    empty_result: int = 1,
    global_alloc: int = 12345,
    global_lock: int = 67890,
    set_data: int = 12345,
    get_data: int = 12345,
) -> Iterator[tuple[MagicMock, MagicMock, MagicMock, MagicMock]]:
    mock_u32 = MagicMock()
    mock_k32 = MagicMock()
    if isinstance(open_result, int):
        mock_u32.OpenClipboard.return_value = open_result
    else:
        mock_u32.OpenClipboard.side_effect = list(open_result)
    mock_u32.EmptyClipboard.return_value = empty_result
    mock_u32.SetClipboardData.return_value = set_data
    mock_u32.GetClipboardData.return_value = get_data
    mock_k32.GlobalAlloc.return_value = global_alloc
    mock_k32.GlobalLock.return_value = global_lock

    def _win_dll(name: str) -> MagicMock:
        return mock_u32 if name == "user32" else mock_k32

    _get_win32_libs.cache_clear()
    try:
        with (
            patch("sys.platform", "win32"),
            patch("ctypes.WinDLL", create=True, side_effect=_win_dll) as mock_win_dll,
            patch("ollama_agent.interfaces.clipboard.time.sleep") as mock_sleep,
        ):
            yield mock_u32, mock_k32, mock_win_dll, mock_sleep
    finally:
        _get_win32_libs.cache_clear()


class TestClipboard(unittest.TestCase):
    """Unit tests for system clipboard utilities."""

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", return_value=_proc())
    def test_copy_darwin(self, mock_run: MagicMock) -> None:
        copy_to_system_clipboard("hello mac")
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["pbcopy"]
        assert kwargs["input"] == b"hello mac"
        assert kwargs["stdout"] == subprocess.DEVNULL
        assert kwargs["stderr"] == subprocess.DEVNULL

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", return_value=_proc(returncode=1))
    def test_copy_darwin_failure_raises(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            copy_to_system_clipboard("hello mac")

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["pbcopy"], timeout=3.0))
    def test_copy_timeout_raises_clipboard_error(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            copy_to_system_clipboard("hello mac")

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", side_effect=OSError("command failed"))
    def test_copy_oserror_raises_clipboard_error(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            copy_to_system_clipboard("hello mac")

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/wl-copy" if cmd == "wl-copy" else None)
    @patch.dict("os.environ", {"WAYLAND_DISPLAY": "wayland-0"}, clear=True)
    @patch("subprocess.run", return_value=_proc())
    def test_copy_linux_wayland(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        copy_to_system_clipboard("hello wayland")
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["wl-copy"]
        assert kwargs["input"] == b"hello wayland"

    @patch("sys.platform", "linux")
    @patch("shutil.which", return_value=None)
    @patch.dict("os.environ", {"DISPLAY": ":0"}, clear=True)
    def test_copy_linux_without_tool_raises(self, mock_which: MagicMock) -> None:
        del mock_which
        with pytest.raises(ClipboardError):
            copy_to_system_clipboard("no tools")

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/xclip" if cmd == "xclip" else None)
    @patch.dict("os.environ", {"DISPLAY": ":0"}, clear=True)
    @patch("subprocess.run", return_value=_proc())
    def test_copy_linux_xclip(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        copy_to_system_clipboard("hello xclip")
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["xclip", "-selection", "clipboard"]
        assert kwargs["input"] == b"hello xclip"

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/xclip" if cmd == "xclip" else None)
    @patch.dict("os.environ", {"DISPLAY": ":0"}, clear=True)
    @patch("subprocess.run", return_value=_proc(stdout="xclip text"))
    def test_paste_linux_xclip(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        assert get_system_clipboard() == "xclip text"
        assert mock_run.call_args[0][0] == ["xclip", "-selection", "clipboard", "-o"]

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/xsel" if cmd == "xsel" else None)
    @patch.dict("os.environ", {"DISPLAY": ":0"}, clear=True)
    @patch("subprocess.run", return_value=_proc())
    def test_copy_linux_xsel(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        copy_to_system_clipboard("hello xsel")
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["xsel", "--clipboard", "--input"]
        assert kwargs["input"] == b"hello xsel"

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/xsel" if cmd == "xsel" else None)
    @patch.dict("os.environ", {"DISPLAY": ":0"}, clear=True)
    @patch("subprocess.run", return_value=_proc(stdout="xsel text"))
    def test_paste_linux_xsel(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        assert get_system_clipboard() == "xsel text"
        assert mock_run.call_args[0][0] == ["xsel", "--clipboard", "--output"]

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: f"/usr/bin/{cmd}" if cmd in {"xclip", "xsel"} else None)
    @patch("subprocess.run")
    def test_linux_without_display_skips_x11_tools(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        for env in ({}, {"WAYLAND_DISPLAY": "wayland-0"}):
            with self.subTest(env=env), patch.dict("os.environ", env, clear=True):
                with pytest.raises(ClipboardError):
                    copy_to_system_clipboard("headless")
                with pytest.raises(ClipboardError):
                    get_system_clipboard()
        mock_run.assert_not_called()

    def test_copy_win32(self) -> None:
        text = "hello windows 🌍"
        expected_bytes = text.encode("utf-16-le") + b"\x00\x00"

        with (
            _mock_win32_clipboard() as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove") as mock_memmove,
        ):
            copy_to_system_clipboard(text)

        mock_u32.OpenClipboard.assert_called_once_with(None)
        mock_u32.EmptyClipboard.assert_called_once()
        mock_k32.GlobalAlloc.assert_called_once_with(0x0042, len(expected_bytes))
        mock_memmove.assert_called_once_with(67890, expected_bytes, len(expected_bytes))
        mock_k32.GlobalUnlock.assert_called_once_with(12345)
        mock_u32.SetClipboardData.assert_called_once_with(13, 12345)
        mock_u32.CloseClipboard.assert_called_once()

    def test_win32_libs_configured_lazily_once(self) -> None:
        with _mock_win32_clipboard() as (_mock_u32, _mock_k32, mock_win_dll, _mock_sleep), patch("ctypes.memmove"):
            copy_to_system_clipboard("first")
            copy_to_system_clipboard("second")

        assert mock_win_dll.call_count == 2
        assert [c.args[0] for c in mock_win_dll.call_args_list] == ["user32", "kernel32"]

    def test_copy_win32_open_clipboard_retries_on_contention(self) -> None:
        with (
            _mock_win32_clipboard(open_result=[0, 0, 1]) as (mock_u32, _mock_k32, _mock_win_dll, mock_sleep),
            patch("ctypes.memmove"),
        ):
            copy_to_system_clipboard("contended")

        assert mock_u32.OpenClipboard.call_count == 3
        assert mock_sleep.call_count == 2
        mock_u32.CloseClipboard.assert_called_once()

    def test_copy_win32_global_lock_failure_raises(self) -> None:
        with (
            _mock_win32_clipboard(global_lock=0) as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove") as mock_memmove,
        ):
            with pytest.raises(ClipboardError):
                copy_to_system_clipboard("hello windows")
            mock_memmove.assert_not_called()

        mock_k32.GlobalFree.assert_called_once_with(12345)
        mock_u32.EmptyClipboard.assert_not_called()
        mock_u32.CloseClipboard.assert_called_once()

    def test_copy_win32_open_clipboard_failure_raises(self) -> None:
        with (
            _mock_win32_clipboard(open_result=0) as (mock_u32, _mock_k32, _mock_win_dll, mock_sleep),
            pytest.raises(ClipboardError),
        ):
            copy_to_system_clipboard("hello windows")

        assert mock_u32.OpenClipboard.call_count == 3
        assert mock_sleep.call_count == 2
        mock_u32.CloseClipboard.assert_not_called()

    def test_copy_win32_memmove_exception_unlocks_and_closes(self) -> None:
        with (
            _mock_win32_clipboard() as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove", side_effect=RuntimeError("memmove crash")),
            pytest.raises(RuntimeError),
        ):
            copy_to_system_clipboard("hello windows")
        mock_k32.GlobalUnlock.assert_called_once_with(12345)
        mock_k32.GlobalFree.assert_called_once_with(12345)
        mock_u32.EmptyClipboard.assert_not_called()
        mock_u32.CloseClipboard.assert_called_once()

    def test_copy_win32_empty_clipboard_failure_frees_memory_and_raises(self) -> None:
        with (
            _mock_win32_clipboard(empty_result=0) as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove"),
            pytest.raises(ClipboardError, match="EmptyClipboard"),
        ):
            copy_to_system_clipboard("hello windows")
        mock_u32.SetClipboardData.assert_not_called()
        mock_k32.GlobalFree.assert_called_once_with(12345)
        mock_u32.CloseClipboard.assert_called_once()

    def test_copy_lone_surrogates_replaced_on_command_and_win32(self) -> None:
        surrogate_text = "bad\ud800text"
        with (
            patch("sys.platform", "darwin"),
            patch("subprocess.run", return_value=_proc()) as mock_run,
        ):
            copy_to_system_clipboard(surrogate_text)
        assert mock_run.call_args.kwargs["input"] == b"bad?text"

        expected_utf16 = "bad?text".encode("utf-16-le") + b"\x00\x00"
        with (
            _mock_win32_clipboard() as (_mock_u32, _mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove") as mock_memmove,
        ):
            copy_to_system_clipboard(surrogate_text)
        mock_memmove.assert_called_once_with(67890, expected_utf16, len(expected_utf16))

    def test_copy_win32_set_data_failure_raises(self) -> None:
        with (
            _mock_win32_clipboard(set_data=0) as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.memmove"),
            pytest.raises(ClipboardError),
        ):
            copy_to_system_clipboard("hello windows")
        mock_u32.EmptyClipboard.assert_called_once()
        mock_k32.GlobalFree.assert_called_once_with(12345)
        mock_u32.CloseClipboard.assert_called_once()

    def test_get_clipboard_win32(self) -> None:
        with (
            _mock_win32_clipboard() as (mock_u32, _mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.c_wchar_p") as mock_wchar,
        ):
            mock_wchar.return_value.value = "windows clipboard text"
            assert get_system_clipboard() == "windows clipboard text"
        mock_u32.OpenClipboard.assert_called_once_with(None)
        mock_u32.CloseClipboard.assert_called_once()

    def test_get_clipboard_win32_none_text_raises(self) -> None:
        with (
            _mock_win32_clipboard() as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.c_wchar_p") as mock_wchar,
        ):
            mock_wchar.return_value.value = None
            with pytest.raises(ClipboardError) as ctx:
                get_system_clipboard()
            assert "Failed to decode text from clipboard" in str(ctx.value)
        mock_k32.GlobalUnlock.assert_called_once_with(12345)
        mock_u32.CloseClipboard.assert_called_once()

    def test_get_clipboard_win32_failure_raises(self) -> None:
        with (
            _mock_win32_clipboard(get_data=0) as (mock_u32, _mock_k32, _mock_win_dll, _mock_sleep),
            pytest.raises(ClipboardError),
        ):
            get_system_clipboard()
        mock_u32.CloseClipboard.assert_called_once()

    def test_get_clipboard_win32_open_clipboard_failure_raises(self) -> None:
        with (
            _mock_win32_clipboard(open_result=0) as (mock_u32, _mock_k32, _mock_win_dll, mock_sleep),
            pytest.raises(ClipboardError),
        ):
            get_system_clipboard()
        assert mock_u32.OpenClipboard.call_count == 3
        assert mock_sleep.call_count == 2
        mock_u32.CloseClipboard.assert_not_called()

    def test_get_clipboard_win32_read_exception_unlocks_and_closes(self) -> None:
        with (
            _mock_win32_clipboard() as (mock_u32, mock_k32, _mock_win_dll, _mock_sleep),
            patch("ctypes.c_wchar_p", side_effect=RuntimeError("wchar crash")),
            pytest.raises(RuntimeError),
        ):
            get_system_clipboard()
        mock_k32.GlobalUnlock.assert_called_once_with(12345)
        mock_u32.CloseClipboard.assert_called_once()

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/wl-copy" if cmd == "wl-copy" else None)
    @patch.dict("os.environ", {"WAYLAND_SOCKET": "wayland-socket-1"}, clear=True)
    @patch("subprocess.run", return_value=_proc())
    def test_copy_linux_wayland_socket(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        copy_to_system_clipboard("hello wayland socket")
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["wl-copy"]
        assert kwargs["input"] == b"hello wayland socket"

    @patch("sys.platform", "linux")
    @patch("shutil.which", side_effect=lambda cmd: "/usr/bin/wl-paste" if cmd == "wl-paste" else None)
    @patch.dict("os.environ", {"WAYLAND_SOCKET": "wayland-socket-1"}, clear=True)
    @patch("subprocess.run", return_value=_proc(stdout="wayland socket paste"))
    def test_paste_linux_wayland_socket(self, mock_run: MagicMock, mock_which: MagicMock) -> None:
        del mock_which
        res = get_system_clipboard()
        assert res == "wayland socket paste"
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["wl-paste", "--no-newline"]
        assert kwargs["errors"] == "replace"

    @patch("sys.platform", "darwin")
    @patch("subprocess.run")
    def test_get_clipboard_darwin(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _proc(stdout="mac clipboard content")
        res = get_system_clipboard()
        assert res == "mac clipboard content"
        mock_run.assert_called_once()
        args, kwargs = mock_run.call_args
        assert args[0] == ["pbpaste"]
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["errors"] == "replace"

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", return_value=_proc(returncode=1, stderr="boom"))
    def test_get_clipboard_failure_raises(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            get_system_clipboard()

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd=["pbpaste"], timeout=3.0))
    def test_get_clipboard_timeout_raises(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            get_system_clipboard()

    @patch("sys.platform", "darwin")
    @patch("subprocess.run", side_effect=OSError("command failed"))
    def test_get_clipboard_oserror_raises(self, mock_run: MagicMock) -> None:
        del mock_run
        with pytest.raises(ClipboardError):
            get_system_clipboard()


class TestAsyncClipboard(unittest.IsolatedAsyncioTestCase):
    """Tests for non-blocking async clipboard wrappers."""

    async def test_copy_to_system_clipboard_async_delegates_and_propagates_error(self) -> None:
        with patch("ollama_agent.interfaces.clipboard.copy_to_system_clipboard") as mock_copy:
            await copy_to_system_clipboard_async("async copy")
        mock_copy.assert_called_once_with("async copy")

        with (
            patch("ollama_agent.interfaces.clipboard.copy_to_system_clipboard", side_effect=ClipboardError("boom")),
            pytest.raises(ClipboardError, match="boom"),
        ):
            await copy_to_system_clipboard_async("async copy")


class TestAppClipboardIntegration(unittest.IsolatedAsyncioTestCase):
    """Integration tests for OllamaAgentApp selection and clipboard features."""

    async def test_app_copy_to_clipboard_invokes_system_copy(self) -> None:
        repl_mock = make_mock_repl()

        app = OllamaAgentApp(repl_mock)
        with patch(
            "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async", new_callable=AsyncMock
        ) as mock_sys_copy:
            async with app.run_test() as pilot:
                app.copy_to_clipboard("test copy content")
                await pilot.pause()
                mock_sys_copy.assert_awaited_once_with("test copy content")
                assert app._clipboard == "test copy content"

    async def test_text_selected_auto_copies(self) -> None:
        repl_mock = make_mock_repl()

        app = OllamaAgentApp(repl_mock)
        with patch(
            "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async", new_callable=AsyncMock
        ) as mock_sys_copy:
            async with app.run_test() as pilot:
                chat_scroll = app.query_one("#chat-scroll")
                msg = UserMessage("Selectable text here")
                await chat_scroll.mount(msg)
                await pilot.pause()

                app.screen.text_select_all()
                app.on_text_selected(events.TextSelected())
                await pilot.pause()
                mock_sys_copy.assert_awaited()
                assert mock_sys_copy.await_args is not None
                copied_arg = mock_sys_copy.await_args[0][0]
                assert "Selectable text here" in copied_arg

    async def test_action_copy_selection(self) -> None:
        repl_mock = make_mock_repl()

        app = OllamaAgentApp(repl_mock)
        with patch(
            "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async", new_callable=AsyncMock
        ) as mock_sys_copy:
            async with app.run_test() as pilot:
                chat_scroll = app.query_one("#chat-scroll")
                msg = UserMessage("Copy action message")
                await chat_scroll.mount(msg)
                await pilot.pause()

                app.screen.text_select_all()
                app.action_copy_selection()
                await pilot.pause()
                mock_sys_copy.assert_awaited()
                assert mock_sys_copy.await_args is not None
                copied_arg = mock_sys_copy.await_args[0][0]
                assert "Copy action message" in copied_arg

    async def test_app_copy_failure_notifies_user(self) -> None:
        repl_mock = make_mock_repl()

        app = OllamaAgentApp(repl_mock)
        with (
            patch(
                "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async",
                new_callable=AsyncMock,
                side_effect=ClipboardError("no xclip"),
            ),
            patch.object(OllamaAgentApp, "notify") as mock_notify,
        ):
            async with app.run_test() as pilot:
                app.copy_to_clipboard("test copy content")
                await pilot.pause()
                assert app._clipboard == "test copy content"
                mock_notify.assert_called_once()
                assert "no xclip" in mock_notify.call_args[0][0]

    async def test_text_selected_copy_failure_is_silent(self) -> None:
        repl_mock = make_mock_repl()

        app = OllamaAgentApp(repl_mock)
        with (
            patch(
                "ollama_agent.interfaces.tui.app.copy_to_system_clipboard_async",
                new_callable=AsyncMock,
                side_effect=ClipboardError("no xclip"),
            ) as mock_sys_copy,
            patch.object(OllamaAgentApp, "notify") as mock_notify,
        ):
            async with app.run_test() as pilot:
                chat_scroll = app.query_one("#chat-scroll")
                msg = UserMessage("Selectable text here")
                await chat_scroll.mount(msg)
                await pilot.pause()

                app.screen.text_select_all()
                app.on_text_selected(events.TextSelected())
                await pilot.pause()
                mock_sys_copy.assert_awaited()
                mock_notify.assert_not_called()

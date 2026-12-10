"""Interactive multiline input widget with prompt history and autocomplete handling."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, cast

from rich.text import Text
from textual import events
from textual.binding import BindingsMap
from textual.message import Message
from textual.widgets import OptionList, TextArea

from ....agent.episodic_memory import HistoryError, load_past_user_prompts
from ....i18n import _
from ..completion import is_exact_completion_match
from ..protocols import TUIAppProtocol

_log = logging.getLogger(__name__)
_MAX_INPUT_HEIGHT = 8


class ReplInput(TextArea):
    """Interactive input field that captures Tab/arrow keys for autocomplete."""

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("highlight_cursor_line", False)
        kwargs.setdefault("show_line_numbers", False)
        kwargs.setdefault("placeholder", _("Ask anything, / for commands, @ for files..."))
        super().__init__(**kwargs)
        custom = BindingsMap(
            [
                ("ctrl+v", "paste", _("Paste")),
                ("super+v", "paste", _("Paste")),
                ("shift+insert", "paste", _("Paste")),
            ]
        )
        self._bindings = BindingsMap.from_keys({**self._bindings.key_to_bindings, **custom.key_to_bindings})
        self._history: list[str] = []
        self._history_index: int = 0
        self._temp_input: str = ""

    def on_mount(self) -> None:
        self._update_height()
        self.run_worker(self._load_history())

    def _update_height(self) -> None:
        lines = max(1, min(_MAX_INPUT_HEIGHT, self.wrapped_document.height))
        self.styles.height = lines

    def on_text_area_changed(self, _event: TextArea.Changed) -> None:
        self._update_height()

    def on_resize(self, _event: events.Resize) -> None:
        self.call_after_refresh(self._update_height)

    async def _load_history(self) -> None:
        try:
            db_entries = await asyncio.to_thread(load_past_user_prompts)
        except HistoryError as exc:
            _log.warning("Prompt history unavailable: %s", exc)
            app = cast(TUIAppProtocol, self.app)
            app.show_system_notice(Text(f"⚠ {_('Prompt history unavailable: {exc}', exc=exc)}", style="yellow"))
            return
        if not db_entries:
            return
        merged = list(db_entries)
        for entry in self._history:
            if merged[-1] != entry:
                merged.append(entry)
        added_prefix = len(merged) - len(self._history)
        self._history = merged
        self._history_index += added_prefix

    def add_history_entry(self, entry: str) -> None:
        self._history_index = len(self._history)
        self._temp_input = ""
        if not entry or entry.startswith("/"):
            return
        if self._history and self._history[-1] == entry:
            return
        self._history.append(entry)
        self._history_index = len(self._history)

    class Submitted(Message):
        """Emitted when the user submits the input."""

        def __init__(self, input_widget: ReplInput, value: str) -> None:
            super().__init__()
            self.input = input_widget
            self.value = value

    def _navigate_autocomplete(self, key: str, autolist: OptionList) -> None:
        if key == "down":
            if autolist.highlighted is None:
                autolist.highlighted = 0
            elif autolist.highlighted < autolist.option_count - 1:
                autolist.highlighted += 1
        elif key == "up" and autolist.highlighted is not None and autolist.highlighted > 0:
            autolist.highlighted -= 1

    def _handle_autocomplete_key(self, event: events.Key, app: TUIAppProtocol, autolist: OptionList) -> bool:
        if autolist.option_count == 0:
            return False
        if event.key in ("down", "up"):
            self._navigate_autocomplete(event.key, autolist)
        elif event.key == "tab":
            if autolist.highlighted is not None:
                app.accept_completion(autolist.highlighted)
        elif event.key == "escape":
            app.hide_autocomplete()
        elif event.key == "enter" and autolist.highlighted is not None:
            opt = autolist.get_option_at_index(autolist.highlighted)
            if opt.id and is_exact_completion_match(self.text, opt.id):
                app.hide_autocomplete()
                return False
            app.accept_completion(autolist.highlighted)
        else:
            return False
        event.stop()
        event.prevent_default()
        return True

    def move_cursor_to_end(self) -> None:
        """Move the text cursor to the end of the last line."""
        self.move_cursor(self.document.end)

    def _handle_history_up(self, event: events.Key) -> bool:
        if self.wrapped_document.height > 1:
            visual_offset = self.wrapped_document.location_to_offset(self.cursor_location)
            if visual_offset.y > 0:
                return False
            if visual_offset.x > 0:
                self.action_cursor_line_start()
                event.stop()
                event.prevent_default()
                return True
        event.stop()
        event.prevent_default()
        if self._history:
            if self._history_index == len(self._history):
                self._temp_input = self.text
            if self._history_index > 0:
                self._history_index -= 1
                self.text = self._history[self._history_index]
                self.move_cursor_to_end()
        return True

    def _handle_history_down(self, event: events.Key) -> bool:
        if self.wrapped_document.height > 1:
            visual_offset = self.wrapped_document.location_to_offset(self.cursor_location)
            if visual_offset.y < self.wrapped_document.height - 1:
                return False
            if self.cursor_location < self.document.end:
                self.action_cursor_line_end()
                event.stop()
                event.prevent_default()
                return True
        event.stop()
        event.prevent_default()
        if self._history and self._history_index < len(self._history):
            self._history_index += 1
            if self._history_index == len(self._history):
                self.text = self._temp_input
            else:
                self.text = self._history[self._history_index]
            self.move_cursor_to_end()
        return True

    def _handle_history_key(self, event: events.Key) -> bool:
        if event.key == "up":
            return self._handle_history_up(event)
        if event.key == "down":
            return self._handle_history_down(event)
        return False

    def on_key(self, event: events.Key) -> None:
        app = cast(TUIAppProtocol, self.app)
        autolist = app.query_one("#autocomplete-list", OptionList)
        if autolist.display:
            if self._handle_autocomplete_key(event, app, autolist):
                return
        elif self._handle_history_key(event):
            return

        if event.key == "enter":
            row, col = self.cursor_location
            current_line = self.document.get_line(row)
            line_before_cursor = current_line[:col]
            if line_before_cursor.rstrip().endswith("\\"):
                event.stop()
                event.prevent_default()
                idx = line_before_cursor.rfind("\\")
                self.delete((row, idx), (row, col))
                self.insert("\n")
                return

            event.stop()
            event.prevent_default()
            val = self.text.strip()
            if val:
                self.post_message(self.Submitted(self, val))

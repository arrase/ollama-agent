"""Episodic memory search engine for past agent conversations and experiences."""

from __future__ import annotations

import contextlib
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import RemoveMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Overwrite

from ..core import extract_text, is_pinned_skill_message
from ..i18n import _
from ..settings.paths import HISTORY_DB_PATH

_serializer = JsonPlusSerializer(allowed_msgpack_modules=None)
_READ_DB_ERR_MSG = "Failed to read history database {db_path}: {e}"


class HistoryError(RuntimeError):
    """Raised when the conversation history database cannot be read."""


@contextlib.contextmanager
def connect_history(db_path: Path, *, read_only: bool = True) -> Iterator[sqlite3.Connection]:
    """Open the history database as a context manager that closes on exit."""
    try:
        if read_only:
            conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(str(db_path))
    except sqlite3.Error as e:
        raise HistoryError(_("Failed to open history database {db_path}: {e}", db_path=db_path, e=e)) from e
    try:
        yield conn
    finally:
        conn.close()


def format_iso_timestamp(ts: str) -> str:
    """Format ISO timestamp into a human-readable string (UTC when timezone-aware)."""
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return dt.strftime("%Y-%m-%d %H:%M")


def _unwrap_messages(raw: object) -> tuple[list[Any], bool]:
    """Unwrap deserialized message write payload and detect Overwrite."""
    if isinstance(raw, Overwrite):
        val = raw.value
        return (val if isinstance(val, list) else [val]), True
    return (raw if isinstance(raw, list) else [raw]), False


def _deserialize_messages(typ: str, val: bytes) -> tuple[list[Any], bool]:
    try:
        msg_list, is_overwrite = _unwrap_messages(_serializer.loads_typed((typ, val)))
        for msg in msg_list:
            _ = msg.type, msg.content, msg.id
    except (ValueError, KeyError, TypeError, AttributeError, NotImplementedError) as exc:
        raise ValueError(str(exc)) from exc
    return msg_list, is_overwrite


def _deserialize_checkpoint_ts(typ: str, chk: bytes) -> str:
    try:
        c = _serializer.loads_typed((typ, chk))
        return format_iso_timestamp(str(c["ts"]))
    except (ValueError, KeyError, TypeError, AttributeError, NotImplementedError) as exc:
        raise ValueError(str(exc)) from exc


def _remove_message_by_id(
    messages: list[Any],
    id_to_index: dict[str, int],
    msg_id: str | None,
) -> None:
    if msg_id == REMOVE_ALL_MESSAGES:
        messages.clear()
        id_to_index.clear()
        return
    if msg_id and msg_id in id_to_index:
        del messages[id_to_index[msg_id]]
        id_to_index.clear()
        for idx, existing in enumerate(messages):
            if existing.id:
                id_to_index[existing.id] = idx


def _apply_message_write(
    messages: list[Any],
    id_to_index: dict[str, int],
    typ: str,
    val: bytes,
) -> None:
    msg_list, is_overwrite = _deserialize_messages(typ, val)
    if is_overwrite:
        messages.clear()
        id_to_index.clear()
    for msg in msg_list:
        msg_id = msg.id
        if isinstance(msg, RemoveMessage):
            _remove_message_by_id(messages, id_to_index, msg_id)
            continue
        if msg_id and msg_id in id_to_index:
            messages[id_to_index[msg_id]] = msg
            continue
        if msg_id:
            id_to_index[msg_id] = len(messages)
        messages.append(msg)


def load_past_user_prompts(db_path: Path = HISTORY_DB_PATH) -> list[str]:
    """Load past user prompt strings from the SQLite history database in chronological order."""
    if not db_path.exists():
        return []

    prompts: list[str] = []
    seen: set[str] = set()
    try:
        with connect_history(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT type, value FROM writes WHERE channel = 'messages' AND checkpoint_ns = '' ORDER BY rowid ASC"
            )
            for typ, val in cursor.fetchall():
                msg_list, _is_overwrite = _deserialize_messages(typ, val)
                for msg in msg_list:
                    if msg.type in ("human", "user") and not is_pinned_skill_message(msg):
                        text = extract_text(msg.content).strip()
                        if text and text not in seen:
                            seen.add(text)
                            prompts.append(text)
    except (sqlite3.Error, OSError, ValueError) as e:
        raise HistoryError(_(_READ_DB_ERR_MSG, db_path=db_path, e=e)) from e
    return prompts


def read_session_timestamps(cursor: sqlite3.Cursor) -> list[tuple[str, str]]:
    """Return ``(thread_id, formatted_ts)`` for the latest root checkpoint of each thread."""
    cursor.execute(
        "SELECT thread_id, type, checkpoint FROM checkpoints "
        "WHERE checkpoint_ns = '' "
        "AND rowid IN (SELECT MAX(rowid) FROM checkpoints WHERE checkpoint_ns = '' GROUP BY thread_id) "
        "ORDER BY rowid ASC"
    )
    return [(tid, _deserialize_checkpoint_ts(typ, chk)) for tid, typ, chk in cursor.fetchall()]


def _read_thread_messages(cursor: sqlite3.Cursor, thread_id: str) -> list[Any]:
    messages: list[Any] = []
    id_to_index: dict[str, int] = {}
    cursor.execute(
        "SELECT type, value FROM writes "
        "WHERE thread_id = ? AND channel = 'messages' AND checkpoint_ns = '' "
        "ORDER BY rowid ASC",
        (thread_id,),
    )
    for typ, val in cursor.fetchall():
        _apply_message_write(messages, id_to_index, typ, val)
    return messages


def load_thread_messages(thread_id: str, db_path: Path = HISTORY_DB_PATH) -> list[Any]:
    """Load root-graph messages for a single *thread_id* from SQLite history."""
    if not db_path.exists():
        return []
    try:
        with connect_history(db_path) as conn:
            return _read_thread_messages(conn.cursor(), thread_id)
    except (sqlite3.Error, OSError, ValueError) as e:
        raise HistoryError(_(_READ_DB_ERR_MSG, db_path=db_path, e=e)) from e


def _read_history_messages(cursor: sqlite3.Cursor, exclude_thread_id: str) -> defaultdict[str, list[Any]]:
    thread_messages: defaultdict[str, list[Any]] = defaultdict(list)
    id_indices: defaultdict[str, dict[str, int]] = defaultdict(dict)
    cursor.execute(
        "SELECT thread_id, type, value FROM writes WHERE channel = 'messages' AND checkpoint_ns = '' ORDER BY rowid ASC"
    )
    for tid, typ, val in cursor.fetchall():
        if exclude_thread_id and tid == exclude_thread_id:
            continue
        _apply_message_write(thread_messages[tid], id_indices[tid], typ, val)
    return thread_messages


def load_past_conversations(
    db_path: Path = HISTORY_DB_PATH,
    exclude_thread_id: str = "",
) -> dict[str, dict[str, Any]]:
    """Load conversation messages and timestamps grouped by thread_id from SQLite history.

    Threads matching ``exclude_thread_id`` (e.g. active conversation) are skipped.
    """
    if not db_path.exists():
        return {}

    try:
        with connect_history(db_path) as conn:
            cursor = conn.cursor()
            thread_timestamps = {
                tid: ts
                for tid, ts in read_session_timestamps(cursor)
                if not (exclude_thread_id and tid == exclude_thread_id)
            }
            thread_messages = _read_history_messages(cursor, exclude_thread_id)
    except (sqlite3.Error, OSError, ValueError) as e:
        raise HistoryError(_(_READ_DB_ERR_MSG, db_path=db_path, e=e)) from e

    conversations: dict[str, dict[str, Any]] = {}
    for tid, msgs in thread_messages.items():
        if tid in thread_timestamps:
            formatted_ts = thread_timestamps[tid]
            conversations[tid] = {
                "formatted_date": formatted_ts,
                "messages": msgs,
            }

    return conversations


_MAX_SNIPPET_LEN = 300
_MAX_SNIPPETS_PER_SESSION = 4


def _role_label(role: str) -> str:
    if role in ("human", "user"):
        return _("User")
    if role == "tool":
        return _("Tool:").rstrip(":\uff1a ")
    return _("Assistant")


def _format_snippet(role: str, text: str) -> str:
    truncated = text if len(text) <= _MAX_SNIPPET_LEN else f"{text[: _MAX_SNIPPET_LEN - 3]}..."
    return f"[{_role_label(role)}]: {truncated}"


def _extract_dialogue(msgs: list[Any]) -> list[tuple[str, str]]:
    dialogue: list[tuple[str, str]] = []
    for msg in msgs:
        if is_pinned_skill_message(msg):
            continue
        if msg.type in ("human", "ai", "user", "assistant", "tool"):
            text = extract_text(msg.content).strip()
            if text:
                dialogue.append((msg.type, text))
        if msg.type in ("ai", "assistant"):
            dialogue.extend(("tool", f"{tc['name']}({tc['args']})") for tc in msg.tool_calls)
    return dialogue


_DATE_TERM_RE = re.compile(r"^(?:\d{4}(?:-\d{2}(?:-\d{2})?)?|\d{2}:\d{2})$")
_MAX_MSG_HITS_BONUS = 4


def _compile_term_patterns(terms: list[str]) -> list[tuple[str, re.Pattern[str]]]:
    return [(t, re.compile(rf"(?<!\w){re.escape(t)}(?!\w)")) for t in terms]


def _match_message_terms(
    lower_text: str,
    term_patterns: list[tuple[str, re.Pattern[str]]],
    matched_terms: set[str],
    word_hit_terms: set[str],
) -> bool:
    matched = False
    for term, word_re in term_patterns:
        if term in lower_text:
            matched = True
            matched_terms.add(term)
            if word_re.search(lower_text):
                word_hit_terms.add(term)
    return matched


def _score_conversation(
    data: dict[str, Any],
    term_patterns: list[tuple[str, re.Pattern[str]]],
) -> tuple[int, list[str]]:
    dialogue = _extract_dialogue(data["messages"])
    snippets: list[str] = []
    formatted_date = data["formatted_date"].lower()
    date_hits = {term for term, _ in term_patterns if _DATE_TERM_RE.match(term) and term in formatted_date}
    matched_terms: set[str] = set(date_hits)
    word_hit_terms: set[str] = set(date_hits)
    msg_hits = 0

    for role, text in dialogue:
        if _match_message_terms(text.lower(), term_patterns, matched_terms, word_hit_terms):
            msg_hits += 1
            if len(snippets) < _MAX_SNIPPETS_PER_SESSION:
                snippets.append(_format_snippet(role, text))

    if not matched_terms:
        return 0, []

    if not snippets:
        snippets = [_format_snippet(r, t) for r, t in dialogue[:2]]

    score = len(matched_terms) * 10 + len(word_hit_terms) * 5 + min(msg_hits, _MAX_MSG_HITS_BONUS)
    return score, snippets


def search_past_conversations_in_db(
    query: str,
    db_path: Path = HISTORY_DB_PATH,
    exclude_thread_id: str = "",
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Search messages across past conversation sessions matching query keywords."""
    terms = list(dict.fromkeys(t.lower() for t in query.split()))
    if not terms:
        return []

    term_patterns = _compile_term_patterns(terms)
    conversations = load_past_conversations(db_path, exclude_thread_id=exclude_thread_id)
    scored_results: list[dict[str, Any]] = []

    for tid, data in conversations.items():
        score, snippets = _score_conversation(data, term_patterns)
        if score > 0:
            scored_results.append(
                {
                    "thread_id": tid,
                    "score": score,
                    "formatted_date": data["formatted_date"],
                    "snippets": snippets,
                    "total_messages": len(data["messages"]),
                }
            )

    scored_results.sort(key=lambda item: (item["score"], item["formatted_date"]), reverse=True)
    return scored_results[:limit]


def resolve_session_id(target_id: str, thread_ids: Iterable[str]) -> tuple[str | None, str]:
    """Resolve *target_id* by exact or unique prefix match, returning ``(resolved_id, error_msg)``."""
    clean_id = target_id.strip()
    matches = [tid for tid in thread_ids if clean_id and tid.startswith(clean_id)]
    if not matches:
        return None, _("Session '{target_id}' not found.", target_id=clean_id or target_id)
    if clean_id in matches:
        return clean_id, ""
    if len(matches) == 1:
        return matches[0], ""
    return None, _(
        "Ambiguous session ID '{target_id}'. Matches: {matches}",
        target_id=clean_id,
        matches=", ".join(matches[:5]),
    )


def get_past_conversation_transcript(
    session_id: str,
    db_path: Path = HISTORY_DB_PATH,
    exclude_thread_id: str = "",
) -> str:
    """Return the full dialogue transcript for a past conversation session by ID or prefix."""
    if not db_path.exists():
        return resolve_session_id(session_id, ())[1]

    try:
        with connect_history(db_path) as conn:
            cursor = conn.cursor()
            thread_timestamps = {
                tid: ts
                for tid, ts in read_session_timestamps(cursor)
                if not (exclude_thread_id and tid == exclude_thread_id)
            }
            resolved, err = resolve_session_id(session_id, thread_timestamps)
            if resolved is None:
                return err
            messages = _read_thread_messages(cursor, resolved)
    except (sqlite3.Error, OSError, ValueError) as e:
        raise HistoryError(_(_READ_DB_ERR_MSG, db_path=db_path, e=e)) from e

    lines = [
        f"### {_('Session')} ({resolved[:8]}) - [{_('Date:')} {thread_timestamps[resolved]}]"
        f" - [{_('Total messages:')} {len(messages)}]"
    ]
    lines.extend(f"[{_role_label(role)}]: {text}" for role, text in _extract_dialogue(messages))
    return "\n".join(lines)


def format_past_conversations_context(results: list[dict[str, Any]]) -> str:
    """Format matching episodic conversation sessions into a markdown context string with dates."""
    if not results:
        return _("No relevant past conversations found in episodic memory.")

    lines: list[str] = [_("Found {count} relevant past conversation(s) in episodic memory:", count=len(results)) + "\n"]
    for idx, item in enumerate(results, start=1):
        tid = item["thread_id"]
        short_id = tid[:8]
        header_date = f" - [{_('Date:')} {item['formatted_date']}]"
        lines.append(
            f"### {_('Session')} #{idx} ({short_id}){header_date} - [{_('Total messages:')} {item['total_messages']}]"
        )
        for snippet in item["snippets"]:
            indented = "\n  ".join(snippet.splitlines())
            lines.append(f"  {indented}")
        lines.append("")

    return "\n".join(lines).strip()

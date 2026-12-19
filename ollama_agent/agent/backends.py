"""Backend mounting, permission wiring, and checkpoint interrupt introspection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from deepagents import FilesystemPermission
from deepagents.backends import CompositeBackend, FilesystemBackend, LocalShellBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    DeleteResult,
    EditResult,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.utils import InvalidGlobPatternError, compile_grep_include_glob
from langchain.agents.middleware import InterruptOnConfig
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Interrupt, StateSnapshot

from ..settings import (
    AGENTS_PATH,
    BUILTIN_SKILLS_DIR,
    MEMORY_PATH,
    SKILLS_DIR,
    TASKS_DIR,
    HITLSettings,
    ensure_memory_file,
    find_agents_file,
)
from .builtin_tools import get_tool_timeout
from .hitl import build_fs_interrupt_configs
from .middleware import LiveMemoryMiddleware


class SingleFileReadOnlyBackend(BackendProtocol):
    """Read-only backend exposing exactly one host file at ``/<filename>``."""

    def __init__(self, file_path: Path, *, allow_traversal: bool = False) -> None:
        self._file = file_path.resolve()
        if not allow_traversal and not self._file.is_relative_to(file_path.parent.resolve()):
            raise ValueError(f"Symlink target '{self._file}' escapes '{file_path.parent.resolve()}'")
        self._name = file_path.name
        self._virtual_path = f"/{self._name}"
        self._delegate = FilesystemBackend(root_dir=self._file.parent, virtual_mode=True)
        self._delegate_path = f"/{self._file.name}"

    def _file_info(self) -> FileInfo:
        st = self._file.stat()
        modified_at = datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()
        return FileInfo(path=self._virtual_path, is_dir=False, size=st.st_size, modified_at=modified_at)

    def ls(self, path: str) -> LsResult:
        if path in ("/", "") and self._file.is_file():
            return LsResult(entries=[self._file_info()])
        return LsResult(entries=[])

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        if file_path != self._virtual_path:
            return ReadResult(error=f"File '{file_path}' not found")
        return self._delegate.read(self._delegate_path, offset=offset, limit=limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        _ = content
        return WriteResult(error=f"Permission denied: '{file_path}' is read-only")

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:  # noqa: FBT001, FBT002
        _ = old_string, new_string, replace_all
        return EditResult(error=f"Permission denied: '{file_path}' is read-only")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"Permission denied: '{file_path}' is read-only")

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            matcher = compile_grep_include_glob(pattern)
        except InvalidGlobPatternError as exc:
            return GlobResult(error=str(exc), matches=None)
        if path not in (None, "/") or not self._file.is_file():
            return GlobResult(matches=[])
        if matcher(self._name):
            return GlobResult(matches=[self._file_info()])
        return GlobResult(matches=[])

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        ignore_case: bool = False,
    ) -> GrepResult:
        if path not in (None, "/", self._virtual_path):
            return GrepResult(matches=[])
        if glob is not None:
            try:
                matcher = compile_grep_include_glob(glob)
            except InvalidGlobPatternError as exc:
                return GrepResult(error=str(exc))
            if not matcher(self._name):
                return GrepResult(matches=[])
        result = self._delegate.grep(pattern, path=self._delegate_path, max_count=max_count, ignore_case=ignore_case)
        if result.error or not result.matches:
            return result
        remapped = [GrepMatch(path=self._virtual_path, line=m["line"], text=m["text"]) for m in result.matches]
        return GrepResult(matches=remapped, truncated=result.truncated)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for path in paths:
            if path != self._virtual_path:
                responses.append(FileDownloadResponse(path=path, content=None, error="file_not_found"))
                continue
            dl = self._delegate.download_files([self._delegate_path])[0]
            responses.append(FileDownloadResponse(path=path, content=dl.content, error=dl.error))
        return responses

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]


class _ExcludedSubdirBackend(FilesystemBackend):
    """FilesystemBackend that hides and blocks access to subtrees mounted elsewhere."""

    def __init__(
        self,
        *,
        root_dir: Path,
        excluded_dirs: Sequence[Path],
        virtual_mode: bool = True,
    ) -> None:
        super().__init__(root_dir=root_dir, virtual_mode=virtual_mode)
        self._excluded_dirs = tuple(d.resolve() for d in excluded_dirs)

    def _is_excluded(self, path: Path) -> bool:
        return any(path.is_relative_to(excluded) for excluded in self._excluded_dirs)

    def _is_excluded_vpath(self, vpath: str) -> bool:
        rel = vpath.strip("/")
        return bool(rel) and self._is_excluded((self.cwd / rel).resolve())

    def _resolve_path(self, key: str) -> Path:
        resolved = super()._resolve_path(key)
        if self._is_excluded(resolved):
            raise PermissionError(f"Path '{key}' is not accessible under this mount")
        return resolved

    def ls(self, path: str) -> LsResult:
        res = super().ls(path)
        if res.entries is not None:
            res.entries = [e for e in res.entries if not self._is_excluded_vpath(e["path"])]
        return res

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        res = super().glob(pattern, path)
        if res.matches is not None:
            res.matches = [m for m in res.matches if not self._is_excluded_vpath(m["path"])]
        return res

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
        context_lines: int = 0,
        ignore_case: bool = False,
    ) -> GrepResult:
        res = super().grep(
            pattern,
            path,
            glob,
            max_count=max_count,
            context_lines=context_lines,
            ignore_case=ignore_case,
        )
        if res.matches is not None:
            res.matches = [m for m in res.matches if not self._is_excluded_vpath(m["path"])]
        return res


class _ReadOnlyFilesystemBackend(FilesystemBackend):
    """FilesystemBackend that rejects all write, edit, delete, and upload operations."""

    def write(self, file_path: str, content: str) -> WriteResult:
        _ = content
        return WriteResult(error=f"Permission denied: '{file_path}' is read-only")

    def edit(self, file_path: str, old_string: str, new_string: str, replace_all: bool = False) -> EditResult:  # noqa: FBT001, FBT002
        _ = old_string, new_string, replace_all
        return EditResult(error=f"Permission denied: '{file_path}' is read-only")

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error=f"Permission denied: '{file_path}' is read-only")

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=path, error="permission_denied") for path, _ in files]


@dataclass(frozen=True, slots=True)
class BackendBundle:
    """Assembled backend, memory sources, permissions, middleware, and FS interrupt rules."""

    backend: CompositeBackend
    memory_sources: list[str]
    permissions: list[FilesystemPermission]
    memory_mw: LiveMemoryMiddleware
    fs_interrupt_configs: dict[str, InterruptOnConfig]


def ensure_agent_dirs() -> None:
    """Create the agent-owned directories and seed MEMORY.md (blocking I/O)."""
    SKILLS_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_memory_file(MEMORY_PATH)


def locate_agents_files() -> tuple[bool, Path | None]:
    """Return (global AGENTS.md exists, nearest project AGENTS.md) (blocking I/O)."""
    return AGENTS_PATH.is_file(), find_agents_file(Path.cwd())


def _attach_project_agents(
    project_agents: Path | None,
    *,
    cwd: Path,
    allow_traversal: bool,
    routes: dict[str, BackendProtocol],
    memory_sources: list[str],
    read_only_paths: list[str],
) -> None:
    if project_agents is None:
        return
    resolved = project_agents.resolve()
    if not allow_traversal and not resolved.is_relative_to(project_agents.parent.resolve()):
        return
    if resolved.is_relative_to(cwd):
        source = resolved.as_posix() if allow_traversal else f"/{resolved.relative_to(cwd).as_posix()}"
        memory_sources.append(source)
        return
    routes["/project/"] = SingleFileReadOnlyBackend(project_agents, allow_traversal=allow_traversal)
    memory_sources.append(f"/project/{project_agents.name}")
    read_only_paths.append("/project/**")


def build_backends_and_memory(
    *,
    allow_traversal: bool,
    inherit_env: bool,
    has_global_agents: bool,
    project_agents: Path | None,
    hitl_settings: HITLSettings,
) -> BackendBundle:
    """Assemble the agent CompositeBackend, memory sources, permissions, LiveMemoryMiddleware, and FS interrupts."""
    cwd = Path.cwd().resolve()
    default_backend = LocalShellBackend(
        root_dir=cwd,
        timeout=get_tool_timeout(),
        virtual_mode=not allow_traversal,
        inherit_env=inherit_env,
    )
    routes: dict[str, BackendProtocol] = {
        "/agent/": _ExcludedSubdirBackend(
            root_dir=MEMORY_PATH.parent,
            excluded_dirs=(SKILLS_DIR, TASKS_DIR),
            virtual_mode=True,
        ),
        "/system_skills/": _ReadOnlyFilesystemBackend(root_dir=BUILTIN_SKILLS_DIR, virtual_mode=True),
        "/skills/": FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True),
        "/tasks/": FilesystemBackend(root_dir=TASKS_DIR, virtual_mode=True),
    }

    memory_sources: list[str] = ["/agent/MEMORY.md"]
    read_only_paths: list[str] = ["/system_skills/**", "/agent/AGENTS.md"]
    if has_global_agents:
        memory_sources.append("/agent/AGENTS.md")

    _attach_project_agents(
        project_agents,
        cwd=cwd,
        allow_traversal=allow_traversal,
        routes=routes,
        memory_sources=memory_sources,
        read_only_paths=read_only_paths,
    )

    backend = CompositeBackend(default=default_backend, routes=routes, artifacts_root="/agent/artifacts")
    permissions = [
        FilesystemPermission(operations=["write"], paths=read_only_paths, mode="deny"),
    ]
    fs_interrupt_configs = build_fs_interrupt_configs(hitl_settings, tuple(routes), backend)
    memory_mw = LiveMemoryMiddleware(backend=backend, sources=memory_sources, add_cache_control=True)
    return BackendBundle(
        backend=backend,
        memory_sources=memory_sources,
        permissions=permissions,
        memory_mw=memory_mw,
        fs_interrupt_configs=fs_interrupt_configs,
    )


def extract_root_interrupts(ns: tuple[str, ...], mode: str, event: Any) -> tuple[Any, ...]:  # noqa: ANN401
    if mode == "updates" and not ns and isinstance(event, dict) and "__interrupt__" in event:
        return tuple(event["__interrupt__"])
    return ()


def interrupted_action_keys(interrupts: Sequence[Interrupt[Any]]) -> list[tuple[str, Any]]:
    return [
        (req["name"], req["args"])
        for intr in interrupts
        if isinstance(intr.value, dict) and "action_requests" in intr.value
        for req in intr.value["action_requests"]
    ]


def matching_paused_tool_call_ids(
    messages: Sequence[Any],
    action_keys: Sequence[tuple[str, Any]],
) -> set[str]:
    if not action_keys:
        return set()
    answered = {msg.tool_call_id for msg in messages if isinstance(msg, ToolMessage)}
    return {
        tc_id
        for msg in messages
        if isinstance(msg, AIMessage)
        for tc in msg.tool_calls
        if (tc_id := tc["id"]) and tc_id not in answered and (tc["name"], tc["args"]) in action_keys
    }


async def collect_paused_tool_call_ids(
    snapshot: StateSnapshot,
    *,
    thread_id: str,
    checkpointer: BaseCheckpointSaver[Any],
) -> set[str]:
    ids = matching_paused_tool_call_ids(
        snapshot.values.get("messages", ()),
        interrupted_action_keys(snapshot.interrupts),
    )
    for task in snapshot.tasks:
        if task.interrupts:
            cp = await checkpointer.aget_tuple(
                {"configurable": {"thread_id": thread_id, "checkpoint_ns": f"{task.name}:{task.id}"}}
            )
            if cp is not None:
                msgs = cp.checkpoint["channel_values"].get("messages", ())
                ids.update(matching_paused_tool_call_ids(msgs, interrupted_action_keys(task.interrupts)))
    return ids

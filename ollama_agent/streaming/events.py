"""Streaming helpers.

The agent runtime is responsible for producing normalized payload dictionaries.
Renderers consume those payloads.
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from langgraph.types import Command
from rich.console import Console

from .base import StreamingRenderer
from .console_renderer import ConsoleStreamingRenderer

if TYPE_CHECKING:
    from ..agent import AgentRuntime


async def stream_agent_events(
    runtime: AgentRuntime,
    prompt: str | Command[Any],
    renderer: StreamingRenderer,
    *,
    pinned_skills: Sequence[str] = (),
) -> bool:
    """Stream agent events, returning whether the run completed without aborting."""
    current_prompt = prompt
    current_pinned: Sequence[str] = pinned_skills
    completed = True
    try:
        while True:
            interrupt_event: dict[str, Any] | None = None
            async with contextlib.aclosing(
                runtime.run_streamed(current_prompt, pinned_skills=current_pinned)
            ) as events:
                async for event in events:
                    etype = event["type"]
                    if etype == "interrupt":
                        interrupt_event = event
                        continue
                    if etype == "error":
                        completed = False
                    renderer.on_event(event)

            if interrupt_event is not None:
                resume_map = await renderer.handle_interrupt(interrupt_event, runtime)
                if resume_map is not None:
                    current_prompt = Command(resume=resume_map)
                    current_pinned = ()
                    continue
                completed = False

            break
    finally:
        renderer.close()
    return completed


async def run_non_interactive(
    runtime: AgentRuntime,
    prompt: str | Command[Any],
    *,
    console: Console | None = None,
) -> bool:
    """Stream agent output to the console (non-interactive mode).

    Returns whether the run finished completely (no abort, cancellation or error).
    """
    return await stream_agent_events(
        runtime,
        prompt,
        ConsoleStreamingRenderer(console if console is not None else Console()),
    )

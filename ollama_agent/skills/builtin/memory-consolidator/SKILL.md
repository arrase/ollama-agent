---
name: memory-consolidator
description: Consolidates, synthesizes, audits, and cleans up persistent long-term memory (/agent/MEMORY.md) by extracting durable knowledge from recent conversations and past sessions. Use whenever the user asks to consolidate, synthesize, clean up, audit, or update long-term memory from recent conversations or past sessions.
---

# Memory Consolidator

Consolidates episodic conversation history into structured, high-signal, persistent semantic knowledge in `/agent/MEMORY.md` (persisted on the host at `~/.ollama-agent/MEMORY.md`).

## Overview

Over time, important conventions, user preferences, architectural decisions, and debugging lessons emerge across interactive sessions, while older notes in `/agent/MEMORY.md` can become duplicated or outdated. This skill guides the agent through auditing current long-term memory, reviewing relevant past conversation transcripts, distilling durable knowledge, and organizing `/agent/MEMORY.md` into a clean, concise reference.

## When to Use

Activate and follow this skill whenever the user asks to:
- Consolidate, synthesize, or distill recent sessions into long-term memory.
- Clean up, deduplicate, reorganize, or audit `/agent/MEMORY.md`.
- Review past conversations on a project or topic and update persistent memory with lessons learned.

## Prerequisites & Tools

- `read_file`: Read the current contents of `/agent/MEMORY.md`.
- `search_past_conversations`: Search episodic conversation history by `query` and inspect full session transcripts by `session_id`.
- `edit_file` / `write_file`: Update `/agent/MEMORY.md` (never modify read-only `/agent/AGENTS.md` or `/project/AGENTS.md`).

## Step-by-Step Workflow

1. **Read Current Memory**:
   - Call `read_file(file_path="/agent/MEMORY.md")` to inspect the existing structure, topic headings, and recorded facts.

2. **Search & Inspect Past Sessions**:
   - Search recent or topic-relevant past sessions using `search_past_conversations(query=..., limit=...)`.
   - For high-value sessions returned in the search snippets, call `search_past_conversations(session_id=...)` to inspect the full conversation transcript and verify exact context, user feedback, and outcomes.

3. **Extract Durable Facts & Filter Noise**:
   - **Include**:
     - Explicit user preferences, communication style, and coding standards.
     - Recurring workflows, build/test commands, and toolchain conventions.
     - Environment details, project layout facts, and architectural decisions.
     - Root-cause fixes, non-obvious pitfalls, and lessons learned from user corrections.
   - **Exclude**:
     - Transient chatter, intermediate trial-and-error logs, and one-off tasks with no future reuse value.
     - **Secrets & Credentials**: Strictly exclude any secrets, API keys, access tokens, passwords, private URLs with credentials, or sensitive personal data.

4. **Merge, Deduplicate & Prune `/agent/MEMORY.md`**:
   - Organize entries under clear Markdown topic headings (e.g., `## User Preferences`, `## Environment & Toolchain`, `## Architectural Decisions`, `## Lessons Learned`).
   - Merge new insights with existing notes, deduplicating overlapping bullets and keeping statements concise and actionable.
   - Prune stale, superseded, or contradicted entries so `/agent/MEMORY.md` remains compact and accurate.
   - Persist the updated memory using `edit_file` or `write_file` on `/agent/MEMORY.md`.

5. **Report Summary**:
   - Present a concise summary to the user listing:
     - **Added**: Newly recorded durable memories.
     - **Updated**: Refined or consolidated entries.
     - **Pruned**: Outdated or redundant entries removed.

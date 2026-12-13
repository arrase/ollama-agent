# System Architecture

**Ollama Agent** is an autonomous, local-first AI assistant engineered to run entirely on your machine. It unites local LLM inference—powered directly by Ollama's native API—with stateful graph orchestration, fine-grained safety controls, and multi-tier persistent memory.

Whether you run tasks from the interactive terminal workspace (REPL) or trigger automated workflows via the command-line interface (CLI), Ollama Agent gives local models full agency to inspect files, execute terminal commands, query documentation, and retain context across sessions—with zero data ever leaving your system.

---

## Architectural Philosophy

Ollama Agent is built around four core design principles:

1. **Local-First & Zero Telemetry**: Every prompt, tool call, reasoning trace, and vector embedding stays strictly on your local hardware. There are no cloud relays, no tracking pings, and no third-party telemetry.
2. **Stateful Resilience**: Conversation state is treated as a transactional graph backed by persistent local storage. If your terminal closes or a command crashes, your session state is safely preserved.
3. **Safety by Default**: Non-destructive operations execute smoothly, while sensitive system actions (such as running shell commands or modifying files) require interactive approval—unless you explicitly enable YOLO mode.
4. **Native Ollama Optimization**: Rather than treating Ollama as a generic OpenAI clone, the agent directly interrogates Ollama's APIs to auto-detect maximum context windows, creator-tuned hyperparameters, and native reasoning tokens.

---

## High-Level Architecture

The following diagram illustrates how user interactions flow through the runtime, safety layer, tool adapters, and local storage:

```mermaid
flowchart TD
    subgraph UI ["User Interfaces"]
        REPL["Interactive Terminal REPL\n(Live Streaming & Autocomplete)"]
        CLI["One-Shot CLI\n(Headless Shell Execution)"]
    end

    subgraph Runtime ["Agent Runtime & State Graph"]
        StateGraph["Stateful Graph Engine\n(Turn Execution & Routing)"]
        PromptQueue["Non-Blocking Prompt Queue\n(Concurrent Input & Immediate Commands)"]
    end

    subgraph Safety ["Control & Safety Layer"]
        HITL["Human-in-the-Loop (HITL)\n(Docked Approval Panel, Policies & YOLO)"]
        Compaction["Context Management\n(85% Threshold Compaction)"]
        StreamBus["Event Streaming & Parsers\n(Token Stream & <think> Tags)"]
    end

    subgraph Tools ["Tool Adapters & Extensibility"]
        ShellFS["Local Shell & Filesystem Tools"]
        MCPClient["Model Context Protocol (MCP)\n(Stdio, SSE & HTTP Servers)"]
        RAGEngine["Local RAG Engine v2\n(RAGMiddleware, Hybrid BM25+Dense RRF & rag_tools)"]
        EpisodicSearch["Episodic Memory Search"]
    end

    subgraph Storage ["Durable Local Storage"]
        SQLiteDB[("Session History\n~/.ollama-agent/history.db")]
        QdrantDB[("Embedded Qdrant v2\n~/.ollama-agent/rag/")]
    end

    subgraph Backend ["Local LLM Inference"]
        Ollama["Native Ollama API\n• Chat & Token Streaming\n• Context & Hyperparameter Introspection\n• Native Embeddings Generation"]
    end

    REPL --> PromptQueue
    CLI --> PromptQueue
    PromptQueue --> StateGraph
    StateGraph <--> SQLiteDB
    StateGraph --> Compaction
    StateGraph --> HITL
    HITL --> Tools
    Tools --> ShellFS
    Tools --> MCPClient
    Tools --> RAGEngine
    Tools --> EpisodicSearch
    RAGEngine <--> QdrantDB
    EpisodicSearch <--> SQLiteDB
    StateGraph <--> Ollama
    StateGraph --> StreamBus
    StreamBus --> REPL
    StreamBus --> CLI
```

---

## Core Subsystems

### 1. Stateful Multi-Turn Execution

At the center of Ollama Agent is a stateful execution graph that tracks every conversation turn, tool invocation, and intermediate result.

* **Durable Session Store**: All turns are recorded in an embedded SQLite database (`~/.ollama-agent/history.db`) tied to a unique session ID (`thread_id`).
* **Crash Resilience & Interrupt Restoration**: If a process is interrupted—or paused awaiting a tool approval or `ask_user` reply (including inside a subagent)—you can resume the exact conversation state with `/session resume <id>` in the REPL. Resuming restores any pending HITL interrupts directly into the docked approval panel while resetting session-scoped auto-approvals so permissions never leak across threads. Starting a fresh session (`/new`, `/clear`, `/session new`) likewise clears session auto-approvals.
* **Live Reconfiguration**: You can switch models (`/model set <name>`), change reasoning levels (`/effort [<level>]`), or adjust context windows (`/context set <size>`) mid-session without losing your conversational history.
* **Stealth Mode**: For sensitive one-off sessions where you want zero traces saved to disk, running with `--stealth` (or `/stealth on`) executes the entire graph purely in volatile memory.

For details on managing sessions, see the [CLI & REPL Guide](cli_repl.md#session-management).

---

### 2. Intelligent Context Window Management

Local models have strict token boundaries. Ollama Agent prevents conversation degradation and out-of-memory errors through proactive context management:

```mermaid
flowchart LR
    A["Conversation Turns"] --> B{"Token Threshold\n(85% of num_ctx)"}
    B -- "< 85%" --> C["Standard Execution"]
    B -- ">= 85%" --> D["Context Compaction Engine"]
    D --> E["Structured Summary\n• Key Decisions\n• Active Goals\n• Modified Files"]
    D --> F["Recent Turns Preserved\n(Last 10% / 6 messages)"]
    E & F --> G["Reclaimed Context Window"]
```

* **Hardware-Aware Context Discovery**: Upon model selection, Ollama Agent inspects the model's GGUF metadata directly through Ollama's API to detect its true maximum context length (`context_length`), automatically overriding the conservative 2,048-token default.
* **Exact Token Accounting**: Rather than guessing token usage with external approximation tools, the agent reads the exact evaluation metrics (`prompt_eval_count` and `eval_count`) returned by Ollama after each turn.
* **Automatic Background Compaction**: When conversation tokens hit **85%** of the configured limit, the compaction engine summarizes older history while keeping recent messages and critical decisions intact.
* **Autonomous & Natural Language Compaction**: The agent can autonomously trigger compaction when concluding large subtasks, or you can request it naturally (*"compact context before we write the tests"*).
* **Short-Term Memory & Artifact Offloading (`artifacts_root="/agent/artifacts"`)**: `CompositeBackend` configures `artifacts_root="/agent/artifacts"`, routing `SummarizationMiddleware` offloaded conversation history (`/agent/artifacts/conversation_history/`), `FilesystemMiddleware` oversized tool outputs (`/agent/artifacts/large_tool_results/`), and `rag_search` oversized retrieval batches (`/agent/artifacts/rag/`, disabled in `--stealth` mode) into `~/.ollama-agent/artifacts/` rather than polluting the project working directory or attempting writes to the host root `/`.
* **Live Visual Gauge**: The REPL header features a real-time visual meter displaying current context consumption against your model's ceiling.

---

### 3. Safety & Human-in-the-Loop (HITL)

Ollama Agent protects your system by enforcing a configurable permission boundary between the LLM (and its subagents) and your environment:

* **Docked Approval Panel & Unified CLI Controls**: Non-destructive operations (such as reading files or searching directories) execute immediately unless guarded by path rules. Sensitive built-in tools—**`execute`**, **`write_file`**, **`edit_file`**, and **`delete`**—plus attached **MCP tools** pause execution and present a vertical numbered menu in a **docked bottom `ApprovalPanel`** in the TUI (staying visible while you scroll through chat history; approved, allowed, and edited outcomes merge directly into the tool's live single-line activity entry, while rejections and cancellations remain on the rail as compact 1-line entries) or an equivalent prompt in interactive CLI mode:
  * **Approve (`y`)**: Executes the pending action once.
  * **Edit arguments (`e`)**: Modifies the shell command (`execute`) or edits the JSON argument object before execution.
  * **Reject (`n`)**: Immediately blocks execution with no follow-up prompt.
  * **Reject with reason (`r`)**: Blocks execution and sends your rationale back to the model so it can propose an alternative.
  * **Respond directly (`d`)**: Available when a tool's configured `allowed_decisions` mixes `respond` with other decisions; sends a direct text response back to the model instead of running the tool.
  * **Allow for Session (`a`)**: Auto-approves this specific tool for the rest of the active session (automatically cleared on `/new`, `/clear`, `/session new`, and `/session resume`).
  * **Cancel (`c` / `Esc`)**: Aborts the active approval batch immediately.
* **Batched Calls & Parallel Subagent Interrupts**: Multiple sensitive tool calls in a single turn—or concurrent interrupts from parallel subagents—are unpacked by LangGraph interrupt ID and reviewed one action at a time with `(step/total)` progress and `[<agent_name>]` attribution badges before resuming together.
* **Declarative HITL Policies (`settings.yaml`)**:
  * **`hitl.tools` & `subagents[].interrupt_on`**: Override approval requirements per tool globally or per subagent (`false` to skip, `true` for default decisions, or an explicit decision subset from `approve`, `edit`, `reject`, `respond`).
  * **`hitl.safe_commands`**: Shell-tokenized prefix allowlist for `execute` that auto-runs safe single commands while still interrupting commands containing shell chaining, substitution, or redirection metacharacters.
  * **`hitl.interrupt_read_paths` & `hitl.interrupt_write_paths`**: Add `FilesystemPermission(..., mode="interrupt")` rules on mounted virtual routes (`/agent/`, `/skills/`, `/tasks/`, `/system_skills/`, `/project/`). Writes to read-only `deny` paths (`/system_skills/**`, `/agent/AGENTS.md`, `/project/**`) are blocked directly without prompting for approval.
* **Interactive Clarifying Questions (`ask_user`)**: Built-in tool using the `respond` decision so agents and subagents can ask brief clarifying questions in TUI/CLI; in the TUI, each exchange is recorded on the activity rail as a 2-line Q&A card preserving both the question and the user's answer. In YOLO mode, `ask_user` executes an autonomous fallback without pausing; in non-interactive (non-TTY) runs, `ask_user` is omitted from both the toolset and system prompt.
* **Autonomous YOLO Mode (`-y`, `--yolo`)**: For automated build pipelines, batch scripting, or trusted environments, YOLO mode bypasses interactive tool approvals, configured path interrupts, and `ask_user` pauses while keeping filesystem sandboxing, read-only `deny` permissions, and execution timeouts intact. In non-TTY CLI sessions without YOLO, sensitive tool interrupts abort cleanly with a non-zero exit code.

For full safety configuration options, see [HITL Approval Policies](configuration.md#human-in-the-loop-hitl-approval-policies).

---

### 4. Extensible Tool System & Model Context Protocol (MCP)

The agent’s tool system combines built-in file and shell utilities with dynamic external capabilities via the open **Model Context Protocol (MCP)**:

* **Native Toolset**: Out of the box, the agent can inspect directory trees, read files, search project source code, run shell commands, and query past conversation history.
* **Dynamic MCP Integration**: Connect external tools (GitHub, PostgreSQL, web scrapers, Docker, Jira) by adding servers to `~/.ollama-agent/mcp.json`. Transports over `stdio`, `sse`, and `http` are supported natively.
* **Environment Variable Expansion**: Safely reference secrets in your MCP configuration using standard `${ENV_VAR}` syntax.
* **Zero-Downtime Reloading**: Run `/mcp reload` inside the REPL to connect newly added servers or refresh tool definitions without restarting your session.
* **Subagent Tool Isolation**: Specialized subagents can be granted dedicated MCP toolsets, ensuring the primary agent's context window is not saturated with unused tool schemas.

Learn how to configure servers in the [MCP Guide](mcp.md).

---

### 5. Multi-Tier Persistent Memory

To provide context-aware responses across different projects and workflows, Ollama Agent utilizes a four-tier memory architecture:

```mermaid
flowchart TD
    subgraph MemoryTiers ["Multi-Tier Memory Architecture"]
        T1["Tier 1: Project Guidelines\n(./AGENTS.md or git root)\nProject architecture, conventions, and test commands"]
        T2["Tier 2: Personal Guidelines\n(~/.ollama-agent/AGENTS.md)\nYour personal coding preferences, tooling, and aliases"]
        T3["Tier 3: Long-Term Memory\n(~/.ollama-agent/MEMORY.md)\nFacts, recurring preferences, and workflow notes"]
        T4["Tier 4: Episodic Memory Search\n(SQLite Checkpoint Index)\nRecall past conversations, code snippets, and debug sessions"]
    end
```

1. **Project Instructions (`AGENTS.md`)**: Automatically discovered in your project directory or repository root. Checked into version control so the entire team shares identical agent instructions.
2. **Personal Global Instructions (`~/.ollama-agent/AGENTS.md`)**: User-level rules loaded across every session, regardless of the active project.
3. **Cross-Session Memory (`~/.ollama-agent/MEMORY.md`)**: A persistent markdown knowledge base where the agent stores key facts, user preferences, and project-specific notes that persist across restarts (consolidated via natural language and the bundled `memory-consolidator` skill).
4. **Episodic Memory Engine**: Searches past conversations in `history.db` (`/session search <query>` or the `search_past_conversations` tool) across user/assistant dialogue text, `tool_calls`, and `ToolMessage` outputs, and supports full session transcript retrieval via `search_past_conversations(session_id=...)` (matching exact IDs or unique prefixes).

#### Live Reloading, Virtual Mounts & Declarative Permissions

* **`LiveMemoryMiddleware`**: Reloads `MEMORY.md` and `AGENTS.md` from disk at the start of every turn (`before_agent` / `abefore_agent`) across both the main agent and all subagents (`general-purpose` and custom subagents). This prevents stale memory in checkpointed SQLite threads while keeping the system prompt prefix stable within a turn for KV cache efficiency.
* **Declarative `FilesystemPermission` (Read-Only vs. Read-Write)**: `CompositeBackend` mounts virtual routes (`/agent/`, `/system_skills/`, `/skills/`, `/tasks/`, and `/project/` when `AGENTS.md` resides in an ancestor directory) alongside a declarative `FilesystemPermission(operations=["write"], mode="deny")` rule. This protects `/system_skills/**`, `/agent/AGENTS.md`, and `/project/**` against write operations (`write_file`, `edit_file`, `delete`), while keeping `/agent/MEMORY.md`, `/skills/**`, and `/tasks/**` writable.
* **Artifact Offloading Route (`artifacts_root="/agent/artifacts"`)**: Offloaded conversation history (`/agent/artifacts/conversation_history/`) from `SummarizationMiddleware`, oversized tool outputs (`/agent/artifacts/large_tool_results/`) from `FilesystemMiddleware`, and oversized `rag_search` batches (`/agent/artifacts/rag/`) from `agent/rag_tools.py` are transparently routed through `/agent/` to `~/.ollama-agent/artifacts/` (while `--stealth` switches RAG offloading to zero-disk inline truncation).

Learn more about managing agent memory in the [Memory Guide](memory.md).

---

### 6. Local RAG Engine v2 (`ollama_agent/rag/`, `agent/rag_tools.py`, `RAGMiddleware`)

The local RAG subsystem is decomposed into focused modules separating document ingestion, embedding resolution, pure retrieval logic, Qdrant storage orchestration, and runtime tool middleware:

| Module | Primary Responsibility |
| :--- | :--- |
| **`rag/errors.py`** | `RAGError` domain exception surfaced cleanly across CLI, REPL, and `rag_search`. |
| **`rag/embeddings.py`** | Explicit `query_prefix` / `document_prefix` template resolution (`""` defaults to raw `{text}`; plain strings auto-append `{text}`) and brace-safe, cross-substitution-safe query/document formatting (populating `{title}` with filename and optional section heading). |
| **`rag/documents.py`** | Supported extension/filename whitelists, deterministic directory walking (`EXCLUDED_RAG_DIRS`, symlink exclusion, `MAX_INDEXED_FILES = 2000`), SHA-256 hashing, `utf-8-sig` decoding, and pure-Python `pypdf` page-preserving PDF extraction (`MAX_PDF_PAGES = 1000`, `MAX_RAG_FILE_SIZE = 10 MB`). |
| **`rag/splitter.py`** | Structure-aware splitting for Python (including indented `def`/`async def`), JSX/TSX (`JSFrameworkTextSplitter`), multi-language code, fence-aware Markdown with heading breadcrumbs, JSON (`convert_lists=True`), header-repeating CSV, script/style-stripped HTML with headings, and page-preserving PDF. |
| **`rag/retrieval.py`** | Pure Qdrant payload/filter/query/selection helpers: `TEXT_INDEX_SCHEMA` (BM25 `scoring=True`), deterministic UUID5 point IDs, `source_prefixes` path-prefix pushdown, MMR `NearestQuery`, per-source diversity capping, and overlap-deduplicated neighbor merging. |
| **`rag/manager.py`** | `RAGManager`: local Qdrant lifecycle, `/api/embed` output-dimension probing (`"auto"`) and direct server-side MRL `dimensions` forwarding, schema v2 metadata & in-place v1 BM25 upgrade on load, dimension/model/prefix mismatch checks, incremental `file_hash` + `index_sig` indexing with 100-chunk multi-file batching and safe `--prune`, hybrid RRF (`k=60`) / dense / lexical queries, and single-call batch neighbor retrieval. |
| **`rag/commands.py`** | Shared CLI and REPL command handlers (`list`, `create`, `delete`, `load`, `unload`, `status`, `add`, `files`, `remove`). |
| **`rag/session.py`** | Process-level active `RAGManager` state and the `open_rag_session` async context manager. |
| **`agent/rag_tools.py`** | XML `<retrieved_chunks>` formatting with indirect prompt-injection boundary escaping, adaptive `num_ctx` character budgeting (~25% of `num_ctx`, floored at 4,000 chars), atomic offloading to `/agent/artifacts/rag/{batch_id}.md`, and stealth-mode inline truncation. |
| **`agent/middleware.py` (`RAGMiddleware`)** | Dynamic per-model-call middleware gating `rag_search`, syncing active `num_ctx`, and injecting the cached `# ACTIVE RAG KNOWLEDGE BASE` manifest plus customizable `# RAG POLICY` without rebuilding the agent graph or restarting MCP servers on `/rag load`/`unload`/`delete`. |

* **Subagent Integration**: `RAGMiddleware` and `rag_search` are attached automatically to the main agent and the built-in `general-purpose` subagent (enabling context quarantine for the bundled `rag-research` skill), while custom subagents opt in explicitly via `use_rag: true` in `settings.yaml`.

Learn more in the [Local RAG Engine Guide](rag.md).

---

### 7. Streaming UI, Reasoning Traces & Prompt Queue

The terminal user interface is engineered for real-time responsiveness and high-throughput streaming:

* **Token-by-Token Streaming**: Responses render instantly as tokens are generated by Ollama, providing immediate visual feedback.
* **Enriched Subgraph Tool Streaming & Attribution**: The runtime streams graph execution with `stream_mode=["messages", "custom", "updates"]` and `subgraphs=True`. Message chunks (`mode == "messages"`) are filtered strictly to the root namespace (`not ns`) so subagent reasoning stays context-isolated, while custom tool events (`tool_call` and `tool_output` emitted by `stream_tool_events_mw`) propagate across all namespaces with enriched metadata—including `call_id` (for concurrent call correlation), concise argument `summary`, `output_len`, `duration_ms`, `is_error`, and `[<agent_name>]` attribution for both delegated `task` calls (`subagent_type`) and inner subagent tool executions (`lc_agent_name` when `lc_subagent_tool_call_id` is present in runtime metadata).
* **Unified Live Tool Timeline & Activity Rail**: Inside each left-aligned agent turn, collapsible reasoning traces (with elapsed time), live single-line tool executions (spinner -> `✓`/`✗`, argument summary, merged approval/edit tags, output size, and execution duration), and 2-line `ask_user` Q&A cards render along a continuous vertical activity rail above the Markdown response.
* **Collapsible Reasoning Traces**: For reasoning models (such as DeepSeek R1, Qwen 2.5/3, or GPT-OSS), raw `<think>` blocks are automatically parsed into collapsible thinking blocks displaying elapsed duration, keeping conversation output tidy.
* **Non-Blocking Prompt Queue**: You can type subsequent instructions while the agent is still running. Pending prompts are placed in a FIFO queue and processed sequentially once the current turn completes.
* **Immediate Command Fast-Path**: Diagnostic and management commands (`/model`, `/context`, `/params`, `/session`, `/queue`, `/yolo`) execute immediately without waiting for or interrupting ongoing model generation.
* **Smart Auto-Scroll**: Scrolling up to read previous messages automatically pauses auto-scroll. Scrolling back to the bottom re-engages live tracking instantly.

For keyboard shortcuts and TUI controls, see the [CLI & REPL Guide](cli_repl.md#interactive-repl-walkthrough).

---

## Security & Isolation Model

Ollama Agent is engineered with security and operational safety at its core:

| Security Pillar | Mechanism | User Benefit |
| :--- | :--- | :--- |
| **Local-First Privacy** | Native HTTP communication with local Ollama daemon (`localhost:11434`). | Zero prompts, code files, or environment secrets leave your workstation. |
| **Filesystem Sandboxing & Permissions** | Path validation restricts workspace operations to the current working directory, while declarative `FilesystemPermission` rules deny writes on `/system_skills/**`, `/agent/AGENTS.md`, and `/project/**` and optionally interrupt reads/writes on mounted virtual routes. | Prevents unauthorized traversal (`../../`) outside the project root, blocks writes to read-only skills and instruction files, and supports targeted HITL approval prompts on mounted agent routes. |
| **Tool Execution Timeouts** | All shell invocations and tool calls execute under strict configurable timeouts. | Runaway scripts, infinite loops, or hung network requests are automatically killed. |
| **Subprocess Stderr Isolation** | Background tool processes (e.g., MCP server stderr) redirect to `~/.ollama-agent/mcp.log`. | Stderr noise and crash dumps never corrupt your active terminal workspace. |
| **RAG Indirect Prompt-Injection Boundary** | `rag_search` frames passages in `<retrieved_chunks>` XML with attribute and tag escaping (`agent/rag_tools.py`), paired with `# RAG POLICY` untrusted-data rules injected by `RAGMiddleware`. | Prevents malicious instructions or fake `<chunk>` tags inside indexed documents/PDFs from hijacking agent behavior. |
| **Stealth Mode** | Volatile in-memory checkpointer bypasses SQLite writes, and `rag_search` truncates oversized results inline instead of offloading to `/agent/artifacts/rag/`. | Run sensitive queries with zero conversation logs or RAG artifacts written to disk. |

---

## Architecture Summary

| Layer | Primary Responsibilities | User Controls & Configuration |
| :--- | :--- | :--- |
| **User Interface** | Terminal workspace (REPL) & one-shot execution (CLI). | `ollama-agent [flags]`, keyboard shortcuts, slash commands. |
| **Runtime & Graph** | Stateful turn execution, prompt queue, and lifecycle reload. | `/reload`, `/clear`, `/session new`, `/queue`. |
| **Control & Safety** | Docked HITL approval panel, declarative `hitl` policies, `ask_user`, context tracking, 85% compaction. | `settings.yaml` (`hitl.*`), `subagents[].interrupt_on`, `/yolo [on\|off]`, `/context set <size>`. |
| **Memory & Knowledge** | Multi-tier rules (`AGENTS.md`, `MEMORY.md`), `LiveMemoryMiddleware`, episodic search, `RAGMiddleware` + hybrid local RAG (BM25 + dense RRF), `rag-research` skill. | Natural-language consolidation via `memory-consolidator`, `/session search`, `/rag load <name>` (zero reload). |
| **Tool Ecosystem** | Shell execution, file editing, `rag_search` (`rag_tools.py`), and external MCP servers. | `~/.ollama-agent/mcp.json`, `/mcp reload`, `/skill list`, `subagents[].use_rag`. |
| **LLM Backend** | Native Ollama inference, context & embedding-dim auto-detection, API-driven reasoning controls. | `/model set <name>`, `/effort [<level>]`, `/params set <k> <v>`. |
| **Storage Layer** | SQLite session persistence (`history.db`), embedded Qdrant v2 collections (`rag/`), and offloaded artifacts (`artifacts/`). | `~/.ollama-agent/history.db`, `~/.ollama-agent/rag/`, `~/.ollama-agent/artifacts/`. |

---

## Next Steps

* **Local RAG Engine**: Explore hybrid BM25 + dense retrieval, PDF/code chunking, and dynamic middleware in the [Local RAG Engine Guide](rag.md).
* **Interactive REPL & CLI**: Master terminal controls and commands in the [CLI & REPL Guide](cli_repl.md).
* **System Configuration**: Fine-tune models, context sizes, and tool timeouts in the [Configuration Guide](configuration.md).
* **Extend with MCP**: Connect external developer tools and data sources in the [Model Context Protocol Guide](mcp.md).
* **Skills & Subagents**: Learn how to create specialized subagents in the [Subagents Guide](subagents.md) and modular skills in the [Agent Skills Guide](skills.md).

# CLI & REPL User Guide

**Ollama Agent** provides two complementary interfaces designed for different workflows: a dynamic, full-featured **Interactive REPL** (Read-Eval-Print Loop) for multi-turn conversations and visual tool interaction, and a lean, scriptable **Non-Interactive CLI** for one-off commands and pipeline automation.

Whether you are iteratively designing a complex software architecture or running an automated code audit in a continuous integration script, Ollama Agent adapts to your terminal environment.

---

## 30-Second Quickstart

=== "Interactive REPL"
    Launch the full terminal user interface with streaming Markdown, live context tracking, and tool approvals:

    ```bash
    # Start with your default model
    ollama-agent

    # Or start with a specific model and reasoning level
    ollama-agent -m "deepseek-r1:14b" -e "high"
    ```

=== "Non-Interactive CLI"
    Execute a single prompt directly from your shell, stream the response to standard output, and exit cleanly:

    ```bash
    # Ask a one-off question
    ollama-agent -p "Explain the difference between mutexes and semaphores."

    # Analyze local code with file attachments and auto-approval
    ollama-agent -y -p "Audit @src/auth.py for security vulnerabilities and suggest fixes."
    ```

### Choosing the Right Mode

```mermaid
flowchart TD
    Start([Your Task]) --> Q1{Need iterative dialog<br/>or visual tool approvals?}
    Q1 -- Yes --> REPL["Interactive REPL (`ollama-agent`)<br/>• Multi-turn conversational memory<br/>• Live token gauge & thinking blocks<br/>• Docked approval panel & prompt queue"]
    Q1 -- No --> Q2{Scripting, piping, or<br/>batch automation?}
    Q2 -- Yes --> CLI["Non-Interactive CLI (`ollama-agent -p ...`)<br/>• Single-shot prompt execution<br/>• Standard Unix pipes & redirects<br/>• YOLO mode for zero-intervention automation"]
    Q2 -- No --> Sub["CLI Subcommands<br/>• `ollama-agent task run ...`<br/>• `ollama-agent rag add ...`<br/>• `ollama-agent session export ...`"]
```

| Feature | Interactive REPL (`ollama-agent`) | Non-Interactive CLI (`-p "..."`) |
| :--- | :--- | :--- |
| **Primary Use Case** | Deep exploration, pair programming, debugging | Scripts, cron jobs, git hooks, one-off questions |
| **Session Memory** | Stateful multi-turn history saved to SQLite | Ephemeral single-turn (exits immediately on finish) |
| **User Interface** | Full TUI with syntax highlighting, docked panels, & status bar | Standard terminal output (`stdout`), pipe-friendly |
| **Tool Approvals** | Docked bottom approval panel (`y`/`e`/`n`/`r`/`d`/`a`/`c`) | Interactive CLI prompts (aborts in non-TTY unless `-y` / `--yolo`) |
| **Prompt Queuing** | Submit follow-up prompts while streaming | Not applicable |
| **Tab Completion** | 3-level completion for commands, models, files | Bash / Zsh shell autocompletion |

---

## Interactive REPL Walkthrough

Launch the REPL by typing `ollama-agent` without prompt flags. You are greeted with a full-screen, responsive terminal interface.

```text
◆ ollama-agent │ Model: gemma4:26b │ Context: 2.1k/10.0k (21%) │ Effort: default
```

### TUI Interface Tour

The interactive workspace is organized into four core visual areas:

1. **Centered Dynamic Header Bar**:
   - **Brand & Model**: Displays the `◆ ollama-agent` brand mark and active Ollama model.
   - **Real-Time Token Gauge**: Shows consumed tokens versus your configured context window limit (e.g., `2.1k/10.0k (21%)`). The gauge dynamically updates after each interaction and uses color-coded warning thresholds:
     - 🔵 **Cyan (`≤ 75%`)**: Healthy context utilization.
     - 🟡 **Amber (`76% – 90%`)**: Elevated context usage.
     - 🔴 **Red (`> 90%`)**: Approaching context limits (automatic summarization will activate).
   - **Effort & RAG Indicators**: Displays current reasoning effort (`default`, `high`, etc.) and the active RAG knowledge base whenever loaded.
   - **Active-Only Mode Pills**: High-contrast **`YOLO: ON`** (red) and **`STEALTH: ON`** (purple) status pills appear only when those modes are enabled, keeping the default bar uncluttered.

2. **Welcome Screen**:
   - On launch—and after starting a fresh thread with `/new` or `/clear`—the viewport opens to a centered empty-state welcome screen displaying the active model, reasoning effort, loaded RAG database (if any), current working directory, and quick keyboard shortcut hints (`/ commands · @ files · tab complete · \+enter newline`).

   ![Welcome Screen](assets/img/agent_repl_welcome.png)

3. **Conversation View & Live Activity Timeline**:
   - **Right-Aligned User Turns**: Each submitted prompt renders inside a full-width right-aligned turn band with a blue accent edge, cleanly separating your instructions from agent output.
   - **Left-Aligned Agent Turns & Activity Rail**: Agent responses anchor on the left with a continuous vertical activity rail uniting:
     - **Collapsible Thinking Blocks**: For reasoning models (such as DeepSeek-R1, Qwen 2.5/3, or Gemma 4), chain-of-thought traces fold into collapsible blocks showing animated progress while reasoning and elapsed duration upon completion (e.g., `Thought process · 0.8s`).
     - **Unified Single-Line Tool Timeline**: Each tool call renders as a single live line transitioning from an amber spinner (`⠋`) to `✓` or `✗`, complete with a concise key argument summary, output size, execution duration, and—when reviewed through HITL—merged `Approved` / `Allowed for session & approved` / `Edited` tags right on the tool line.
     - **2-Line `ask_user` Q&A Cards**: Interactive clarifying questions preserve both the question and your reply inline (`💬 <question>` followed by `↳ <answer>`).
   - **Refined GitHub Dark Markdown**: Final answers stream in GitHub-flavored Markdown with blue inline code pills, syntax-highlighted code fences, styled blockquotes, bullet/numbered lists, and crisp tables.

   ![Interactive REPL Conversation](assets/img/agent_repl_main.png)

4. **Docked Approval Panel, Input Container & Centered Footer**:
   - **Docked Bottom Panels**: Sensitive tool approvals, clarifying questions, autocomplete menus, prompt queue previews, and slash-command outputs dock full-width directly above the input box so they remain accessible while you scroll through chat history.
   - **Multiline Input Container**: Full-width input box that expands dynamically up to 8 lines as you write.
   - **Centered Context-Aware Footer**: Displays live keyboard shortcuts for idle, streaming, and approval states, along with a queue badge (`⏳ N queued`) whenever background prompts are waiting.

---

### Multiline Editing & History Navigation

The input box supports natural editing and shell-like history navigation:

* **Insert a Newline (`\ + Enter`)**: End any line with a backslash `\` and press `Enter`. The backslash is automatically stripped, inserting a clean newline. The prompt box expands smoothly up to 8 lines high.
* **Submit Your Message (`Enter`)**: Press `Enter` on any line without a trailing backslash to send your prompt immediately.
* **Cursor Movement (`↑` / `↓` / `←` / `→`)**: Navigate freely between lines and characters.
* **Prompt History**:
  - Press `↑` on the first line to cycle back through previously submitted prompts.
  - Press `↓` on the last line to move forward in history.
  - *Note: Slash commands (`/model`, `/session`, etc.) are kept out of prompt history to keep your history clean.*
* **Quick Dismiss / Cancel (`Esc` / `Ctrl+C`)**:
  - Press `Esc` to close autocomplete dropdowns or cancel active generation and clear the queue.
  - Press `Ctrl+C` while generating to abort the current response, or press it when idle to exit cleanly.

---

### Tab Autocompletion

Press <kbd>Tab</kbd> at any point in the input field to trigger intelligent autocompletion:

* **Slash Commands**: Type `/` and press <kbd>Tab</kbd> to see all available root commands (`/model`, `/session`, `/task`, `/skill`, `/rag`, `/queue`, etc.).
* **Subcommands**: Type a command followed by a space (e.g., `/session ` or `/task `) and press <kbd>Tab</kbd> to view valid subcommands (`list`, `switch`, `search`, `export`, etc.).
* **Dynamic Entities**:
  - `/model set <Tab>`: Shows locally installed Ollama models with their disk sizes.
  - `/context set <Tab>`: Shows standard token presets (`4096`, `8192`, `16384`, `32768`, `65536`, `max`).
  - `/session switch <Tab>`: Lists recent session IDs with message counts.
  - `/task run <Tab>`: Lists saved tasks with descriptive titles.
  - `/skill show <Tab>`: Lists discovered skill identifiers.
  - `/rag load <Tab>`: Lists indexed RAG vector databases.
  - `/queue rm <Tab>`: Lists active queued prompts with live text previews.
* **File Paths**: Type `@` and press <kbd>Tab</kbd> to autocomplete files and directories in your current workspace.

---

### Attaching Files with `@-mentions`

Inject file contents or multimodal media directly into the model's context by referencing them with `@`:

```bash
# Attach a single source file
Explain the request validation logic in @src/api/routes.py

# Attach multiple files
Compare the schema in @models/v1.py with @models/v2.py

# Paths with spaces (use single or double quotes)
Review the notes in @"project docs/meeting_notes.md"

# Attach an entire directory tree (recursively loads text files)
Analyze the test coverage across @tests/
```

#### Supported Attachment Types

* **Code & Plain Text**: Loaded as UTF-8 context files and highlighted with full source path metadata.
* **Images**: `.png`, `.jpg`, `.jpeg`, `.webp`, `.gif`, `.svg`, `.bmp`, `.heic` are encoded and provided directly to vision-capable models.
* **Audio**: `.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`, `.aac` for audio-capable models.
* **Documents & Presentations**: `.pdf`, `.ppt`, `.pptx` documents are read and attached automatically.
* **Binary Protection**: Executables and arbitrary binary files with null bytes are safely skipped to avoid corrupting the model's prompt.

!!! tip "Safety with Code Decorators"
    Standard programming decorators such as `@staticmethod`, `@property`, `@app.route`, or `@dataclass` are automatically detected and preserved as literal text. Ollama Agent will only resolve an `@` token if a matching file or directory actually exists on disk.

#### Attachment Safety Limits

Default limits prevent accidentally exhausting context memory with massive files. You can customize these in `~/.ollama-agent/settings.yaml`:

```yaml
mentions:
  max_file_size: 1048576      # 1 MB max per individual file
  max_files: 100               # 100 files max during directory traversal
  max_total_size: 10485760     # 10 MB max total attached context per prompt
  max_completions: 200         # Maximum autocompletion candidates displayed
```

---

### Non-Blocking Prompt Queue

Unlike traditional CLI tools that lock the terminal while the model is responding, Ollama Agent features an **asynchronous FIFO prompt queue**. You can continue typing prompts or running slash commands even while a response is actively streaming or while the approval panel is open!

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant REPL as REPL Interface
    participant Queue as Prompt Queue (FIFO)
    participant Agent as Agent Execution Engine

    User->>REPL: Submit Prompt A
    REPL->>Agent: Begin streaming Response A
    Note over Agent: Response A is streaming...
    User->>REPL: Submit Prompt B
    REPL->>Queue: Enqueue Prompt B (Position #1)
    REPL-->>User: Visual cue: "⏳ Prompt added to queue (#1)"
    User->>REPL: Run `/model list`
    REPL->>User: Immediate display (non-blocking command!)
    Agent-->>REPL: Response A finished
    Queue->>Agent: Automatically dequeue Prompt B
    Agent->>REPL: Begin streaming Response B
```

* **Immediate Commands**: Fast inspection commands (such as `/model list`, `/effort`, `/context`, `/params list`, `/session list`, `/rag status`, `/rag list`, `/rag files`, `/queue`, and `/yolo`) execute immediately in the viewport without waiting for active generation to finish.
* **Queued Prompts**: Normal chat prompts, state-reloading commands (`/model set`, `/context set`, `/stealth`), and task executions are placed in the FIFO queue so they run cleanly after active generation or approval finishes.
* **Queue Panel**: When items are waiting, a persistent queue card appears above the input box showing pending prompt positions and snippets.
* **Queue Management**:
  - `/queue`: Display all queued prompts and their numerical positions.
  - `/queue rm <#>`: Remove a specific queued prompt (e.g., `/queue rm 2`).
  - `/queue clear`: Purge all queued prompts without interrupting the active stream.
  - Press <kbd>Esc</kbd> or <kbd>Ctrl+C</kbd> to abort the active generation and flush the queue simultaneously.

---

### Tool Approvals (Human-in-the-Loop), Clarifying Questions & YOLO Mode

When the agent (or a subagent) requests a sensitive tool—the built-in **`execute`**, **`write_file`**, **`edit_file`**, and **`delete`** tools, external **MCP tools**, or any tool/path configured under [`hitl`](configuration.md#human-in-the-loop-hitl-approval-policies)—execution pauses and opens the **docked Action Approval panel** anchored above the input box:

![Docked Action Approval Panel](assets/img/agent_repl_approval.png)

Because the panel is docked outside the chat viewport, it **stays visible while you scroll** through earlier messages and diffs to verify context. Once you make a decision, the panel closes (or advances to the next pending action): approved, allowed, and edited decisions merge directly into the tool's live single-line activity entry (for example, `✓ write_file  notes.txt  · Approved · 52 chars · 14ms`), while rejections and cancellations stay recorded as compact 1-line outcomes on the activity rail (for example, `✗ delete  notes.txt  · Rejected: keep fixture`).

#### Unified Keyboard Controls (TUI & CLI)

Both the docked TUI panel and interactive CLI prompts share the exact same single-key shortcuts:

* <kbd>y</kbd> (**Approve**): Execute this tool call once.
* <kbd>e</kbd> (**Edit arguments**): Modify arguments before running—opens a single-line command editor for `execute`, or a JSON argument editor for other tools (`Ctrl+S` or **Save & Run** to submit, `Esc` or **Back** to return to the menu in TUI).
* <kbd>n</kbd> (**Reject**): Reject execution immediately with no follow-up prompt.
* <kbd>r</kbd> (**Reject with reason**): Reject execution and enter a rationale sent back to the model so it can revise its approach.
* <kbd>d</kbd> (**Respond directly**): Shown when a tool's configured `allowed_decisions` mixes `respond` with other decisions; sends a direct text reply back to the model instead of running the tool (`Esc` returns to the menu in TUI).
* <kbd>a</kbd> (**Allow for session**): Approve this call and auto-approve subsequent calls to the same tool for the remainder of the current session.
* <kbd>c</kbd> or <kbd>Esc</kbd> (**Cancel**): Abort the active approval batch and return focus to the prompt input (`c` in CLI).

In the TUI vertical menu, you can also select actions with number keys (<kbd>1</kbd>–<kbd>7</kbd>), navigate with <kbd>↑</kbd>/<kbd>↓</kbd> or <kbd>j</kbd>/<kbd>k</kbd> and press <kbd>Enter</kbd>, or click an option directly. Only options permitted by the tool's configured `allowed_decisions` are displayed.

#### Batched Tool Calls & Parallel Subagent Interrupts

If the agent emits multiple sensitive tool calls in a single turn—or multiple parallel subagents pause for approval concurrently—each pending action is reviewed **one by one** with a progress indicator (`(1/N)`) and, for subagent calls, a purple `[<agent_name>]` badge in the header. Every action in the batch can independently be approved, edited, rejected, or allowed for the session before execution resumes.

!!! note "Unblocked Queue During Approvals"
    Your prompt input remains responsive while the approval panel is open. You can queue follow-up prompts or run immediate inspection commands while deciding how to handle pending actions.

#### Interactive Clarifying Questions (`ask_user`)

When blocked by genuine ambiguity or missing requirements, the agent (or a subagent) can invoke the built-in `ask_user` tool (`respond` decision):

* **Interactive TUI & CLI**: Displays a blue `💬 Agent Question` prompt in the docked panel (or an `Answer:` prompt in interactive CLI). Type your answer and press <kbd>Enter</kbd> to resume, or <kbd>Esc</kbd> to cancel. In the TUI, the exchange is recorded on the activity rail as a **2-line Q&A card** preserving both the question and your reply (`💬 <question>` followed by `↳ <answer>`).
* **YOLO Mode**: `ask_user` **never pauses YOLO runs**—instead, it immediately returns an autonomous fallback telling the agent to proceed using reasonable defaults and note its assumptions in the final response.
* **Non-Interactive (Non-TTY) Runs**: When `stdin` is not a TTY (such as pipes, scripts, or CI jobs), `ask_user` is omitted from the toolset and system prompt altogether so headless executions never stall on questions.

#### Session Hygiene & Pending Interrupt Restoration

* **Session-scoped auto-approvals reset cleanly**: Any tool granted via <kbd>a</kbd> (**Allow for session**) applies only to the active session. Running `/new`, `/clear`, `/session new`, `/session resume <id>`, or `/session switch <id>` clears all session auto-approvals so permissions never leak across conversations.
* **Resuming interrupted sessions**: If you switch back to a session that was paused waiting on a tool approval or an `ask_user` question (including inside a subagent), `/session resume <id>` automatically restores the pending interrupts and re-opens the docked approval panel so you can continue right where you left off.

#### YOLO Mode (`-y` / `/yolo on`)

For trusted automated tasks where you do not want confirmation pauses, enable **YOLO mode**:

* **Via CLI Flag**: Launch with `-y` or `--yolo` (e.g., `ollama-agent -y`).
* **In REPL**: Toggle dynamically with `/yolo`, `/yolo on`, or `/yolo off`.

When YOLO mode is active:

1. All tool approvals, configured path interrupts (`hitl.interrupt_read_paths` / `hitl.interrupt_write_paths`), and `ask_user` pauses are bypassed automatically (filesystem sandboxing, read-only `deny` protections, and execution timeouts remain enforced).
2. The header displays a bright red `YOLO: ON` badge.
3. The prompt chevron (`❯ `) and input border turn **red** as a prominent visual safety warning.

For fine-grained automation without full YOLO mode—such as whitelisting safe shell prefixes (`hitl.safe_commands`) or disabling prompts for specific read-only MCP tools (`hitl.tools`)—see [HITL Approval Policies](configuration.md#human-in-the-loop-hitl-approval-policies).

#### Stealth Mode (`-s` / `/stealth on`)

When you need confidential interactions without saving chat logs or state checkpoints to disk (`~/.ollama-agent/history.db`):

* **Via CLI Flag**: Launch with `-s` or `--stealth` (e.g., `ollama-agent -s`).
* **In REPL**: Toggle dynamically with `/stealth`, `/stealth on`, or `/stealth off`.
* **Visual Cue**: The header displays a purple `STEALTH: ON` badge, and the prompt chevron turns **purple**.
* *(If both YOLO and Stealth are enabled, the prompt chevron turns **amber / warm gold**).*
* **Zero Disk Offloading for RAG**: While stealth mode is active, oversized `rag_search` responses are truncated inline to fit the context budget instead of being written to `~/.ollama-agent/artifacts/rag/`.

---

### System Clipboard Integration

Ollama Agent integrates natively with your operating system's clipboard across macOS, Linux (Wayland & X11), and Windows:

* **Copying Output**: Click and drag with your mouse, or select text and press <kbd>Ctrl+Shift+C</kbd>, <kbd>Super+C</kbd>, or <kbd>Ctrl+Insert</kbd> to copy markdown or code blocks directly to your system clipboard.
* **Pasting Input**: Paste multiline prompts or code snippets into the input field using <kbd>Ctrl+V</kbd>, <kbd>Super+V</kbd>, or <kbd>Shift+Insert</kbd>.

---

## Slash Commands Reference

Slash commands provide complete control over model parameters, persistent sessions, skills, tasks, and system settings directly inside the REPL. Type `/` (or press <kbd>Tab</kbd> on `/`) to browse every available command with its description.

### General Commands

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/clear` | `/clear` | Clear the chat screen, reset session auto-approvals, and start a fresh session (alias for `/new`). |
| `/new` | `/new` | Start a fresh session with clean context, reset session auto-approvals, and clear the screen. |
| `/exit` | `/exit` *(alias: `/quit`)* | Exit Ollama Agent cleanly. |

### Model & Sampling Parameters

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/model` | `/model` or `/model list` | List all available local Ollama models with disk sizes and tool support flags. |
| `/model set` | `/model set <model_name>` | Switch the active model for the current conversation. |
| `/effort` | `/effort [<level>]` | View advertised model thinking options or set reasoning effort (`low`, `high`, `max`, `true`, `false`, `default`). |
| `/context` | `/context [set <size\|max>]` | View or set context window token limit (`num_ctx`) or set to `'max'`. |
| `/params` | `/params` or `/params list` | Display active sampling parameters (`temperature`, `top_p`, `top_k`, etc.) and their configuration sources. |
| `/params set` | `/params set <key> <val>` | Dynamically update a parameter (e.g., `/params set temperature 0.7`). |

### Session Management

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/session list` | `/session list` | List past conversation sessions with IDs, timestamps, and turn counts. |
| `/session switch` | `/session switch <id>` *(alias: `/session resume`)* | Switch to and resume a previous conversation thread, resetting session auto-approvals and restoring any pending HITL interrupts. |
| `/session new` | `/session new` | Start a brand new conversation session and reset session auto-approvals. |
| `/session search` | `/session search <query>` | Search conversation history across all sessions for keywords. |
| `/session export` | `/session export [output_path.md]` | Export the active conversation into a formatted Markdown document. |
| `/session delete` | `/session delete <id>` | Remove a session from local SQLite history. |

### Tasks & Skills

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/task list` | `/task list` | List all saved reusable prompt tasks. See [Saved Tasks](tasks.md). |
| `/task run` | `/task run <id> [var=val ...] [-y]` | Execute a saved task with dynamic variable substitutions and optional YOLO mode. |
| `/task view` | `/task view <id>` *(or `/task list`)* | Inspect the template prompt, model, and variables for a saved task. |
| `/task create` | `/task create [<id>]` | Launch an interactive agent-guided flow to create and save a new task. |
| `/task delete` | `/task delete <id>` | Delete a saved task file. |
| `/skill list` | `/skill list` | List all discovered procedural skills. See [Agent Skills](skills.md). |
| `/skill show` | `/skill show <name>` | Display instructions and metadata for a specific skill. |
| `/skill create` | `/skill create [<name>]` | Launch an interactive agent-guided flow to author a new skill package. |
| `/skill delete` | `/skill delete <name>` | Delete a skill package from disk. |

### Knowledge & RAG

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/rag status` | `/rag status` *(or `/rag`)* | Show the active RAG database name and any embedder model or prefix mismatch warning. |
| `/rag list` | `/rag list` | List all local vector databases (showing chunk count for the active DB). See [Local RAG Engine](rag.md). |
| `/rag create` | `/rag create <name>` | Create a new schema v2 Qdrant database collection. |
| `/rag load` | `/rag load <name>` | Load a vector database into the active session dynamically (zero graph reload). |
| `/rag unload` | `/rag unload` | Unload the current database and hide `rag_search` dynamically (zero graph reload). |
| `/rag add` | `/rag add <path> [--dir [--prune]]` | Incrementally index a file or directory tree; `--prune` removes indexed files deleted under the directory. |
| `/rag files` | `/rag files` | List all indexed source files and chunk counts in the active RAG database. |
| `/rag remove` | `/rag remove <path>` | Remove all indexed chunks for a specific source file from the active RAG database. |
| `/rag delete` | `/rag delete <name>` | Unload if active and permanently delete a RAG database (zero graph reload). |

!!! tip "Zero-Reload RAG Switching"
    `/rag load`, `/rag unload`, and `/rag delete` take effect immediately on the next model call via `RAGMiddleware`—switching knowledge bases never rebuilds the agent graph or restarts active MCP servers.

### Prompt Queue & Operational Toggles

| Command | Subcommands / Syntax | Description |
| :--- | :--- | :--- |
| `/queue` | `/queue` or `/queue list` | Inspect all pending prompts in the background FIFO queue. |
| `/queue rm` | `/queue rm <position>` | Remove a prompt from the queue by its number (e.g., `/queue rm 1`). |
| `/queue clear` | `/queue clear` | Purge all pending prompts from the queue. |
| `/yolo` | `/yolo [on \| off]` | Toggle or set YOLO mode (bypasses tool execution confirmations). |
| `/stealth` | `/stealth [on \| off]` | Toggle or set Stealth mode (runs in-memory without saving SQLite logs). |
| `/mcp list` | `/mcp list` | Check connection status of configured MCP tool servers. See [MCP Guide](mcp.md). |
| `/mcp reload` | `/mcp reload` | Reconnect MCP servers and rebuild tool definitions mid-session. |
| `/agents list` | `/agents list` | List configured specialized subagents with their model, context window, `RAG` opt-in column (`yes`/`-`), and MCP servers. See [Subagents](subagents.md). |

---

## Non-Interactive CLI Guide

Non-interactive mode is ideal for shell scripts, git hooks, CI/CD pipelines, and quick one-liners where you want immediate answers without entering the TUI.

Run Ollama Agent with `-p` or `--prompt` to trigger non-interactive execution:

```bash
ollama-agent -p "What is the command to find large files over 100MB in Linux?"
```

### Real-World CLI One-Liners & Recipes

#### 1. Smart Git Commit Messages
Pipe your staged git diff directly into Ollama Agent to draft clean, conventional commit messages:

```bash
git diff --staged | ollama-agent -p "Write a concise Conventional Commit message based on this diff. Output only the commit message."
```

#### 2. Automated Code Refactoring (with YOLO mode)
Combine `-y` with file attachments to refactor code in-place without manual approval prompts:

```bash
ollama-agent -y -p "Refactor @src/utils.py to use standard typing and add comprehensive docstrings."
```

#### 3. Generating Documentation into Files
Redirect agent output directly into project markdown documentation:

```bash
ollama-agent -p "Generate a comprehensive API documentation table for @src/api/v1/endpoints.py" > docs/endpoints.md
```

#### 4. Preloading RAG Knowledge Bases
Query an existing project knowledge base directly from the command line:

```bash
ollama-agent --rag engineering-handbook -p "What is our policy on database migrations?"
```

#### 5. Codebase Security & Quality Audits
Run a targeted security review across an entire folder:

```bash
ollama-agent -p "Review the code in @src/auth/ for common security flaws like timing attacks or SQL injection."
```

!!! note "Approvals & Clarifying Questions in CLI Mode"
    * **Interactive terminal (TTY)**: Sensitive tool calls prompt directly in the console using the same `y`/`e`/`n`/`r`/`d`/`a`/`c` shortcuts as the TUI, and `ask_user` prompts inline for an answer.
    * **Piped / headless (non-TTY)**: `ask_user` is automatically omitted, and any sensitive tool interrupt prints the action details and exits non-zero unless you pass `-y` / `--yolo` (or allow the tool/command in `settings.yaml`).

!!! warning "Combining Subcommands with `-p`"
    The `-p` / `--prompt` option is reserved for top-level non-interactive queries. It cannot be combined with subcommands such as `ollama-agent task` or `ollama-agent rag`.

---

## CLI Subcommands Quick Reference

In addition to top-level prompt execution, `ollama-agent` provides subcommands for headless administration of tasks, RAG databases, skills, and sessions.

### `task`: Saved Prompt Tasks

```bash
# List all saved tasks
ollama-agent task list

# Create a new saved task
ollama-agent task create code-review \
    --title "Code Review Assistant" \
    --task-prompt "Review the git diff against main and highlight bugs, complexity, and styling issues." \
    --task-model "gemma4:26b" \
    --task-effort "high" \
    [--force]

# Run a saved task with dynamic variable substitutions
ollama-agent task run code-review target_file=src/app.py -y
ollama-agent task run code-review --var target_file=src/app.py --var strict=true

# Delete a saved task
ollama-agent task delete code-review
```

For full details on templating and task options, see [Saved Tasks](tasks.md).

### `rag`: Local Vector Databases

```bash
# List all vector database collections
ollama-agent rag list

# Create a new RAG database collection
ollama-agent rag create project-docs

# Ingest a single file, an entire directory, or sync deletions with --prune
ollama-agent rag add project-docs ./docs/architecture.pdf
ollama-agent rag add project-docs ./src --dir
ollama-agent rag add project-docs ./src --dir --prune

# Inspect indexed source files and chunk counts
ollama-agent rag files project-docs

# Remove a single indexed file from the collection
ollama-agent rag remove project-docs ./docs/architecture.pdf

# Delete a collection
ollama-agent rag delete project-docs
```

For hybrid retrieval, structure-aware chunking, and embedding configuration, see [Local RAG Engine](rag.md).

### `skill`: Procedural Skills

```bash
# List all installed skills
ollama-agent skill list

# Inspect instructions for a skill
ollama-agent skill show api-design

# Create a new skill
ollama-agent skill create api-design \
    --description "RESTful and OpenAPI standards" \
    --instructions "Ensure all endpoints use nouns and camelCase properties." \
    [--force]

# Delete a skill
ollama-agent skill delete api-design
```

For structuring multi-file skills and custom scripts, see [Agent Skills](skills.md).

### `session`: Chat History Management

```bash
# List saved sessions with timestamps and message counts
ollama-agent session list

# Search past conversations by keyword
ollama-agent session search "database migration"

# Export a session transcript to a Markdown document
ollama-agent session export 4d7e2a1b -o ./exports/session_summary.md

# Delete a session from SQLite history
ollama-agent session delete 4d7e2a1b
```

### `mcp` & `agents`: Tool & Subagent Inspection

```bash
# Check connectivity and tool definitions for configured MCP servers
ollama-agent mcp list

# List configured specialized subagents
ollama-agent agents list
```

---

## Global CLI Flags Reference

All global flags can be used when launching either the interactive REPL or non-interactive CLI:

| Flag | Short | Type | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `--model` | `-m` | `string` | Configured default in `settings.yaml` | Specify the Ollama model to use for this execution. |
| `--prompt` | `-p` | `string` | `None` | Run in non-interactive mode with the specified prompt string. |
| `--effort` | `-e` | `string` | `default` | Set reasoning effort level (dynamically matched to model-supported values, e.g. `low`, `high`, `max`, or boolean toggles). |
| `--num-ctx` | `-c` | `int \| str` | `10000` | Set context window size in tokens (`num_ctx`) or set to `'max'`. |
| `--language`, `--lang` | `-l` | `string` | System locale (fallback `en`) | Set interface language code (`en`, `es`, `fr`, `de`, `it`, `pt`, `zh`, `ja`, `ru`, `hi`, `ko`, `ar`, `tr`, `pl`, `nl`, `uk`). |
| `--builtin-tool-timeout`| `-t` | `int` | `30` | Execution timeout in seconds for built-in tools (including shell commands). |
| `--yolo` | `-y` | `flag` | `false` | Enable YOLO mode (bypasses all tool execution confirmation prompts). |
| `--stealth` | `-s` | `flag` | `false` | Enable stealth mode (runs in-memory without saving conversation history to SQLite). |
| `--rag` | — | `string` | `None` | Preload and activate a named RAG database collection at launch. |
| `--allow-traversal` | — | `flag` | `false` | Allow filesystem tools to read and write outside the current working directory. |
| `--no-allow-traversal` | — | `flag` | `true` | Sandbox filesystem operations strictly to the current working directory (default). |
| `--config-reset` | — | `string` | `None` | Reset configuration files to defaults: `all`, `system-prompt`, or `config-file`. |

---

## Pro Tips & Best Practices

1. **Automatic Memory Summarization**:
   Don't worry about hitting context limits during long conversations. Ollama Agent continuously tracks token usage and automatically summarizes earlier dialogue turns in the background when the threshold is reached, preserving the active instructions and recent messages. See [Memory & Guidelines](memory.md).

2. **Reasoning Effort Optimization**:
   Tune your reasoning effort with `-e` or `/effort`:
   - Use lower effort levels (e.g. `low`) for fast, lightweight code edits, commit messages, and simple queries.
   - Use higher effort levels (e.g. `high` or `max`) for complex multi-file architectural refactors, debugging subtle race conditions, or algorithmic analysis.

3. **Sandboxing by Default**:
   By default, Ollama Agent restricts file tools to the current working directory (`--no-allow-traversal`). If your project references shared libraries or configuration files in parent folders, launch with `--allow-traversal` to permit safe access across directories.

4. **Combine Mentions with RAG**:
   For the best results on large codebases, index your extensive project documentation into a RAG database (`ollama-agent --rag docs`), and use `@-mentions` (`@src/main.py`) to inject the exact files you want the model to edit.

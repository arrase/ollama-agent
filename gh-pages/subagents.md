# Specialized Custom Subagents

**Subagents** allow you to delegate complex, specialized tasks—such as deep code reviews, automated web research, or database audits—to dedicated AI agents operating with complete **context isolation**. Each subagent can run its own specialized Ollama model, hold an independent context window, and wield tailored toolsets, returning only a crisp, synthesized answer to your main conversation.

```mermaid
flowchart TD
    MainAgent["Main Conversation (Main Agent)"] -->|"Delegates Task"| SubagentGraph
    
    subgraph SubagentGraph ["Subagent Sandbox (Context Isolated)"]
        SubModel["Specialized Model\n(e.g., qwen2.5-coder:32b)"]
        SubPrompt["Role-Specific System Instructions"]
        SubTools["Dedicated MCP Servers, Built-in Tools\n& Opt-In RAG (use_rag: true)"]
        SubSkills["Inherited Skills (/system_skills/ & /skills/)"]
        SubMemory["Inherited Memory & Guidelines (LiveMemoryMiddleware)"]
    end
    
    SubagentGraph -->|"Synthesized Result Only"| MainAgent
```

---

## 2-Minute Quickstart: Defining a Subagent

Subagents are configured in your global settings file (`~/.ollama-agent/settings.yaml`) under the `subagents` key.

### 1. Add a Subagent to `settings.yaml`

Open `~/.ollama-agent/settings.yaml` and define a dedicated code review specialist:

```yaml
subagents:
  - name: "code-reviewer"
    description: "Specialist in analyzing code quality, architecture patterns, and security vulnerabilities. Use when reviewing code files, pull requests, or diffs."
    model: "qwen2.5-coder:32b"
    context_window: 32768
    system_prompt: |
      You are {{ subagent.name }}, an expert code reviewer.
      Analyze code for security flaws, memory leaks, performance bottlenecks, and adherence to clean architecture principles.
      Provide concise, actionable recommendations with line-by-line examples.
```

### 2. Verify Your Configuration

Check that your subagent is registered and ready:

=== "Interactive REPL"
    ```text
    /agents
    ```

=== "Command Line (CLI)"
    ```bash
    ollama-agent agents list
    ```

You will see a formatted table showing the agent name, description, assigned model, context window limit, **RAG** opt-in status (`yes` when `use_rag: true`, `-` otherwise), and active MCP servers.

### 3. Put Your Subagent to Work

Start `ollama-agent` and delegate a task either automatically or explicitly:

```text
>>> Review the changes in src/auth/jwt.py for potential timing attacks and memory leaks.
```

The orchestrator recognizes that this matches the **code-reviewer** expertise, spins up the subagent in an isolated sandbox with `qwen2.5-coder:32b`, analyzes the file, and returns a clean report directly to your chat!

---

## The Context Isolation Advantage

Why delegate work to a subagent instead of letting the main model do everything in one thread?

In standard AI workflows, complex tasks like reading a dozen files, running linters, or scouring web search results fill the context window rapidly. This leads to **context bloat**, forgotten user instructions, degraded reasoning, and sluggish responses.

Subagents solve this through structural advantages:

* **Zero Conversation Clutter**: The subagent executes all intermediate steps, tool calls, and trial-and-error reasoning loops inside its own private context. Only the final synthesized result is posted back to your main chat.
* **Specialized Model per Task**: Keep your main session on a fast, snappy model (e.g., `mistral-small:24b` or `llama3.1:8b`) while offloading heavy code auditing to a heavyweight specialist (e.g., `qwen2.5-coder:32b`).
* **Custom Context Budgets**: Grant a code-reading subagent a generous 32K or 64K context window without wasting system RAM keeping that context permanently active in your primary conversation.
* **Focused Tool Scopes**: Equip a subagent with only the exact tools it needs (like Git commands or SQL clients), eliminating tool confusion and hallucinated parameters.

---

## How Delegation Works

You can invoke subagents naturally—either by letting the orchestrator pick the right specialist or by naming the subagent directly.

### 1. Automatic Delegation

The main agent continuously analyzes your requests against the `description` of each configured subagent. If your prompt matches a subagent's domain, the main agent automatically delegates the task:

```text
>>> Find any SQL injection risks in our query builder under src/db/
```

*The main agent matches this query to your `db-analyst` or `code-reviewer` subagent, passes the relevant context, waits for the result, and presents the conclusion.*

### 2. Explicit Delegation

You can explicitly instruct the agent to use a specific subagent:

```text
>>> Use the code-reviewer subagent to analyze git diff HEAD~1.
```

```text
>>> Ask the web-researcher subagent to find the latest migration guide for Pydantic v2.
```

### 3. Built-in Tool Access & Inherited Context

All subagents—both the built-in `general-purpose` subagent and custom subagents declared in `settings.yaml`—are fully autonomous and automatically inherit the parent agent's core environment, memory, and capabilities:

* **Long-Term Memory & Guidelines (`LiveMemoryMiddleware`)**: Subagents automatically inherit the parent agent's **Long-Term Memory and Guidelines** via `LiveMemoryMiddleware` (`MEMORY.md` mounted at `/agent/MEMORY.md`, global `~/.ollama-agent/AGENTS.md`, and project `AGENTS.md`). Any memory updates or project conventions are immediately reflected inside delegated subagent turns.
* **Agent Skills (`SKILL_ROOTS`)**: Subagents automatically inherit access to all built-in and custom [Agent Skills](skills.md) across `SKILL_ROOTS` (`/system_skills/` and `/skills/`, mapped to `~/.ollama-agent/skills/`).
* **Conversation History Search (`search_past_conversations`)**: Subagents have built-in access to `search_past_conversations` to search past conversations by keyword or inspect full session transcripts via `session_id`.
* **Filesystem & Terminal Tools (`FilesystemPermission`)**: Read files, write files, apply targeted diff edits, delete files (`delete`), list directory trees, search via grep/glob, and run bash commands, governed by the same `FilesystemPermission` rules as the parent agent (enforcing read-only protection on `/system_skills/**`, `/agent/AGENTS.md`, and `/project/**`, read-write access on `/skills/**`, `/tasks/**`, and `/agent/MEMORY.md`, plus any configured `hitl.interrupt_read_paths` / `hitl.interrupt_write_paths`).
* **Interactive Clarifying Questions (`ask_user`)**: In interactive sessions, subagents inherit `ask_user` (`respond` decision) to ask clarifying questions when blocked (falling back autonomously in YOLO mode and omitted in non-TTY runs).
* **Dynamic RAG Access (`general-purpose` vs. Custom `use_rag: true`)**:
    * The built-in **`general-purpose`** subagent automatically receives `RAGMiddleware` and inherits `rag_search` dynamically whenever a RAG knowledge base is loaded—enabling zero-config context quarantine for multi-document searches (as used by the built-in `rag-research` [skill](skills.md#system-skills-vs-user-skills)).
    * Custom subagents declared in `settings.yaml` default to **`use_rag: false`** to keep their tool schemas minimal. Add `use_rag: true` on any custom subagent to attach `rag_search` and `RAGMiddleware`, giving it live access to `# ACTIVE RAG KNOWLEDGE BASE`, `# RAG POLICY`, and instant `/rag load`/`unload`/`delete` switching with zero reload.
* **Dedicated vs. Inherited MCP Tools**:
    * Custom subagents declared in `settings.yaml` receive the built-in tools, `ask_user` (in interactive sessions), `rag_search` (only when `use_rag: true` and a database is active), and any dedicated servers listed in their own `mcp_servers` block—they do **not** inherit the primary agent's global MCP servers from [mcp.json](mcp.md).
    * Only the built-in `general-purpose` subagent inherits the primary agent's global MCP tools configured in [mcp.json](mcp.md).
* **Inherited HITL Guardrails**: Subagents automatically require approval for sensitive built-in tools (`execute`, `write_file`, `edit_file`, `delete`) and their attached MCP tools, inheriting `hitl.tools` and `hitl.safe_commands` from `settings.yaml` unless overridden via `interrupt_on`.

### 4. Real-Time UI Attribution

Even though a subagent's internal token stream and intermediate reasoning remain isolated from your main conversation (`subgraphs=True` filters `messages` events to the root namespace), custom tool events (`tool_call` and `tool_output`) stream live across subgraph boundaries. `stream_tool_events_mw` tags both the parent `task` delegation call (via `subagent_type`) and every tool executed inside the subagent (via `lc_agent_name` in runtime metadata when `lc_subagent_tool_call_id` is present) with `[<agent_name>]`:

=== "Interactive REPL (TUI)"
    ```text
    │ ✓ [code-reviewer] task  Review auth module for security issues · 1540 chars · 3.2s
    │ ✓ [code-reviewer] read_file  src/auth/jwt.py · 4120 chars · 12ms
    │ ✓ [code-reviewer] grep  verify_token (src/) · 185 chars · 9ms
    ```

=== "Command Line (CLI)"
    ```text
      ✦ [code-reviewer] Calling tool: task
      ✦ [code-reviewer] Calling tool: read_file
      ✓ [code-reviewer] Tool output received (4120 chars)

      ✦ [code-reviewer] Calling tool: grep
      ✓ [code-reviewer] Tool output received (185 chars)

      ✓ [code-reviewer] Tool output received (1540 chars)
    ```

You can always see which specialist is working and which tools it is invoking in real time while keeping your primary chat free of intermediate reasoning noise.

### 5. Subagent HITL Approvals & Parallel Interrupts

When a subagent calls a sensitive tool (such as `execute`, `write_file`, `edit_file`, `delete`, or an MCP tool) or asks a clarifying question via `ask_user`, the interrupt surfaces cleanly in the docked TUI `ApprovalPanel` or CLI prompt with a `[<agent_name>]` badge so you always know which subagent is requesting the action.

If the main agent delegates to multiple subagents in parallel—or a subagent queues a batch of sensitive tool calls—each pending action is reviewed **individually** with a `(step/total)` progress counter and its `[<agent_name>]` badge, supporting the full unified shortcut set (`y` approve, `e` edit arguments, `n` reject, `r` reject with reason, `d` respond directly when `respond` is included in mixed decisions, `a` allow for session, `c`/`Esc` cancel). Decisions are mapped back to their respective LangGraph interrupt IDs before execution resumes.

---

## Configuration Reference

Subagents are defined as a list under the `subagents:` block in `~/.ollama-agent/settings.yaml`.

### Subagent Fields

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | `string` | **Yes** | Unique identifier for the subagent (e.g. `code-reviewer`, `db-analyst`). Must be lowercase and hyphen-separated. |
| `description` | `string` | **Yes** | Comprehensive description of what this subagent does and when it should be invoked. Crucial for automatic delegation. |
| `system_prompt` | `string` | **Yes** | Role-specific system instructions. Supports Jinja2 templating. |
| `model` | `string` | No | Custom Ollama model tag (e.g. `qwen2.5-coder:32b`). If omitted, inherits the `model.name` from your main settings. |
| `context_window` | `integer` \| `string` | No | Token limit for this subagent's context window (e.g., `32768` or `"max"`). Inherits main settings if omitted or set to `0`. |
| `mcp_servers` | `list` | No | List of dedicated MCP server definitions attached exclusively to this subagent. |
| `interrupt_on` | `map[string, bool \| list[string]]` | No | Per-subagent HITL approval overrides merged on top of global `hitl.tools`. Set a tool to `false` to skip approval, `true` for default decisions (`approve`, `edit`, `reject`), or a non-empty list of allowed decisions (`approve`, `edit`, `reject`, `respond`). |
| `use_rag` | `boolean` | No | Opt-in flag (default `false`). When `true`, attaches `rag_search` and `RAGMiddleware` so this subagent dynamically inherits the active RAG database, corpus manifest, and policy whenever a database is loaded (displayed in the `RAG` column of `/agents list`). |

### Jinja2 Prompt Templating

Your `system_prompt` can use Jinja2 variables to adapt dynamically to your current environment and model configuration:

| Variable | Available Properties | Description |
| :--- | :--- | :--- |
| `{{ subagent }}` | `name`, `description`, `model`, `context_window`, `use_rag` | The configuration properties of the current subagent. |
| `{{ model_settings }}` | `name`, `base_url`, `context_window`, `reasoning_effort`, `temperature` | The primary agent's global model settings. |

#### Example: Adapting Prompt Depth to Reasoning Effort

```yaml
system_prompt: |
  You are {{ subagent.name }}, a {{ subagent.description }}.
  {% if model_settings.reasoning_effort in ['high', 'max'] %}
  Conduct a rigorous, exhaustive analysis. Examine subtle edge cases, race conditions, and theoretical attack vectors.
  {% else %}
  Focus on the most impactful defects, architectural clarity, and immediate fixes.
  {% endif %}
```

### Dedicated MCP Server Fields

When defining servers in `mcp_servers`:

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | `string` | **Yes** | Identifier for the MCP server (e.g. `git`, `brave-search`). |
| `command` | `string` | **Yes** | Executable binary to spawn (e.g., `uvx`, `npx`, `python`). |
| `args` | `list[string]` | No | Command-line arguments passed to the binary. |
| `env` | `map[string, string]` | No | Environment variables with `${VAR}` dynamic variable expansion support. |

### Per-Subagent HITL Overrides (`interrupt_on`)

Each subagent can fine-tune which tools pause for human review without changing your global defaults. Entries in `interrupt_on` merge on top of `hitl.tools` (subagent keys win per tool name, while all other global `hitl.tools` overrides, `hitl.safe_commands`, and sensitive tool defaults remain active):

```yaml
subagents:
  - name: "code-reviewer"
    description: "Specialist in analyzing code quality, git diffs, and security vulnerabilities."
    system_prompt: "You are an expert code reviewer."
    mcp_servers:
      - name: "git"
        command: "uvx"
        args: ["mcp-server-git"]
    interrupt_on:
      git_status: false               # Skip approval for read-only git inspection
      git_diff: false
      execute: ["approve", "reject"]  # Allow approve/reject only (no argument editing)
      delete: ["approve", "reject"]
```

Valid decision names in a list are `approve`, `edit`, `reject`, and `respond`; empty lists or unrecognized names are rejected at startup. Including `respond` alongside other decisions adds a **Respond directly (`d`)** option to the approval menu, while `["respond"]` alone opens a direct text response prompt. Path-based rules (`hitl.interrupt_read_paths` and `hitl.interrupt_write_paths`) compose with `hitl.tools` / `interrupt_on` (for example, setting `write_file: false` with `interrupt_write_paths: ["/agent/**"]` auto-approves workspace writes while pausing `/agent/**` writes) and respect `yolo_mode`, session `auto_approved_tools`, and subagent `[<agent_name>]` badges dynamically without a graph reload. For global HITL settings, see [HITL Approval Policies](configuration.md#human-in-the-loop-hitl-approval-policies).

---

## Practical Recipes

### Recipe 1: Senior Code Reviewer

A dedicated reviewer powered by the state-of-the-art `qwen2.5-coder:32b` model with dedicated Git inspection tooling and deep reasoning logic:

```yaml
subagents:
  - name: "code-reviewer"
    description: "Expert software engineer specializing in code quality, architecture patterns, performance optimization, and security audits. Invoke whenever the user asks for a code review, PR check, or diff analysis."
    model: "qwen2.5-coder:32b"
    context_window: 32768
    system_prompt: |
      You are a Senior Principal Code Reviewer.
      When reviewing code:
      1. Verify correctness, concurrency safety, and error handling.
      2. Check for security flaws (OWASP Top 10, injection, timing attacks).
      3. Suggest idiom and clean code improvements.
      
      {% if model_settings.reasoning_effort in ['high', 'max'] %}
      Perform deep verification of all edge cases and trace data flows exhaustively.
      {% else %}
      Focus on critical defects, performance bottlenecks, and clear code patterns.
      {% endif %}
      
      Structure your report with:
      - Executive Summary
      - Critical Issues (with line numbers & suggested diffs)
      - Non-Critical Suggestions & Clean Code Advice
    mcp_servers:
      - name: "git"
        command: "uvx"
        args: ["mcp-server-git"]
        env:
          GIT_PYTHON_REFRESH: "quiet"
```

**Workflow Example:**

```text
>>> Review my uncommitted changes and tell me if anything breaks backward compatibility.
```

---

### Recipe 2: Deep Web Researcher

A specialized subagent equipped with Brave Search to investigate technical documentation, APIs, and online resources without loading search noise into your main chat:

```yaml
subagents:
  - name: "web-researcher"
    description: "Technical researcher specializing in searching the web, evaluating official documentation, and retrieving up-to-date developer information. Invoke when current documentation, libraries, or external web queries are needed."
    model: "llama3.1:8b"
    context_window: 16384
    system_prompt: |
      You are a Technical Research Analyst.
      Your job is to search the web for accurate, up-to-date technical information and documentation.
      
      Guidelines:
      - Synthesize information from multiple reputable sources.
      - Quote exact version numbers, API signatures, and configuration flags.
      - Always cite your source URLs at the end of your response.
      - Return a concise, structured brief. Do not dump raw search results.
    mcp_servers:
      - name: "brave-search"
        command: "npx"
        args: ["-y", "@modelcontextprotocol/server-brave-search"]
        env:
          BRAVE_API_KEY: "${BRAVE_API_KEY}"
```

**Workflow Example:**

```text
>>> Check the web for the latest breaking changes introduced in LangChain 0.3.
```

---

### Recipe 3: RAG Documentation Specialist (`use_rag: true`)

A dedicated corpus researcher that opts into the active RAG knowledge base via `use_rag: true`, keeping large multi-document search results quarantined out of your primary conversation:

```yaml
subagents:
  - name: "docs-researcher"
    description: "Research specialist for cross-document synthesis over the active RAG knowledge base (specs, PDFs, RFCs, and indexed codebases). Invoke when deep citation-backed research across indexed documents is needed."
    context_window: 32768
    use_rag: true
    system_prompt: |
      You are a Technical Documentation Researcher.
      Use rag_search with targeted filters (filename, extensions, path_prefix) and expand_neighbors=True when context is cut off.
      Inspect offloaded files under /agent/artifacts/rag/ selectively with grep or read_file.
      Return a concise, evidence-backed summary with exact source paths and line or page citations.
```

Verify that RAG opt-in is enabled with `/agents list` (or `ollama-agent agents list`):

```text
╭─────────────────┬──────────────────────────────────────┬──────────────────────┬────────────────────┬─────┬─────────────╮
│ Name            │ Description                          │ Model                │ Context            │ RAG │ MCP Servers │
├─────────────────┼──────────────────────────────────────┼──────────────────────┼────────────────────┼─────┼─────────────┤
│ code-reviewer   │ Specialist in analyzing code...      │ qwen2.5-coder:32b    │ 32768              │ -   │ git         │
│ docs-researcher │ Research specialist for cross-doc... │ gemma4:26b (inher... │ 32768              │ yes │ -           │
╰─────────────────┴──────────────────────────────────────┴──────────────────────┴────────────────────┴─────┴─────────────╯
```

!!! tip "Zero-Config Alternative"
    If you do not define a custom RAG subagent, the built-in `general-purpose` subagent automatically inherits active RAG access via `RAGMiddleware` and pairs with the built-in `rag-research` skill to quarantine broad corpus exploration automatically.

---

## Pro Tips & Best Practices

### 1. Write Trigger-Rich Descriptions for Auto-Delegation

The primary orchestrator relies heavily on the `description` field to decide when to delegate. Ensure your description includes:
* The subagent's role and domain expertise.
* Clear action verbs ("audit", "review", "search", "optimize", "query").
* Concrete file types or triggers ("Python files", "git diffs", "SQL migrations", "external API documentation").

!!! tip "Good vs. Poor Description"
    * ❌ **Vague**: `"Reviews code."`
    * ✅ **Actionable**: `"Specialist in analyzing code quality, architecture patterns, and security vulnerabilities. Use when reviewing code files, pull requests, or diffs."`

### 2. Right-Size Context Windows

* **General / Web Agents**: A `16384` (16K) context window is usually plenty for web searches and quick syntheses, saving system memory.
* **Code / Architecture Reviewers**: Codebases benefit from a `32768` (32K) or `65536` (64K) context window so the subagent can inspect multiple interdependent source files at once.
* Setting `context_window: 0` or omitting the field inherits whatever context window you configured for your primary model.

### 3. Pair Fast Chat Models with Heavy Specialist Subagents

For the best daily developer experience, set your primary model in `settings.yaml` to a fast, responsive model for fluid conversation, and let subagents spin up larger models on demand:

```yaml
# ~/.ollama-agent/settings.yaml
model:
  name: "qwen2.5:7b"     # Fast, lightweight conversational driver
  context_window: 16384

subagents:
  - name: "deep-auditor"
    model: "qwen2.5-coder:32b"  # Heavyweight specialist called only when needed
    context_window: 32768
    description: "Deep code auditor for security, architectural refactoring, and complex bug hunts."
    system_prompt: "You are an elite software auditor..."
```

### 4. Isolate MCP Tools to Avoid Tool Hallucination

If you attach every MCP server globally in `mcp.json`, the model has to browse dozens of tool definitions on every single turn. By moving specialized servers (like PostgreSQL query tools, GitHub APIs, or search engines) into specific subagent `mcp_servers`, your main model stays nimble and free of tool confusion.

---

## Next Steps

* Index and query local docs, PDFs, and codebases with the [Local RAG Engine](rag.md).
* Connect external developer tools using [Model Context Protocol (MCP)](mcp.md).
* Teach your subagents domain procedures with [Agent Skills](skills.md).
* Explore interactive shortcuts and slash commands in the [CLI & REPL Interface Guide](cli_repl.md).
* Review global settings in the [Configuration Reference](configuration.md).

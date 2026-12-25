# ExoCore Universal Ecosystem Integrations Guide

**by Lazarus Lab AI / Lance Duncan**

ExoCore plugs cleanly into **25+ coding agents, AI IDEs, desktop clients, local model runners, and OpenAI-compatible cloud APIs** through two zero-bloat, zero-PyTorch interfaces:

1. **Zero-Bloat 7-Tool MCP Server** — **Stdio** (`exocore mcp`, `< 60 ms` pure-stdlib cold boot, newline-delimited JSON-RPC 2.0 + LSP `Content-Length` framing) **AND** **Streamable HTTP** (`POST http://127.0.0.1:18080/mcp`, MCP `2025-03-26`, lazy-loaded inside `exocore serve` with optional Bearer `401` auth). Exposes strictly **7 tools** (`< 4 KB` total schema) and answers `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/templates/list`, `prompts/list`, and `logging/setLevel`.
2. **Socketed OpenAI-Compatible Proxy (`exocore serve`)** — Drop-in base URL `http://127.0.0.1:18080/v1` with `< 0.5 ms` casual-chat zero-drift passthrough, `X-ExoCore-Mode: raw` 100% unmodified passthrough, automatic `/v1` upstream URL normalization (no `/v1/v1` duplication), SSE streaming passthrough, client tool preservation, and `OPTIONS` CORS preflight (`204 No Content`) for browser and Electron apps.

> **Placeholders used below:** Replace `/path/to/exocore` with your local ExoCore clone path (or omit `PYTHONPATH` if installed into your active Python environment via `pip install -e .`). Optional MCP flags:
> - `--workspace-root /path/to/your/repo` — fail-closed directory confinement for CodeGraph and file paths.
> - `--vault-db /path/to/exocore_knowledge_vault.sqlite` — attach the 1,539-entry offline STEM Knowledge Vault in strictly read-only (`mode=ro`, zero writes) mode.

---

## Quick Compatibility Matrix

| Ecosystem | Category | Stdio MCP (`exocore mcp`) | Streamable HTTP (`POST /mcp`) | OpenAI Base URL (`/v1`) |
|---|---|---:|---:|---:|
| **Antigravity** | CLI / Agent IDE | Yes | Yes | — |
| **Claude Code** | CLI Coding Agent | Yes | Yes | — |
| **OpenAI Codex CLI** | CLI Coding Agent | Yes | Yes | Yes |
| **Gemini CLI** | CLI Coding Agent | Yes | Yes (`httpUrl`) | — |
| **OpenCode** | CLI Coding Agent | Yes (`local`) | Yes (`remote`) | Yes (`provider`) |
| **Goose** | CLI Coding Agent | Yes (`stdio`) | Yes (`streamable_http`) | Yes |
| **Aider** | CLI Coding Agent | — | — | Yes |
| **T3 Code** | Agent Control Plane | Inherited / UI | Inherited / UI | Yes |
| **Cursor** | AI IDE | Yes | Yes | Yes |
| **VS Code + GitHub Copilot** | AI IDE | Yes (`stdio`) | Yes (`http`) | — |
| **Windsurf** | AI IDE | Yes | Yes (`serverUrl`) | — |
| **Cline** | IDE Extension | Yes | Yes (`streamableHttp`) | Yes |
| **Roo Code** | IDE Extension | Yes | Yes (`streamableHttp`) | Yes |
| **Continue.dev** | IDE Extension | Yes | Yes | Yes (`apiBase`) |
| **Zed** | AI Editor | Yes (`context_servers`) | Yes (`url` + `headers`) | Yes |
| **Claude Desktop** | Desktop App | Yes | — | — |
| **LM Studio** | Desktop + Local Runner | Yes (`mcp.json`) | Yes (`mcp.json`) | Upstream (`:1234/v1`) |
| **Ollama** | Local Runner | — | — | Upstream (`:11434/v1`) |
| **`llama.cpp` (`llama-server`)** | Local Runner | — | — | Upstream (`:8080`) |
| **vLLM / SGLang / MLX-LM** | Local Runners | — | — | Upstream (`:8000` / `:30000` / `:8080`) |
| **Open WebUI / AnythingLLM / Jan / Cherry Studio** | Web & Desktop UIs | Cherry Studio / AnythingLLM | Yes (CORS ready) | Yes (`:18080/v1`) |
| **xAI Grok / OpenRouter / DeepSeek / Together / Groq / Fireworks** | Cloud OpenAI APIs | Pair with any MCP client | Pair with any MCP client | Upstream (`--allow-non-loopback-upstream`) |

---

## Starting ExoCore Streamable HTTP + OpenAI Proxy (Shared Server)

Whenever a client connects via Streamable HTTP (`http://127.0.0.1:18080/mcp`) or OpenAI-compatible HTTP (`http://127.0.0.1:18080/v1`), start one shared ExoCore server:

```bash
# Local upstream example (Ollama on :11434/v1; /v1 suffix is normalized automatically)
exocore serve \
  --upstream http://127.0.0.1:11434/v1 \
  --host 127.0.0.1 \
  --port 18080 \
  --vault-db ./exocore_knowledge_vault.sqlite
```

Optional Bearer authentication (enforced identically on `/v1/*` and `/mcp`; `/health` stays open and `OPTIONS` preflight returns `204`):

```bash
# Create a local token file (chmod 600) and require Bearer auth on clients
exocore serve \
  --upstream http://127.0.0.1:11434/v1 \
  --host 127.0.0.1 \
  --port 18080 \
  --api-key-file ./exocore.token
```

Verify the server and Streamable HTTP MCP endpoint:

```bash
curl -s http://127.0.0.1:18080/health

curl -s http://127.0.0.1:18080/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

---

## 1. CLI Coding Agents

### Antigravity

Config file: `~/.gemini/config/mcp_config.json`

**Stdio transport (recommended for zero-daemon local use):**

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server", "--workspace-root", "/path/to/your/repo"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    }
  }
}
```

**Streamable HTTP transport (connect to a running `exocore serve`):**

```json
{
  "mcpServers": {
    "exocore-http": {
      "url": "http://127.0.0.1:18080/mcp",
      "headers": {
        "Authorization": "Bearer ${EXOCORE_API_KEY}"
      }
    }
  }
}
```

---

### Claude Code

**CLI one-liner (Stdio):**

```bash
claude mcp add --transport stdio \
  -e PYTHONPATH=/path/to/exocore \
  -e PYTHONDONTWRITEBYTECODE=1 \
  exocore -- python3 -B -m exocore.mcp_server
```

**CLI one-liner (Streamable HTTP):**

```bash
claude mcp add --transport http exocore http://127.0.0.1:18080/mcp
```

**Project-scoped `.mcp.json` (checked into a workspace root) or user-scoped `~/.claude.json`:**

```json
{
  "mcpServers": {
    "exocore": {
      "type": "stdio",
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    }
  }
}
```

For Streamable HTTP in `.mcp.json` / `~/.claude.json`, set `"type": "http"` and `"url": "http://127.0.0.1:18080/mcp"`.

---

### OpenAI Codex CLI

**CLI one-liner (Stdio or Streamable HTTP):**

```bash
# Local Stdio
codex mcp add exocore \
  --env PYTHONPATH=/path/to/exocore \
  --env PYTHONDONTWRITEBYTECODE=1 \
  -- python3 -B -m exocore.mcp_server

# Or Streamable HTTP
codex mcp add exocore-http --url http://127.0.0.1:18080/mcp
```

**Manual config in `~/.codex/config.toml` (or project `.codex/config.toml`):**

```toml
[mcp_servers.exocore]
command = "python3"
args = ["-B", "-m", "exocore.mcp_server"]

[mcp_servers.exocore.env]
PYTHONPATH = "/path/to/exocore"
PYTHONDONTWRITEBYTECODE = "1"
```

Streamable HTTP in `~/.codex/config.toml`:

```toml
[mcp_servers.exocore_http]
url = "http://127.0.0.1:18080/mcp"
bearer_token_env_var = "EXOCORE_API_KEY"
```

Verify inside Codex CLI with `codex mcp list` or `/mcp`.

---

### Gemini CLI

Config file: `~/.gemini/settings.json` (global) or `.gemini/settings.json` (project).

> **Important Gemini CLI field distinction:** Use `"httpUrl"` for Streamable HTTP (`POST /mcp`). Gemini CLI reserves `"url"` for legacy SSE servers.

**Stdio + Streamable HTTP in `~/.gemini/settings.json`:**

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    },
    "exocore-http": {
      "httpUrl": "http://127.0.0.1:18080/mcp",
      "headers": {
        "Authorization": "Bearer ${EXOCORE_API_KEY}"
      }
    }
  }
}
```

Or add via CLI:

```bash
gemini mcp add --transport http --scope user exocore-http http://127.0.0.1:18080/mcp
```

---

### OpenCode

Config file: `opencode.json` (project root) or `~/.config/opencode/opencode.json` (global).

OpenCode V2 uses `"mcp": { "servers": { ... } }` with `"type": "local"` (`command` as a single argv array and `"environment"` for env vars), `"type": "remote"` for Streamable HTTP, and `"provider"` with `@ai-sdk/openai-compatible` for custom OpenAI-compatible endpoints:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "exocore": {
        "type": "local",
        "command": ["python3", "-B", "-m", "exocore.mcp_server"],
        "environment": {
          "PYTHONPATH": "/path/to/exocore",
          "PYTHONDONTWRITEBYTECODE": "1"
        },
        "disabled": false
      },
      "exocore-http": {
        "type": "remote",
        "url": "http://127.0.0.1:18080/mcp",
        "oauth": false,
        "headers": {
          "Authorization": "Bearer {env:EXOCORE_API_KEY}"
        }
      }
    }
  },
  "provider": {
    "exocore-proxy": {
      "name": "ExoCore Local Proxy",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:18080/v1",
        "apiKey": "{env:EXOCORE_API_KEY}"
      },
      "models": {
        "exocore-local-llm": {
          "name": "ExoCore Wrapped LLM"
        }
      }
    }
  }
}
```

---

### Goose

Config file: `~/.config/goose/config.yaml` (macOS/Linux) or `%APPDATA%\Block\goose\config\config.yaml` (Windows).

```yaml
extensions:
  exocore:
    name: "ExoCore"
    description: "Zero-bloat 7-tool CodeGraph, 1,539-entry STEM Vault, 265 deterministic engines, and 704-ExoNode mesh"
    type: stdio
    enabled: true
    cmd: python3
    args:
      - "-B"
      - "-m"
      - "exocore.mcp_server"
    envs:
      PYTHONPATH: "/path/to/exocore"
      PYTHONDONTWRITEBYTECODE: "1"
    timeout: 120

  exocore_http:
    name: "ExoCore HTTP"
    description: "ExoCore Streamable HTTP MCP server"
    type: streamable_http
    enabled: false
    uri: "http://127.0.0.1:18080/mcp"
    timeout: 120
```

---

### Aider

Point Aider at a running `exocore serve` instance via `--openai-api-base`:

```bash
export OPENAI_API_KEY="exocore-local"   # or your --api-key-file token
aider \
  --openai-api-base http://127.0.0.1:18080/v1 \
  --model openai/qwen2.5-coder:32b
```

For raw zero-overhead passthrough on a single session, pass `X-ExoCore-Mode: raw` or let ExoCore's `< 0.5 ms` casual-chat fast path and client-tool preservation handle turns automatically.

---

### T3 Code

T3 Code orchestrates local **Codex CLI**, **Claude Code**, and **OpenCode** sessions inside one workspace UI:

1. **Inherited MCP servers:** Configure `exocore` once in `~/.codex/config.toml` (Codex), `~/.claude.json` / `.mcp.json` (Claude Code), or `opencode.json` (OpenCode) — T3 Code automatically inherits those MCP tools in each provider thread.
2. **Direct T3 Code MCP registration:** Open **Settings -> Tools -> + Add server** and register either Stdio (`python3 -B -m exocore.mcp_server`) or Streamable HTTP (`http://127.0.0.1:18080/mcp`).
3. **Custom OpenAI-compatible endpoint:** In T3 Code provider settings, point your custom OpenAI-compatible base URL at `http://127.0.0.1:18080/v1` (with `OPENAI_BASE_URL=http://127.0.0.1:18080/v1` and `OPENAI_API_KEY` set to `"exocore-local"` or your `--api-key-file` token).

---

## 2. AI IDEs & Editor Extensions

### Cursor

Config file: `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global).

**Stdio transport:**

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server", "--workspace-root", "/path/to/your/repo"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    }
  }
}
```

**Streamable HTTP transport:**

```json
{
  "mcpServers": {
    "exocore-http": {
      "url": "http://127.0.0.1:18080/mcp",
      "headers": {
        "Authorization": "Bearer ${env:EXOCORE_API_KEY}"
      }
    }
  }
}
```

To route Cursor's OpenAI-compatible model calls through `exocore serve`, enable **Settings -> Models -> Override OpenAI Base URL** and set `http://127.0.0.1:18080/v1`.

---

### VS Code + GitHub Copilot

Workspace config file: `.vscode/mcp.json` (uses top-level `"servers"`, not `"mcpServers"`).

**Both Stdio (`type: "stdio"`) and Streamable HTTP (`type: "http"`):**

```json
{
  "servers": {
    "exocore": {
      "type": "stdio",
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server", "--workspace-root", "${workspaceFolder}"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    },
    "exocore-http": {
      "type": "http",
      "url": "http://127.0.0.1:18080/mcp",
      "headers": {
        "Authorization": "Bearer ${input:exocore-token}"
      }
    }
  },
  "inputs": [
    {
      "type": "promptString",
      "id": "exocore-token",
      "description": "Optional ExoCore Bearer token (leave blank if auth is off)",
      "password": true
    }
  ]
}
```

Open VS Code Chat -> **Agent** mode (or run `MCP: List Servers` from the Command Palette) to start and inspect the 7 ExoCore tools.

---

### Windsurf

Config file: `~/.codeium/windsurf/mcp_config.json` (or `~/.config/devin/mcp_config.json` on newer Cascade builds; open from **Cascade -> MCPs -> Open MCP config file**).

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    },
    "exocore-http": {
      "serverUrl": "http://127.0.0.1:18080/mcp"
    }
  }
}
```

Click **Refresh** in the Cascade MCP panel after saving.

---

### Cline & Roo Code

#### Cline

Global config file: `~/.cline/data/settings/cline_mcp_settings.json` (or **Cline sidebar -> MCP Servers -> Configure -> Configure MCP Servers**).

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      },
      "disabled": false,
      "autoApprove": [
        "exocore_route",
        "exocore_vault_query",
        "exocore_compress_test_output"
      ]
    },
    "exocore-http": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:18080/mcp",
      "disabled": true
    }
  }
}
```

#### Roo Code

Global config: **Roo Code sidebar -> MCP Servers -> Edit Global MCP** (`mcp_settings.json`) or project-level `.roo/mcp.json` (uses `"alwaysAllow"` instead of `"autoApprove"`):

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      },
      "disabled": false,
      "alwaysAllow": [
        "exocore_route",
        "exocore_vault_query",
        "exocore_compress_test_output"
      ]
    },
    "exocore-http": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:18080/mcp",
      "disabled": true
    }
  }
}
```

#### OpenAI-Compatible Provider in Both Cline and Roo Code

In **Settings -> API Provider**:
- **API Provider:** `OpenAI Compatible`
- **Base URL:** `http://127.0.0.1:18080/v1`
- **API Key:** `exocore-local` (or your `--api-key-file` token)
- **Model ID:** your upstream model name (or `--model-name` alias)

ExoCore automatically preserves all Cline/Roo Code client tools 100% untouched on streaming and non-streaming requests.

---

### Continue.dev

Config file: `~/.continue/config.yaml` (or workspace `.continue/config.yaml`).

```yaml
name: ExoCore Local Agent
version: 1.0.0
schema: v1

models:
  - name: ExoCore Local LLM
    provider: openai
    model: exocore-local-llm
    apiBase: http://127.0.0.1:18080/v1
    apiKey: exocore-local

mcpServers:
  - name: ExoCore
    command: python3
    args:
      - "-B"
      - "-m"
      - "exocore.mcp_server"
    env:
      PYTHONPATH: "/path/to/exocore"
      PYTHONDONTWRITEBYTECODE: "1"
```

---

### Zed

Config file: `~/.config/zed/settings.json` (open via `zed: open settings file`).

Zed uses top-level `"context_servers"`:

```json
{
  "context_servers": {
    "exocore": {
      "command": {
        "path": "python3",
        "args": ["-B", "-m", "exocore.mcp_server"],
        "env": {
          "PYTHONPATH": "/path/to/exocore",
          "PYTHONDONTWRITEBYTECODE": "1"
        }
      }
    },
    "exocore-http": {
      "url": "http://127.0.0.1:18080/mcp",
      "headers": {
        "Authorization": "Bearer ${EXOCORE_API_KEY}"
      }
    }
  }
}
```

*(Note: Newer Zed releases also accept flat `"command": "python3", "args": [...], "env": {...}` alongside the nested `"command": { "path", "args", "env" }` schema above.)*

---

## 3. Desktop Apps & Local Model Runners

### Claude Desktop

Config file location:
- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`
- **Linux:** `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": [
        "-B",
        "-m",
        "exocore.mcp_server",
        "--vault-db",
        "/path/to/exocore_knowledge_vault.sqlite"
      ],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    }
  }
}
```

Restart Claude Desktop after saving; the 7 ExoCore tools appear under the tools icon.

---

### LM Studio

**1. Connect ExoCore as an MCP Server (`~/.lmstudio/mcp.json`, or Program -> Install -> Edit `mcp.json`):**

```json
{
  "mcpServers": {
    "exocore": {
      "command": "python3",
      "args": ["-B", "-m", "exocore.mcp_server"],
      "env": {
        "PYTHONPATH": "/path/to/exocore",
        "PYTHONDONTWRITEBYTECODE": "1"
      }
    },
    "exocore-http": {
      "url": "http://127.0.0.1:18080/mcp"
    }
  }
}
```

**2. Wrap LM Studio's local OpenAI server with ExoCore:**

```bash
exocore serve --upstream http://127.0.0.1:1234/v1 --host 127.0.0.1 --port 18080
```

---

### Ollama

Works cleanly with any local Ollama model (**Llama, Qwen, DeepSeek, Mistral, Gemma, Orca-2, Orca-Mini, Phi, Command-R**, etc.):

```bash
# Both http://127.0.0.1:11434 and http://127.0.0.1:11434/v1 work cleanly (zero /v1/v1 duplication)
exocore serve --upstream http://127.0.0.1:11434/v1 --host 127.0.0.1 --port 18080
```

Then point any OpenAI client, IDE, or web UI at `http://127.0.0.1:18080/v1`.

---

### `llama.cpp` (`llama-server`), vLLM, SGLang & MLX-LM

All standard local OpenAI-compatible inference servers plug in identically:

```bash
# llama.cpp (llama-server default port 8080)
exocore serve --upstream http://127.0.0.1:8080 --host 127.0.0.1 --port 18080

# vLLM (default port 8000)
exocore serve --upstream http://127.0.0.1:8000/v1 --host 127.0.0.1 --port 18080

# SGLang (default port 30000)
exocore serve --upstream http://127.0.0.1:30000/v1 --host 127.0.0.1 --port 18080

# Apple Silicon MLX-LM (mlx_lm.server default port 8080)
exocore serve --upstream http://127.0.0.1:8080/v1 --host 127.0.0.1 --port 18080
```

---

### Open WebUI, AnythingLLM, Jan & Cherry Studio

ExoCore responds to browser/Electron CORS preflight (`OPTIONS *` -> `204 No Content` with `Access-Control-Allow-Origin: *` and full `Authorization, Content-Type, X-ExoCore-Mode, X-ExoCore-Timeout, MCP-Protocol-Version, Mcp-Session-Id` headers), so browser and desktop apps connect with zero proxy hacks:

- **Open WebUI:** **Admin Panel -> Settings -> Connections -> OpenAI API -> + Add Connection**
  - URL: `http://127.0.0.1:18080/v1` (use `http://host.docker.internal:18080/v1` if Open WebUI runs inside Docker)
  - Key: `exocore-local` (or your `--api-key-file` token)
- **AnythingLLM:** **Settings -> LLM Preference -> Generic OpenAI**
  - Base Path: `http://127.0.0.1:18080/v1`
  - API Key: `exocore-local`
  - Optional MCP: add `exocore` (Stdio or Streamable HTTP `http://127.0.0.1:18080/mcp`) in AnythingLLM's `anythingllm_mcp_servers.json`.
- **Jan:** **Settings -> Model Providers -> OpenAI Compatible -> + Add Provider**
  - Base URL: `http://127.0.0.1:18080/v1`
  - API Key: `exocore-local`
- **Cherry Studio:**
  - **Model Provider -> OpenAI Compatible:** API Host `http://127.0.0.1:18080/v1`
  - **Settings -> MCP Servers -> Add Server:** choose either **STDIO** (`python3 -B -m exocore.mcp_server`) or **Streamable HTTP** (`http://127.0.0.1:18080/mcp`).

---

## 4. Cloud OpenAI-Compatible APIs (xAI Grok, OpenRouter, DeepSeek, Together, Groq, Fireworks)

By default, `exocore serve` enforces a **fail-closed loopback-only SSRF guard** on `--upstream`. To wrap a remote cloud OpenAI-compatible API, opt in explicitly with `--allow-non-loopback-upstream` and pass your provider key via `--upstream-api-key-file` (kept out of shell history and process argv!). Because ExoCore normalizes trailing `/v1` automatically, every provider base URL works verbatim with zero `/v1/v1` duplication.

### xAI Grok

```bash
# Store your xAI key in a chmod-600 local file (never commit it)
exocore serve \
  --upstream https://api.x.ai/v1 \
  --allow-non-loopback-upstream \
  --upstream-api-key-file ./xai.key \
  --host 127.0.0.1 \
  --port 18080
```

**Pairing xAI Grok with `exocore mcp`:** You can also use Grok directly as your model inside **OpenCode**, **Cursor**, **Cline**, **Roo Code**, or **Codex CLI** while attaching `exocore` as an MCP server (Stdio or `http://127.0.0.1:18080/mcp`)—Grok gets all 7 deterministic ExoCore tools (CodeGraph, test log compressor, 1,539-entry STEM Vault, 265 engines, 0-token JEV decisions, and 704-ExoNode mesh) with `< 4 KB` schema overhead.

### Prefix-Stable Prompt Caching & Tool-Trace Compaction

`exocore serve` keeps static system prompts and prior conversation turns byte-identical at the front of the message array (inserting volatile per-turn Vault/small-n notes immediately before the final user turn) so upstream KV/prompt caches (`llama.cpp`, `vLLM`, `SGLang`, OpenRouter, cloud APIs) hit reliably across multi-turn chats. Every non-raw domain response reports `X-ExoCore-Prefix-Hash` and `X-ExoCore-Prefix-Cache: hit|miss` (`GET /health` tracks cumulative `prefix_cache_hits` and `prefix_cache_hit_rate`).

To compact stale verbose tool-call outputs while preserving SHA-256 audit pointers (never writing to the read-only Knowledge Vault), call `POST /v1/exocore/compact` (Bearer `401`-gated when `--api-key-file` is set) or run `exocore compact --input trace.json --keep-recent 4`.

### Multi-Role Auxiliary Routing, Adaptive Retry & Zero-Restart Live Reload

`exocore serve` supports DSH-style per-role auxiliary routing, automatic context/output-cap overflow recovery, and zero-restart runtime reloads while keeping `X-ExoCore-Mode: raw` 100% unmodified:

```bash
# Route lightweight utility roles (title, translate, timeline, summarize) to a fast local auxiliary model
exocore serve \
  --upstream http://127.0.0.1:18799 \
  --aux-upstream http://127.0.0.1:18993 \
  --aux-model-name fast-aux-model \
  --host 127.0.0.1 --port 18080

# Call with X-ExoCore-Role: title to route to --aux-upstream automatically
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-ExoCore-Role: title" \
  -d '{"model":"primary","messages":[{"role":"user","content":"Summarize this chat title."}]}'

# Live-reload system addendum, max tools, or tool ordering without restarting the server (Bearer 401 protected)
curl -s -X POST http://127.0.0.1:18080/v1/exocore/reload \
  -H "Content-Type: application/json" \
  -d '{"max_selected_tools":3,"system_addendum":"Verify all units and tolerances."}'
```

### OpenRouter, DeepSeek API, Together AI, Groq & Fireworks AI

| Provider | Exact `exocore serve` Command |
|---|---|
| **xAI Grok** | `exocore serve --upstream https://api.x.ai/v1 --allow-non-loopback-upstream --upstream-api-key-file ./xai.key` |
| **OpenRouter** | `exocore serve --upstream https://openrouter.ai/api/v1 --allow-non-loopback-upstream --upstream-api-key-file ./openrouter.key` |
| **DeepSeek API** | `exocore serve --upstream https://api.deepseek.com/v1 --allow-non-loopback-upstream --upstream-api-key-file ./deepseek.key` |
| **Together AI** | `exocore serve --upstream https://api.together.xyz/v1 --allow-non-loopback-upstream --upstream-api-key-file ./together.key` |
| **Groq** | `exocore serve --upstream https://api.groq.com/openai/v1 --allow-non-loopback-upstream --upstream-api-key-file ./groq.key` |
| **Fireworks AI** | `exocore serve --upstream https://api.fireworks.ai/inference/v1 --allow-non-loopback-upstream --upstream-api-key-file ./fireworks.key` |

---

## 5. Recommended `AGENTS.md` / `CLAUDE.md` Selective-Usage Policy

Drop these 5 lines into any repository's `AGENTS.md` or `CLAUDE.md` so coding agents use ExoCore only when it adds real precision or token savings:

```markdown
## ExoCore MCP Policy
- Skip ExoCore MCP on trivial single-file edits or casual Q&A.
- Use `exocore_codegraph_explore` first on multi-file exploration, call-graph tracing, or blast-radius checks.
- Use `exocore_compress_test_output` on large failing test/compiler logs before reading raw output.
- Use `exocore_route` + `exocore_dispatch` for exact math, formal proof, physics, security, or verification tasks.
- Use `exocore_vault_query` when verifying exact STEM constants, formulas, or standards offline.
```

---

MIT License — Copyright (c) 2026 Lazarus Lab AI / Lance Duncan. See [LICENSE](../LICENSE).

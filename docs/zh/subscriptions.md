# 订阅模型

markitai 可以使用 Claude Code、GitHub Copilot、ChatGPT（Codex CLI）、Cursor CLI 或 Antigravity CLI 订阅代替按 token 计费的 API 密钥，经由 markitai（或 `markitai serve`）所在机器上的厂商官方 CLI 发送请求。

```mermaid
flowchart LR
  M[markitai] --> C[厂商 CLI] --> S[你的订阅]
```

| | Claude | Copilot | ChatGPT（Codex） | Cursor CLI | Antigravity CLI |
|---|---|---|---|---|---|
| 模型名 | `claude-agent/<模型>` | `copilot/<模型>` | `chatgpt/<模型>` | `cursor-agent/<模型>`（仅文本） | `agy/<模型>`（仅文本） |
| 最低 CLI 版本 | Claude Code 2.1.284+ | Copilot CLI 1.0.90-2+ | Codex CLI 0.159.0+ | Cursor CLI 2026.12.04+（`cursor-agent` / `agent`） | Antigravity CLI 1.5.25+（`agy`） |
| 登录 | `markitai auth claude login` | `markitai auth copilot login` | `markitai auth chatgpt login` | `agent login` | `agy` |
| 检查 | `markitai auth claude status` | `markitai auth copilot status` | `markitai auth chatgpt status` | `agent status --format json` | `agy usage --json` |
| 路径覆盖 | `CLAUDE_CLI_PATH` | `COPILOT_CLI_PATH` | `CODEX_CLI_PATH` | `CURSOR_AGENT_CLI_PATH` | `AGY_CLI_PATH` |
| 默认模型 | 本地 CLI 配置，否则 `claude-agent/default` | 本地 CLI 配置，否则 `copilot/auto` | 本地 Codex 配置，否则 Codex 官方旗舰模型 | 本地 `cli-config.json`，否则 `agent models` 首个模型 | 本地 `settings.json`，否则 `agy models` 首个模型 |
| `reasoning_effort` | `low`、`medium`、`high`、`xhigh`、`max` | `low`、`medium`、`high`、`xhigh` | `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`、`ultra` | `none`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max` | `none`、`low`、`medium`、`high`、`xhigh`、`max` |

## 安装 {#install}

在 markitai（或 `markitai serve`）运行的机器上安装对应厂商的官方 CLI。直接安装最新版即可——markitai 接受上表中的最低版本及更新版本（更新的版本照常使用并提示一次；更旧的版本会被拒绝）。除非设置了对应的 `*_CLI_PATH` 环境变量，否则 markitai 在 `PATH` 中查找 CLI。

### Claude Code

最低版本：**2.1.284+**。

::: code-group
```bash [macOS / Linux]
curl -fsSL https://claude.ai/install.sh | bash
```

```powershell [Windows]
irm https://claude.ai/install.ps1 | iex
```

```bash [npm]
npm install -g @anthropic-ai/claude-code
```
:::

### GitHub Copilot CLI

最低版本：**1.0.90-2+**。

::: code-group
```bash [macOS / Linux]
curl -fsSL https://gh.io/copilot-install | bash
```

```powershell [Windows]
winget install GitHub.Copilot
```

```bash [npm]
npm install -g @github/copilot
```
:::

### ChatGPT（Codex CLI）

最低版本：**0.159.0+**。

::: code-group
```bash [npm]
npm install -g @openai/codex
```

```bash [macOS (Homebrew)]
brew install --cask codex
```
:::

### Cursor CLI

最低版本：**2026.12.04+**。

::: code-group
```bash [macOS / Linux]
curl -fsSL https://cursor.com/install | sh
```

```powershell [Windows]
irm https://cursor.com/install.ps1 | iex
```
:::

### Antigravity CLI

最低版本：**1.5.25+**。从官方发布渠道安装 Antigravity CLI（`agy`），并确保 `agy` 位于 `PATH` 中（或设置 `AGY_CLI_PATH`）。

## 登录 {#sign-in}

在 markitai 运行的机器上登录。单独运行 `markitai auth` 会列出 Claude、Copilot 和 ChatGPT 订阅的状态；脚本可加 `--json`（`markitai auth <provider> status --json`，即使未登录退出码也为 `0`，人类可读输出未登录时退出码为 `1`）。工作台提示订阅“未安装”或“未登录”时，在服务器所在机器上处理后再重新加载模型列表。markitai 不会在转换过程中发起登录。

- **Claude（`claude-agent/`）：** 运行 `markitai auth claude login`（用 `markitai auth claude status` 检查）。只认订阅登录——markitai 不会把 `ANTHROPIC_API_KEY` 等 API 设置传给 Claude Code，因此不会误按 API 密钥计费。
- **Copilot（`copilot/`）：** 运行 `markitai auth copilot login`（用 `markitai auth copilot status` 检查）。带“Copilot Requests”权限的 `COPILOT_GITHUB_TOKEN`、`GH_TOKEN` 或 `GITHUB_TOKEN` 可以代替交互登录。
- **ChatGPT（`chatgpt/`，经由 Codex CLI）：** 运行 `markitai auth chatgpt login`（用 `markitai auth chatgpt status` 检查）。登录状态由 Codex 保存，markitai 从不读取或复制它，Python 1.x 的 LiteLLM ChatGPT 登录也不会沿用。Codex 用 API 密钥登录不算数。已安装的 Codex 通过 `codex debug models` 列出的任意模型均可使用（未列出的模型会在发出请求前被拒绝）；限流或服务器错误会重试，套餐用量上限则会让运行停止。Codex 不在 `PATH` 中时可设置 `CODEX_CLI_PATH`。
- **Cursor CLI（`cursor-agent/`）：** 运行 `agent login` 登录（`agent status --format json` 检查登录状态）。会剥离 API 密钥环境变量；仅支持无头纯文本模式（拒绝图片附件）。
- **Antigravity CLI（`agy/`）：** 运行 `agy` 交互登录（`agy usage --json` 检查登录状态）。会剥离 API 密钥环境变量；仅支持无头纯文本模式（拒绝图片附件）。

### 默认模型选择与规则

没有 `llm.model_list` 也没有 `MODEL` 时，已登录的订阅会加入自动模型池。对于每个订阅 CLI，markitai 优先读取该 CLI 本地配置文件中的默认模型和 `reasoning_effort`，否则回退到对应运行时的官方默认模型和思考强度（Claude 为 `claude-agent/default`，Copilot 为 `copilot/auto`，ChatGPT 为 Codex 官方旗舰模型，Cursor CLI 与 Antigravity CLI 为各自模型列表的首个模型）。

在工作台的**添加模型**页面中，从本地 CLI 配置预填的模型和 `reasoning_effort` 在保存后会作为快照写入 markitai 配置——后续修改 CLI 自身的配置文件不会自动同步到已保存的 markitai 部署中。

订阅模型不接受 `api_key`、`api_base` 或 `max_tokens`。它们支持在各自 CLI 与模型允许范围内配置 `reasoning_effort`（见上表；Cursor CLI 和 Antigravity CLI 带思考等级后缀的模型会自动折叠为基础模型并单独提供可选强度，旧版带后缀 ID 仍保持兼容）并在调用时透传。支持上报的 CLI 会统计 token，但费用始终显示为未知，`llm.max_cost_per_document_usd` 为正数时会拒绝订阅路线（[价格](./pricing.md)）。

<details>
<summary>运行时环境变量、隔离、并发与进程清理</summary>

- **运行时环境变量：**
  - **Claude（`claude-agent/`）：** `CLAUDE_CLI_PATH`、`CLAUDE_CONFIG_DIR`、`CLAUDE_CODE_GIT_BASH_PATH`（Windows）。会剥离 API 密钥/OAuth 环境变量覆盖。
  - **Copilot（`copilot/`）：** `COPILOT_CLI_PATH`、`COPILOT_HOME`、`COPILOT_CACHE_HOME`；令牌优先级 `COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`。
  - **ChatGPT（`chatgpt/`）：** `CODEX_CLI_PATH`；`HOME` 与可选 `CODEX_HOME` 原样保留。
  - **Cursor CLI（`cursor-agent/`）与 Antigravity CLI（`agy/`）：** `CURSOR_AGENT_CLI_PATH`、`AGY_CLI_PATH`。会剥离 API 密钥环境变量（`CURSOR_API_KEY`、`CURSOR_AUTH_TOKEN`、`GROK_BUILD_API_KEY`、`CURSOR_API_ENDPOINT`、`GEMINI_API_KEY`、`GOOGLE_CLOUD_PROJECT`、`GOOGLE_CLOUD_LOCATION`、`GOOGLE_APPLICATION_CREDENTIALS`），并透传代理变量。
- **隔离与工具锁定：** 每次调用都在全新私有临时工作目录（`markitai-<runtime>-<pid>-<rand>`）中运行，通过官方参数（或 Codex 受限单模型目录）禁用工具、MCP、skills、插件、斜杠命令、hooks、子代理、shell、搜索和持久会话；若出现意外的工具/权限事件或非零退出，转换直接失败。（这不是防恶意二进制的操作系统级沙箱，管理员强制策略仍可能生效；此外 `cursor-agent` 与 `agy` 目前暂未提供禁用用户级 hooks `~/.cursor/hooks.json`、`~/.gemini/config/hooks.json` 的公开参数。）
- **缓存与故障切换：** 只要模型池包含任一订阅运行时，就会绕过持久化 LLM 缓存与跨调用合并（主目录路径不代表账号身份）。未登录或鉴权失败会剔除该部署并回退到同组其他部署。
- **并发、超时与清理：** 每个运行时最多 8 个并发进程；沿用 `llm.router_settings.timeout`（默认 `120 s`，Copilot 对长输入/图片自动放宽至 `600 s`）；stderr 缓冲上限 `1 MiB`。每次调用持有独立的 Unix 进程组或 Windows Job Object，在超时、出错或收到信号时完整终止并回收；已死亡进程遗留超过 2 小时的临时工作目录会在下次启动时清理。

</details>

## 仍然失败时 {#troubleshooting}

在服务器所在机器上运行 `markitai auth claude status`、`markitai auth copilot status`、`markitai auth chatgpt status`、`agent status --format json` 或 `agy usage --json`，检查找到的 CLI 版本与登录状态：

- **登录已过期或未登录：** 登录后工作台仍提示“未登录”，说明会话已过期，重新运行对应的登录命令即可。
- **CLI 版本过旧：** 比[安装](#install)中更旧的版本会被拒绝，请更新到最新版本。
- **CLI 不在 `PATH` 中：** 设置 `CLAUDE_CLI_PATH`、`COPILOT_CLI_PATH`、`CODEX_CLI_PATH`、`CURSOR_AGENT_CLI_PATH` 或 `AGY_CLI_PATH` 指向可执行文件。

处理完成后，在工作台重新加载模型列表。

# 订阅 CLI

markitai 可以用 Claude Code、GitHub Copilot、Cursor CLI 或 Antigravity CLI 订阅代替按 token 计费的 API 密钥，经由 markitai（或 `markitai serve`）所在机器上的厂商官方 CLI。

```mermaid
flowchart LR
  M[markitai] --> C[厂商 CLI] --> S[你的订阅]
```

| | Claude | Copilot | Cursor CLI | Antigravity CLI |
|---|---|---|---|---|
| 模型名 | `claude-agent/<模型>`，例如 `claude-agent/haiku` | `copilot/<模型>`，例如 `copilot/auto` | `cursor-agent/<模型>`（仅文本） | `agy/<模型>`（仅文本） |
| CLI | Claude Code 2.1.284 或更新 | Copilot CLI 1.0.90-2 或更新 | Cursor CLI 2026.12.04 或更新（`cursor-agent` / `agent`） | Antigravity CLI 1.5.25 或更新（`agy`） |
| 登录 | `markitai auth claude login` | `markitai auth copilot login` | `agent login` | `agy` |
| 检查 | `markitai auth claude status` | `markitai auth copilot status` | `agent status --format json` | `agy usage --json` |
| `reasoning_effort` | `low`、`medium`、`high`、`xhigh`、`max` | `low`、`medium`、`high`、`xhigh` | `low`、`medium`、`high`、`xhigh`、`max` | `none`、`low`、`medium`、`high`、`xhigh`、`max` |

## 安装 {#install}

CLI 需要自己安装；markitai 在 `PATH` 中查找（或 `CLAUDE_CLI_PATH`、`COPILOT_CLI_PATH`、`CURSOR_AGENT_CLI_PATH`、`AGY_CLI_PATH` 指定的位置）：

```bash
# Claude
npm install -g @anthropic-ai/claude-code@2.1.284    # 或：curl -fsSL https://claude.ai/install.sh | bash
                                                    # Windows：irm https://claude.ai/install.ps1 | iex
# Copilot
npm install -g @github/copilot@1.0.90-2             # 或：curl -fsSL https://gh.io/copilot-install | bash
                                                    # Windows：winget install GitHub.Copilot
# Cursor CLI
curl -fsSL https://cursor.com/install | sh          # Windows：irm https://cursor.com/install.ps1 | iex

# Antigravity CLI
# 安装官方 Antigravity CLI（`agy` 1.5.25+），确保 `agy` 在 PATH 中（或设置 AGY_CLI_PATH）。
```

CLI 会自行更新：更新的版本照常使用，并提示一次；更旧的版本会被拒绝。

## 登录 {#sign-in}

在 markitai 运行的机器上登录。单独运行 `markitai auth` 会列出 Claude、Copilot 和 ChatGPT 订阅；脚本用 `status --json`。工作台提示订阅“未安装”或“未登录”时，到服务器所在机器上处理，再重新加载模型列表。markitai 不会在转换过程中发起登录。

- **Claude：** 只认订阅登录。markitai 不把 `ANTHROPIC_API_KEY` 等 API 设置传给 Claude Code，因此不会改为按密钥计费。
- **Copilot：** 带“Copilot Requests”权限的 `COPILOT_GITHUB_TOKEN`、`GH_TOKEN` 或 `GITHUB_TOKEN` 可以代替登录。
- **Cursor CLI（`cursor-agent/`）：** 运行 `agent login` 登录（`agent status --format json` 检查登录状态）。会剥离 API 密钥环境变量；仅支持无头纯文本模式（拒绝图片附件）。
- **Antigravity CLI（`agy/`）：** 运行 `agy` 交互登录（`agy usage --json` 检查登录状态）。会剥离 API 密钥环境变量；仅支持无头纯文本模式（拒绝图片附件）。

没有 `llm.model_list` 也没有 `MODEL` 时，已登录的订阅会加入自动模型池（优先读取本地 CLI 配置默认项，否则使用运行时默认项）。在工作台的**添加模型**页面中，从本地 CLI 配置预填的模型和 `reasoning_effort` 在保存后会作为快照写入 Markitai 配置——后续修改 CLI 自身的配置文件不会自动同步到已保存的 Markitai 部署中。

订阅模型不接受 `api_key`、`api_base` 或 `max_tokens`。它们支持在各自 CLI 允许范围内配置 `reasoning_effort`（见上表）并在调用时透传；费用显示为未知，`llm.max_cost_per_document_usd` 为正数时会拒绝它们（[价格](/zh/guide/pricing)）。

## 仍然失败时 {#troubleshooting}

在服务器所在机器上运行 `markitai auth claude status`、`markitai auth copilot status`、`agent status --format json` 或 `agy usage --json`，可以查看找到的 CLI 版本及登录状态。比[安装](#install)中更旧的版本会被拒绝，请更新。不在 `PATH` 中的 CLI 需要设置 `CLAUDE_CLI_PATH`、`COPILOT_CLI_PATH`、`CURSOR_AGENT_CLI_PATH` 或 `AGY_CLI_PATH`。然后重新加载模型列表。

## ChatGPT

通过 Codex CLI：见 [ChatGPT 订阅](/zh/guide/subscription-chatgpt)。

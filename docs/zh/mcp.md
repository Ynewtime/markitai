# MCP 服务器

`markitai-mcp` 通过 [Model Context Protocol](https://modelcontextprotocol.io)（stdio，支持 MCP `2025-11-25` 与 `2026-07-28` 协议）把 markitai 的转换交给 AI Agent，走和 CLI 相同的管线。协议帧走 stdout，诊断信息走 stderr（不提供 HTTP MCP 端点）。每种安装方式都自带它；`markitai mcp` 启动的是同一个服务。

```mermaid
flowchart LR
  A[AI Agent] -->|MCP，stdio| S[markitai-mcp]
  S --> P[markitai 转换管线]
  P --> F[output_dir 里的文件]
  S -->|Markdown 与路径| A
```

## 接入

运行安装脚本后，让客户端指向装好的命令：

::: code-group
```bash [Linux/macOS]
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell [Windows]
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```
:::

```bash
# Claude Code
claude mcp add markitai -- markitai-mcp
```

```json
// Claude Desktop：claude_desktop_config.json（其他客户端：command 和参数相同）
{
  "mcpServers": {
    "markitai": { "command": "/home/user/.local/bin/markitai-mcp" }
  }
}
```

填安装脚本打印出的绝对路径（Windows 上是 `%LOCALAPPDATA%\Programs\markitai\markitai-mcp.exe`）：桌面客户端不一定读取你 shell 的 `PATH`。

<details>
<summary>不安装：uvx</summary>

`uvx` 按需拉取 PyPI 包，里面是同一个程序（限 PyPI 有 wheel 的六个平台；在其他平台上它找不到可运行的包）：

```json
{ "mcpServers": { "markitai": { "command": "uvx", "args": ["--from", "markitai", "markitai-mcp"] } } }
```

[MCP Registry](https://registry.modelcontextprotocol.io) 条目（`io.github.Ynewtime/markitai`）以 `uvx --from markitai==<version> markitai mcp` 启动同一个服务器。

</details>

两种命令在每次调用时都会重新加载配置（保留启动时的 `--config` / `--config-json`），并和 CLI 一样依次加载 `./.env`、`~/.markitai/.env`；已设置的变量（客户端的 `env` 块）优先，且不会修改宿主环境变量。要单独一套设置，加上 `"args": ["--config", "/abs/path/config.json"]` 或 `"env": {"MARKITAI_HOME": "..."}`。

## 工具

| 工具 | 用途 |
|------|------|
| `convert_document` | 单个本地文件（绝对路径；会展开 `~`；新版 `.numbers` 包视作单个文档；拒绝普通目录） |
| `convert_url` | 单个网页，只取正文；或某个 URL 提供的 PDF |
| `batch_convert` | 多个路径或 URL 后台转换，返回 `job_id` |
| `job_status` | 批量任务的进度和逐项结果 |

| 选项 | 说明 |
|------|------|
| `llm`、`ocr`、`screenshot`、`alt`、`desc` | `true`、`false` 或 `null`（省略/`null` 时由服务配置决定，默认全部关闭）。`llm: true` 可能产生提供商费用 |
| `output_dir` | 绝对路径；省略、`null` 或 `""` 时新建一个 `markitai-mcp-*` 临时目录，服务退出后仍保留供客户端读取与清理 |
| `profile` | `rag`、`obsidian` 或 `okf`（[输出 Profile](./output-profiles.md)） |

结果带 `source`、`output_dir`、`markdown`、`truncated`、写出的路径（`markdown_file`、`assets`、`screenshots`）、`cost_usd`、`duration_s`、`skip_reason` 和 `warnings`，同时以 `structuredContent` 和 JSON 文本返回（附公开输出 schema）。若调用了 LLM，结果还会附带 `diagnostics`（`last_attempt`：`operation`、`status`、`error`、`usage`）和 `pricing`（`priced_requests`、`unpriced_requests`、`cost_status`、`pricing_snapshots`）。超过 40,000 个 Unicode 字符时内联 Markdown 只给 2,000 个字符的预览（`truncated: true`），完整文本保留在 `markdown_file` 中。当 `output.on_conflict: "skip"` 时，会读回已有 Markdown（即使 `llm: false` 也优先读 `.llm.md`）并剥离 frontmatter，同时执行符号链接策略与 500 MiB 读取上限。

`warnings` 列出没让调用失败、但需要留意的情况：疑似扫描页（加 `ocr: true` 重试）、PDF 隐藏文字（可能是提示注入）、OCR 没识别出文字、没有 LibreOffice 而无法渲染的幻灯片、URL 截图没拍到、图片分析失败，或 LLM 增强失败（返回未增强的结果；设 `llm.on_failure = "fail"` 则调用失败）。

可预期的失败以 `isError: true` 的工具结果返回（而非 JSON-RPC 错误），并写明原因：文件不存在、传了目录、相对路径（服务的工作目录不是客户端的）、URL 不可达、转换失败、图片既没开 OCR 也没开 LLM，或没配模型却传了 `llm: true`（错误里会说明如何配置）。错误中不包含原始密钥或服务商错误正文；若失败前已运行过 LLM，`structuredContent` 会包含 `{error, diagnostics}` 与 `status: "error"`。在 MCP 里，`auto` 从不回退到通用远程阅读服务（`defuddle`、`jina`、`cloudflare`）；遇到登录墙占位页的公开、无凭据 X 帖子遵循与 CLI 相同的 `api.vxtwitter.com` 回退与关闭规则（`fetch.remote_consent: "never"` 或 `MARKITAI_NO_REMOTE_FETCH=1`，见[抓取策略](./fetch-policy.md#remote-readers-and-local-only-urls)）。

### 批量任务

```mermaid
sequenceDiagram
  participant A as Agent
  participant S as markitai-mcp
  A->>S: batch_convert(sources)
  S-->>A: job_id、total、output_dir
  loop 直到 status 为 "completed"
    A->>S: job_status(job_id)
    S-->>A: done、failed、finished、results
  end
  Note over A: 读取各项的 markdown_file
```

- `batch_convert` 立即返回 `{job_id, status: "running", total, output_dir}`；`job_status` 返回 `{job_id, status, total, done, failed, finished, output_dir, results}`（运行过 LLM 时另附汇总的 `pricing` 与 `cost_usd`）。`results` 按输入顺序给出已完成条目：`{source, status: "ok", markdown_file, cost_usd, warnings}` 或 `{source, status: "error", error}`，以及可选的 `diagnostics`/`pricing`。
- `done` + `failed` = `finished`，总数为 `total`。某一项失败不影响其他项。
- 各项写入 `output_dir/batch-<job_id>/0001/`、`0002/` 等；`concurrency`（默认 10，`<= 0` 钳位为 `1`）限制并行转换数。上限：最多 100 个并发运行中的批量任务、每个任务最多 10,000 个来源。
- 任务记录只在内存里：重启即丢失（文件仍在），只保留最近完成的 100 个任务（FIFO 淘汰，并记录 500 个已淘汰 ID 用于过期诊断）；收到 `EOF` 或 `SIGINT` 时会等待进行中的转换完成，并将未开始的批量项标记为已取消。

## LLM 增强

模型解析和 CLI 一样：先看 `~/.markitai/config.json` 里的 `llm.model_list`（[与 CLI 共用](./configuration.md)），再看 `MODEL`，最后是已登录的订阅和检测到的 API key。检测到多个提供商时共用一个模型池；设 `MODEL` 可固定一个。key 也可以写在服务条目里：

```json
{
  "mcpServers": {
    "markitai": {
      "command": "/home/user/.local/bin/markitai-mcp",
      "env": {
        "MODEL": "openai/gpt-6-luna",
        "OPENAI_API_KEY": "sk-..."
      }
    }
  }
}
```

## 可选能力

- **OCR** 已内置；它的模型在第一次 `ocr: true` 时下载，也可以用 `markitai doctor --fix` 提前下载。
- **URL 截图和 JavaScript 页面**需要 Chrome 或 Chromium（`doctor --fix` 会装一个）；Office 页面图片需要 LibreOffice。

# 网页工作台参考

[网页工作台指南](./serve.md)背后的细节：访问规则、用户令牌与模型、系统设置和 API 路由。

## 访问令牌 {#access-tokens}

| 调用者 | 能转换 | 能看到 | 系统设置 |
|--------|--------|--------|----------|
| 服务器（管理员）令牌 | 文件和 URL | 所有转换 | 全部 |
| 用户令牌 | 文件和公网 URL（不用远程服务） | 自己的转换 | 外观、自己的模型及其配置 |
| 不带令牌（含本机） | 无（401） | 无 | 无 |
| 本机，`--no-auth` | 文件和 URL | 所有转换 | 全部 |
| 其他设备，`--no-auth` | 仅文件（不能提交 URL） | 所有转换 | 无 |

- **本机也需要令牌**：仅在使用 `--no-auth` 且本机直连（无代理请求头）时开放全部功能；其他设备始终无法访问设置和令牌路由。`--no-auth` 下 `GET /api/capabilities` 返回 `access.auth_required: false`，工作台据此隐藏**系统设置 → 访问令牌**与浏览器登录表单。
- **持久化短访问码与浏览器登录**：首次启动生成的 8 位管理员短码（`XXXX-XXXX`）以仅当前用户可读权限保存在 `~/.markitai/serve/admin-token`，重启后自动沿用（除非进程环境变量 `MARKITAI_SERVE_TOKEN` 覆盖）。启用短访问码时，认证会按来源与全局总量对不同错误凭据实施限流（`429 auth_rate_limited` 及 `Retry-After`）。浏览器工作台会在 `/api/capabilities` 校验通过后再按同源持久化令牌供刷新和新标签页复用；**退出登录**只清空当前标签页并标记该页为已退出（刷新保持退出，不串号也不影响其他账户标签页）。浏览器下载使用 60 秒单次 `?ticket=` 链接，避免令牌进入 URL 或历史。
- **重新生成令牌…** 会先将新管理员短码持久化写入 `~/.markitai/serve/admin-token` 再切换内存状态（若 `MARKITAI_SERVE_TOKEN` 覆盖则仅本次生效；落盘失败保留旧令牌并返回 `500 token_persistence_failed`），同源持有旧令牌的标签页自动同步，其余设备与未使用票据立即失效。拒绝跨源状态变更请求。

## 用户令牌 {#user-tokens}

在**系统设置 → 访问 → 用户令牌**中按名称创建，最多 50 个（格式为 `mku_` 加 64 位十六进制；仅显示一次，含复制、登录链接和二维码；列表显示末尾 4 位和最近使用时间）。

- **范围**：仅转换文件和公网 URL（禁止访问服务器内网及 defuddle、Jina、Cloudflare 等远程服务，不论 `fetch.remote_consent` 如何设置）。仅能查看、下载、停止、重试和删除自己的任务。
- **设置与撤销**：可见外观、[自己的模型](#users-models-and-shared-models)及对应配置。撤销立即断开实时流/票据并删除其模型。
- **存储**：仅在 `~/.markitai/serve/access.json` 保存 SHA-256 摘要（仅当前用户可读，重启和重新生成管理员令牌后保留；日志只记名称）。

## 工作台细节 {#workspace-details}

| 区域 | 关键细节 |
|------|----------|
| **侧栏与构建信息** | 点按钮或按 `Ctrl+B`/`⌘B` 收起为图标栏。侧栏底部的单个 **Markitai v…** 按钮可打开构建/更新弹层（显示版本、提交、构建日期和 `↻` 检查更新；手机端在设置页单行显示）。 |
| **转换与选项** | 文件/文件夹/`.urls` 暂存至点**转换**才提交。选项继承服务器默认值（`llm.enabled`、`ocr.enabled`、`image.alt_enabled`、`image.desc_enabled`、`screenshot.enabled`、`screenshot.screenshot_only`、`llm.pure`、`cache.no_cache`、`image.compress`、`output.profile`、`fetch.strategy`、`output.format`、`ocr.lang`、`ocr.per_page_routing`、`output.page_markers`），按任务分为**LLM 与 OCR**、**图片与截图**、**输出格式**、**抓取方式**、**文档引擎**、**页面处理**、**原始输出与缓存**，并将等价命令行收入可折叠的 **CLI 命令**区。**选项**圆点表示已改默认值；**设为默认**保存你的选择（管理员写 `config.json`，用户写自己的文件；Cloudflare 永不为默认）。 |
| **转换任务列表** | 按来源文件夹/`.urls` 命名；严格的 6 态计数将 `skipped` 与 `done` 区分（提供独立中性进度段与筛选，不再混入**有提示**）；**全部转换**与批次详情按统一失败原因分组汇总（点击按原因筛选）并展示 URL 批次抓取方式分布。后台内置浏览器自动回退汇聚在单个中性进度条槽位中并支持**取消**。勾选已完成行（`空格`勾选、`Shift`连选、`Ctrl/⌘+A`全选、`Esc`清除）批量删除；**停止剩余**取消排队项；后台标签页完成时发通知。 |
| **转换窗口** | `↑`/`↓` 切换条目，**F** 全屏。标题栏含**下载**（Markdown、PDF…、[JSON](./cli.md#format)、可下载文件数 `> 1` 时显示 `.zip`、文件列表）及快捷修复（**重试**、**添加模型**、**启用 OCR 并重试**）；“⋯”含复制、**重新转换…**、不用 LLM 重试、删除。**详情**页移除重复的结果摘录与空白指标（未请求/未运行 LLM 时省略费用），单标签失败条目采用紧凑贴顶高度，并按结果形态展示 URL **抓取方式**：单步直连 `static` 显示纯文本，多步回退直接在**抓取方式**行内以单行不换行的方式内联展示回退轨迹（前置失败步骤与精简原因 `→` 胜出策略），失败条目在行内显示精简状态并在诊断区内联展开完整尝试链（旧版服务端或历史记录自动降级读取 `fetch_chain` 或 Markdown frontmatter；本地文件不显示）。**查看请求参数**显示等效命令行（开 LLM 时带 `--keep-base`）与无参数标签（`--config-json`）。 |
| **预览与文件** | **预览**配备独立文档工具栏，提供**渲染** / **源码**（及**差异**）、目录开关、**Base** / **LLM** 与一键**复制 Markdown**；**PDF…** 可选页眉页脚打印。清单就绪后，**文件**标签显示输出文件及上传/转换阶段保留的可下载原件总数（点击**对照**按需补抓的快照仅作预览缓存，不加入**文件**列表或 `.zip`）。仅在可下载文件超过 1 个时显示 `.zip` 打包下载栏。`https://` 图片不发来源页；视频封面图点击才加载播放；超 500 行表格分段加载（**显示全部行**）。 |
| **提示** | 按条目归类并以区间合并页码（`pages 3–5, 9`）：疑似扫描件（≥90% 合并为单条提示）、PDF 隐藏文字、OCR 无文字、幻灯片/截图/图片分析失败、LLM 回退，或被拒的模型回答（重试成功的回答不算提示）。 |

**对照**在 Markdown 旁并排显示原件：

| 原件 | 显示为 |
|------|--------|
| PDF | 渲染页面，悬停标题/表格双向框选定位 |
| 图片、HTML、文本 | 文档本身 |
| Office 文件 | 转换时保存的页面截图 |
| 网页 | 沙箱抓取页面（禁用脚本、新标签开链接、双向悬停框选）+ 对照专用浏览器截图（不发给模型；Jina/Defuddle/缓存不保留原页） |
| 其他格式 | **下载原件** |

网页里的折叠内容如果在 Markdown 中有全文，对照会自动展开它，让两侧对齐。手动收起的部分会保持收起；点原件栏的**展开折叠内容**可全部收起或再次展开。截图保持拍摄时的样子。

在原件栏点**同步滚动**可开启或关闭两侧联动。对照网址时，预览加载中或加载失败后都能点**打开网页**；在 macOS 桌面端，来源链接与**打开网页**默认在应用右侧内置浏览器打开（可在**系统设置 → 配置**切换为系统默认浏览器，按住 `Command`/`Ctrl` 点击可临时使用系统浏览器）。PDF 面板较窄时，点缩放百分比可选择**适合宽度**或**适合页面**。

## LLM 设置规则 {#llm-settings-rules}

**服务商选择器与环境变量 key。** 未配置模型时，模型页面保持空白（不会在后台自动探测本机的 `codex`/`claude`/`copilot` 会话）；只有在点击**添加模型**并选定某个服务商后，才会按需探测该服务商。支持按名称/前缀搜索或按分类筛选（云平台、推理服务、网关、本地、订阅、模型厂商）。服务器上已设置的 key 变量（`OPENAI_API_KEY`、`DEEPSEEK_API_KEY`、`GROQ_API_KEY`、`MOONSHOT_API_KEY` 等）显示为现成连接（“使用 `OPENAI_API_KEY`”），添加时只保存 `env:<VAR>` 且仅发往该服务商自身端点。

**测试结果（`reason`）：**

| `reason` | 含义 |
|----------|------|
| `no_key` | 服务器未设置 key 变量（返回 `key_variable`，不发送请求） |
| `key_rejected` | HTTP 401/403 |
| `model_not_found` | 服务商不提供该模型 |
| `rate_limited` | 限流或额度不足 |
| `network` / `timeout` | 无法连接 / 响应超时 |
| `provider_error` | 其他服务商错误 |

**key 与保存时的地址绑定**（打码显示为 `sk…7890`；留空保留，输入新值替换，清空删除）：

```mermaid
flowchart TD
  S[保存连接] --> E{key 字段}
  E -->|"输入了 key"| OK[保存]
  E -->|"选了 使用 OPENAI_API_KEY"| V["保存为 env:OPENAI_API_KEY，<br/>只用于服务商自己的地址"]
  E -->|"输入了 env:…"| X[拒绝，422]
  E -->|"未改，地址变了"| X
  E -->|"留空，填了地址"| P[保存为 markitai-no-key]
```

- 被拒组合需连同新地址直接输入 key，或手动写入配置文件（[自定义 API 端点](./configuration.md#custom-api-endpoint)）。
- **`markitai-no-key`** 防止服务器环境变量 key 泄露到自定义/本地地址（LM Studio、vLLM、llama.cpp）；已有 key 的连接不能改成指向另一地址的无 key 连接（422）。
- **云登录**：Vertex AI 使用服务器 Google ADC，因此页面仅允许官方端点（自定义地址返回 422）；Amazon Bedrock 支持自定义地址，无 key 时发送 `markitai-no-key`。

## 用户的模型与共享模型 {#users-models-and-shared-models}

```mermaid
flowchart LR
  J[用户的转换] --> P{模型池，按权重}
  P --> M[用户自己的模型]
  P --> S[管理员共享的模型]
  M -.->|请求失败| P
  S -.->|请求失败| P
```

- **用户自己的模型（`系统设置 → 模型`）**：最多 50 个，存于 `~/.markitai/serve/user-models/<令牌-id>.json`（仅当前用户可读，CLI 与管理员不可见；撤销令牌即删除）。行内修改权重 `0–100`。需用户自己的 key 或无 key 公网地址；拒绝服务器订阅/Vertex AI/无 key Bedrock、`env:` 引用及非公网/回环/内网/链路本地地址（不走代理和重定向）。
- **共享模型**：管理员设为**共享**（`"model_info": {"share": "shared"}`）。用户只见模型 ID、服务商和权重（隐藏 key/地址），可单独设权重（`0` 关闭，**改用管理员的 N** 恢复），并可测试（单并发、每分钟 6 次，仅告知通断）。既无自有也无共享模型时返回 `llm_unavailable`。
- **用户的配置**：与[管理员配置](#edit-config)相同的打码、差异与版本冲突流程，仅限 `{models, providers, shared}`。

## 配置 {#edit-config}

**系统设置 → 配置**将可视化设置按用途拆分为独立卡片，并与打码的 `config.json` 文本编辑器并列（标题栏仅显示 `config.json` 与**复制路径**而不暴露系统绝对路径，空配置时保持紧凑高度，实时校验 JSON、**查看修改**展示差异、保留排版与 CRLF、拒绝过期版本（**加载当前文件**），模型改动立即生效，其他改动提示重启）。纯布尔选项统一使用开关控件（`role="switch"`），多态选项按由弱到强排列且**关闭**居左：

- **网页抓取**：浏览器引擎（可选 Chrome Headless Shell 安装降级为次级按钮）、本机已登录 Chromium 复用（`fetch.playwright.attach` 为 `off` 时隐藏状态/权限诊断，且 `GET /api/settings/browser` 跳过本机浏览器探测），以及三态**远端抓取服务**（`关闭` / `手动` / `自动`；配置文件中的旧版 CLI 专属 `ask` 以只读标签保留，保存其他设置时绝不静默覆盖）。
- **内置浏览器**（仅 macOS 桌面端）：**打开网页的方式**、**内置浏览器自动回退**开关（默认**开启**；关闭后停止站点拒访时的自动内置浏览器回退与普通单条/批量重试的内置浏览器路由，仍可随时手动**在内置浏览器提取**），以及持久站点会话与 Cookie 导入（完整列出所有匹配站点并显式执行单次最多 `maxDomains: 64` 个域名上限，无已保存会话时隐藏域名框）。
- **网页剪藏**（启用 `clip_inbox` 时可见）：可拖拽书签小工具、带图标书签导出与复制代码。
- **恢复默认**（位于配置页顶栏）：同步重置本页配置、桌面端浏览器偏好与 macOS App 管理确认状态，同时保留已配置的模型、密钥与已保存 Cookie；当 `config.json` 存在未保存或无效草稿时禁用重置，绝不静默提交或丢弃草稿。

## API {#api}

错误统一返回 `{"detail", "code", "reason"}`。完整 Schema 见 `GET /api/openapi.json`（需鉴权）。Cloudflare（`strategy`/`backend: "cloudflare"`）每次请求均须附 `"remote_processing": "cloudflare"`（仅管理员）。

| 代码 | 何时出现 |
|------|----------|
| 400 `host_not_allowed` | 未放行的 `Host`（加 `--allowed-host`） |
| 401 `token_required` / `ticket_invalid` / `clip_key_invalid` | 缺少/已撤销令牌、下载票据无效/过期/复用，或 `POST /api/clips` 缺少/错误 `X-Markitai-Clip-Key` |
| 403 `remote_processing_forbidden` / `remote_url_forbidden` | 用户令牌请求远程抓取/Cloudflare，或 `--no-auth` 下远程提交 URL |
| 403 `settings_forbidden` / `origin_not_allowed` / `user_token_required` | 无权访问设置/令牌、跨源变更，或非用户令牌访问 `/api/me/*` |
| 404 `job_not_found` | 未知/过期任务，或非该用户令牌创建的任务 |
| 409 `token_disabled` / `batch_pending` / `item_busy` / `stale_revision` | `--no-auth` 下访问令牌路由、重试未收取的 `--llm-batch` 条目、对非失败或忙碌条目上报抓取尝试，或乐观锁版本/时间戳不匹配 |
| 413 `file_too_large` | 文件超过 100 MB（拒收上传最多排空 100 MiB / 120 s，以便反向代理转发真实错误） |
| 422 `invalid_options` / `invalid_url` / `invalid_label` / `invalid_attempt_body` / `unsupported_url_scheme` / `unsupported_format` / `llm_unavailable` | 参数、URL、标签（超过 120 字符）或抓取尝试上报请求体无效、对照抓拍遇到不支持预览的链接，或请求 LLM 却无可用模型（单条增强为 409） |
| 422 `server_credentials` / `server_address` / `invalid_convert_defaults` | 用户模型请求服务器/云凭据或非公网/内网地址，或保存不允许的默认转换选项（Cloudflare；用户令牌同样禁止 `defuddle`/`jina`） |
| 429 `auth_rate_limited` / `too_many_tickets` / 500 `token_persistence_failed` / 503 `updating` | 针对短访问码的连续不同错误尝试触发限流（含 `Retry-After`）、活跃下载票据超过 64 个、重新生成令牌落盘失败（保留旧令牌），或服务正在排空等待原地更新 |

| 端点 | 说明 |
|------|------|
| `GET /api/capabilities` | 构建信息、预设、功能开关（含 `fetch_attempt_report`）、OCR 语言、限制及调用者 `access.role` 与 `access.auth_required`（`--no-auth` 下为 `false`） |
| `POST /api/jobs`、`GET/PATCH /api/jobs/{job_id}`、`/events`、`/cancel` | 提交（`files`、`urls`、`options`、`label`；展开 `.urls`）、查询（`warnings`、`error_code`、`page_sources`、`pricing`、可选的 URL `fetch_strategy` / `fetch_chain` / `fetch_attempts` 及可选机器可读 `code` 如 `browser_unavailable`、`partial_text`）、重命名（`{"label": string \| null}`）、SSE 进度流、停止排队项 |
| `POST …/items/{item_id}/retry`、`POST …/items/{item_id}/attempts`、`DELETE …/items/{item_id}` | 重试（支持可选 `captured_html` 原地重试 URL，记录 `fetch_strategy: "builtin_browser"` 并保留续接此前失败的 `fetch_attempts` / `fetch_chain`）、上报失败的 `builtin_browser` 尝试（`features.fetch_attempt_report`，仅受信任调用方、受限 `code` 枚举与可选 `expected_finished_at`，以 `FORMAT = 2` 持久化）或 `operation: "enhance"` / 永久删除条目及文件 |
| `GET …/items/{item_id}/result`、`/document`、`/assets/{path}`、`/archive` | Markdown（`?max_bytes=N >= 1024`，上限 64 MiB）、[文档 JSON](./cli.md#format)、内联图片、单条 `.zip` |
| `GET …/items/{item_id}/original`（`/file`、`/view`、`/pages/{n}`、`/outline`、`/blocks`）、`POST …/original/capture` | 对照原件元数据、PDF 页面/文本/书签、网页快照与区块；对转换时未保留原件的 URL 条目按需抓拍并仅作为对照预览缓存（`download: null`，不计入文件列表与 `.zip`） |
| `GET /api/jobs/{job_id}/archive`、`/files/{path}`、`POST /api/download-tickets` | 任务 `.zip`、配套文件、60 秒单次 `?ticket=`（最多 64 个活跃票据） |
| `GET/DELETE /api/history`、`/archive`、`POST /api/history/delete` | 列表（`?include=items`）、打包全部 `.zip`、单条或批量删除（≤1000） |
| `/api/settings/llm*`、`/api/settings/browser*`、`GET/PUT /api/convert-defaults`、`GET/PUT /api/settings/config` | 管理员模型/服务商、浏览器引擎状态（`fetch.playwright.attach` 为 `off` 时跳过本机 Chromium 探测；含静默 macOS `app_management_status`/`app_management_host` 与本机复用权限诊断 `attach_permission_blocked`/`attach_port_open`）/一键安装与 macOS 系统设置快捷入口（`GET /api/settings/browser`、`POST /api/settings/browser/install`、`POST /api/settings/browser/open-app-management`、`POST /api/settings/browser/open-full-disk-access`）、选项默认值（`GET` 返回 `{server, own, defaults, scope, can_save, revision}`；`PUT` 校验 `expected_revision`，`defaults: null` 清空）、打码配置 |
| `GET /api/clips/key`、`POST /api/clips`、`GET /api/clips/events`、`POST /api/clips/{clip_id}/claim` | 本机回环书签剪藏收件箱：管理员读取持久化 `~/.markitai/serve/clip-key`，`/clip` 中继凭 `X-Markitai-Clip-Key` 暂存网页 HTML（上限 50 MiB HTML / 64 MiB 请求体，无需管理员令牌），SSE 仅推送轻量 ID，首个调用 `claim` 的工作台原子认领（队列上限 8 条 / 总计 128 MiB，120 秒过期） |
| `GET/POST/DELETE /api/update`、`POST /api/update/check`、`POST /api/update/restart` | 本机直连回环管理员原地更新与手动检查（对外暴露监听地址、`--allowed-host` 或桌面应用托管服务下禁用；用户令牌被拒绝）；`markitai update` 使用 `MARKITAI_HOME/serve/control` 中仅当前用户可读的密钥通过 `/api/update/restart` 重启运行中的服务（仅本机回环直连） |
| `POST /api/access-token/regenerate`、`/api/access-tokens[/{id}]` | 重新生成管理员令牌；列表/创建/撤销用户令牌（仅管理员） |
| `/api/me/models*`、`GET/PUT /api/me/config` | 用户令牌自有模型、共享权重（`PATCH …/shared/{id}`）、共享测试（`POST …/test`）、打码配置 |

- **请求体与上传上限**：单文件 `100 MiB`、单任务 `1,000` 项、单次请求 `5 GiB + 64 MiB`、文本字段 `1 MiB`、JSON Markdown 正文 `64 MiB`（摘要不限）。上传路径展平为文件名（重名自动改为 `name (2).ext`）。
- **下载与响应头**：拒绝路径穿越与符号链接；下载响应附带 `Content-Disposition: attachment` 与 `X-Content-Type-Options: nosniff`；ZIP 压缩包按请求在私有临时文件中生成（排除 `.images.lock`）。所有设置与令牌响应发送 `Cache-Control: no-store`。
- **优雅关闭**：收到 `SIGINT`/`SIGTERM` 时等待运行中的转换完成，并将排队项标为已取消（排队中的重跑条目恢复原结果）。

前端双后端契约、桌面端托管模式以及服务端加锁与缓存细节见 [`docs/web-ui.md`](../web-ui.md)、[`docs/desktop-web.md`](../desktop-web.md)、[`docs/service-settings.md`](../service-settings.md) 与 [`docs/provider-management.md`](../provider-management.md)。

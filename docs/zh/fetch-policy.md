# 抓取策略引擎

给 markitai 一个 URL 时，它本地优先，逐个尝试抓取策略，直到拿到可用的内容。普通 URL 只在你选择或显式同意远程阅读服务（`defuddle`、`jina`、`cloudflare`）时才会离开本机；唯一的默认外部回退是针对公开、无凭据 X/Twitter 帖子遇到未登录/年龄限制遮罩时回退到公开镜像 `api.vxtwitter.com`（可通过 `fetch.remote_consent: never`、`--no-remote-fetch`、`MARKITAI_NO_REMOTE_FETCH=1`、`local_only_patterns`/`NO_PROXY` 或 `fetch.playwright.cookies` 关闭）。

## 浏览器

需要 JavaScript 的页面和网页截图使用本机的 Chrome、Chromium 或 Edge，由 markitai 在 Rust 中通过 CDP 直接驱动（无需 Node 或 Python Playwright 运行时）。找不到浏览器时，安装脚本会提议装一个（可选组件，默认是）：

::: code-group
```bash [Linux/macOS]
curl -fsSL https://markitai.dev/setup.sh | sh
```

```powershell [Windows]
powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"
```
:::

<details>
<summary>不用安装脚本</summary>

`markitai doctor --fix` 会把 Google 的 Chrome for Testing headless shell 下载到 `~/.markitai/browsers/native`（Windows ARM64 除外），全流程带文件锁、禁止重定向、严格体积上限校验（manifest 上限 `1 MiB`、压缩包 `512 MiB`、解压后 `1.5 GiB` / `16,384` 个条目）、CDP 启动自检与原子回执发布。若显式指定的 `MARKITAI_BROWSER_EXECUTABLE` 或 `fetch.playwright.executable_path` 不可用，不会被静默替换。`markitai doctor` 会将浏览器启动探测缓存 7 天到 `doctor-chromium-launch.json`（macOS `.app` 包仅检查 `--version`；Windows 容忍首次启动杀软扫描变慢）。markitai 按以下顺序查找浏览器：`MARKITAI_BROWSER_EXECUTABLE`、`fetch.playwright.executable_path`、它自己安装的浏览器、`PATH`、Windows 常见位置（包括 Edge），最后是 Playwright 的浏览器目录（`PLAYWRIGHT_BROWSERS_PATH`，否则用它的默认缓存目录）。在 macOS 上，隐式自动发现会跳过 `.app` 应用包（如 `/Applications/Google Chrome.app`），避免触发 macOS「已阻止修改 Mac 上的 App」拦截；推荐通过 `markitai doctor --fix` 或网页工作台「设置 → 配置」安装内置 Chrome Headless Shell，也可显式将 `fetch.playwright.executable_path`（或 `MARKITAI_BROWSER_EXECUTABLE`）指向 `/Applications/Google Chrome.app` 并在「系统设置 → 隐私与安全 → App 管理」中为 Markitai（或终端）开启授权。

本地浏览器默认启用 Chromium 沙箱（Linux 拒绝以 root 运行，容器内请使用非 root 用户），也不会破解验证码或模拟人工交互。

</details>

## 策略选择逻辑

- **`-s <策略>`**（`static`、`playwright`、`defuddle`、`jina`、`cloudflare`）：只用那一种策略。选定的远程阅读服务被拒绝或失败时，转换不会就此结束：页面改在本地读取（先 static，再浏览器），也不会去问别的远程服务。
- **自定义顺序**：域名配置的 `strategy_priority` 或 `prefer_strategy`，或全局的 `fetch.policy.strategy_priority`。
- **`auto`**（默认）：下面几种顺序之一，最多尝试 `max_strategy_hops` 种策略，第一个通过[校验](#result-validation)的结果胜出：

```mermaid
flowchart TD
  U["URL，-s auto"] --> L{"仅限本地的 URL？"}
  L -->|是| LO[只用本地策略]
  L -->|否| S{"浏览器域名？"}
  S -->|"学到的"| B[先浏览器，再远程]
  S -->|"在你的 fallback_patterns 里"| BS[先浏览器，再 static，再远程]
  S -->|否| D[先 static，再浏览器，再远程]
```

仅限本地的 URL 指私有地址、带凭据，或匹配 `local_only_patterns`、`NO_PROXY` 的 URL（[见下文](#remote-readers-and-local-only-urls)），它也优先于自定义顺序。

每次转换 URL 时，markitai 都会按顺序记录实际尝试过的策略链（`fetch_chain`）、逐步结果、可选机器可读状态码与精简失败原因（`fetch_attempts`：`{ strategy, outcome, code?, reason? }`，例如无本机浏览器时的 `code: "browser_unavailable"`、保留 JS 壳正文时的 `code: "partial_text"`，以及经 `POST /api/jobs/{job_id}/items/{item_id}/attempts` 上报的 `builtin_browser` 失败码），以及最终胜出的策略（`fetch_strategy`：`static`、`playwright`、`attach`、`vxtwitter`、`defuddle`、`jina`、`cloudflare`，以及桌面端内置浏览器捕获重试的 `builtin_browser`）。这些可选字段会写入 `markitai serve` 的 URL 条目与 CLI `--record-history` 历史归档（本地文件省略）。在工作台任务**详情**页中，单步直连 `static` 显示纯文本，多步回退直接在**抓取方式**行内以单行不换行的方式内联呈现回退轨迹（前置失败步骤与精简原因 `→` 胜出策略，无需弹层），失败 URL 则在行内显示精简状态并在诊断区内联展示完整尝试链。

### 默认顺序

内置静态抓取器不用浏览器就能读取大多数文章，而且不把 URL 发给任何地方（`static` → 本机浏览器 → 按需开启的 `defuddle` → `jina` → `cloudflare`）：

<StrategyChain />

### 浏览器优先的顺序

你自己写的 `fetch.fallback_patterns` 列表里的域名（及其子域名）在 CLI `auto` 下从浏览器开始（`playwright` → `static` → 按需开启的远程服务；`serve`、`mcp` 与语言绑定会忽略 `fetch.fallback_patterns`）：

<StrategyChain mode="listed" />

markitai [学到](#spa-learning)需要 JavaScript 的域名跳过 static 尝试（`playwright` → 按需开启的远程服务）：

<StrategyChain mode="learned" />

`markitai config list` 显示的内置 `fallback_patterns` 列表不起作用；X 帖子从静态页面读取更快。

<details>
<summary>X/Twitter 帖子</summary>

`auto` 用内置帖子读取器从 X 自己的静态页面读取帖子（输出 `<user>-status-<id>.md`），通常只要一两秒。镜像地址（`fxtwitter.com`、`vxtwitter.com`、`fixupx.com` 等）按对应的 `x.com` 帖子读取，`t.co` 链接每个用一次请求解析。

当 X 对公开且不含凭据的帖子返回未登录/年龄限制遮罩（`BlurredMediaTombstone`），或公开 X 视频帖子经浏览器渲染后只有视频占位而没有可直接播放的 MP4 链接时，`auto` 会附带非致命提示从公开 X 镜像（`api.vxtwitter.com` / `api.fxtwitter.com`）回退或补充可播放视频链接，除非已禁用外部回退（`fetch.remote_consent: never`、`--no-remote-fetch`、`MARKITAI_NO_REMOTE_FETCH=1`、`local_only_patterns`/`NO_PROXY`、已配置 `fetch.playwright.cookies` 或 `serve` 用户令牌任务）。显式远程策略（`-s defuddle|jina|cloudflare`）绝不会静默把 URL 发往 `api.vxtwitter.com`。外部回退被禁用或不可用时，遮罩帖子会返回登录拒绝提示，引导配置 `x.com` cookie（`fetch.playwright.cookies` 配合 `-s playwright`）或使用 `-s defuddle` / `fetch.remote_consent`。

</details>

### 远程阅读服务与仅限本地的 URL {#remote-readers-and-local-only-urls}

远程阅读服务有 defuddle.md、Jina Reader 和 Cloudflare Browser Rendering（用你的账户）。markitai 逐个尝试，URL 只发给正在尝试的那一个：

| 服务 | 接口与认证 | 说明 |
|------|------------|------|
| **defuddle** | `GET https://defuddle.md/<percent-encoded-URL>`（无需密钥） | 返回 Markdown 与 frontmatter；上游最多缓存 5 分钟 |
| **jina** | `GET https://r.jina.ai/<URL>`（`Accept: application/json`，可选 `fetch.jina.api_key` / `JINA_API_KEY`） | `--no-cache` 发送 `X-No-Cache: true` |
| **cloudflare** | `POST https://api.cloudflare.com/client/v4/accounts/<id>/browser-rendering/content`（`api_token` + `account_id`） | 文件后端（`-b cloudflare`）调用 Workers AI `toMarkdown` 转换受支持格式；不支持的格式以及 `--ocr`/`--screenshot` 运行保持本地原生；外部费用不计入 LLM 费用小计 |

| `fetch.remote_consent` | `auto` 是否回退到它们 | `-s defuddle/jina/cloudflare` | `fetch.strategy` 设为远程 |
|------------------------|-----------------------|-------------------------------|---------------------------|
| 没有写（`config list` 显示 `always`） | 对普通 URL 从不（公开 X 遮罩除非关闭否则可能用 `api.vxtwitter.com`）；它们可能解决的失败会说明如何允许 | 运行 | 运行 |
| 你自己写的 `always` | 是；第一次在 stderr 提示一行 | 运行 | 运行 |
| `ask` | 在终端里每次运行问一次；没有终端（或用了 `--quiet`）则跳过并说明 | 运行 | 在终端询问；无终端时拒绝 |
| `never`，或 `--no-remote-fetch` | 从不 | 拒绝，改在本地读取 | 拒绝 |

```bash
markitai config set fetch.remote_consent always   # 1.x 默认就有的远程回退
```

无论什么策略或设置，下面这些都只走本地：

- localhost、私有 IP 和内网主机名（`.local`、`.internal`、`.lan`、`.home`、`.corp`、单标签主机名），以及解析到这些地址的主机
- 带凭据的 URL：userinfo；名字像机密的查询或片段参数（`token`、`key`、`password`、`pass`、`pw`、`passphrase`、`sig`、`code`、`session`、`apiKey` 等）；JWT 或看起来随机的长路径段；`/reset/`、`/verify/`、`/token/`、`/invite/` 等路由后面的 token（带数字的短码如 `/verify/123456` 也算）
- 设置了 `MARKITAI_NO_REMOTE_FETCH=1` 时的一切

消息、`--json`、frontmatter、报告、历史记录和网页工作台显示这类 URL 时去掉 userinfo，每个机密路径段和机密查询值都显示为 `REDACTED`；日志显示为 `[REDACTED]`，并且不保留查询和片段。`fetch.policy.local_only_patterns` 和 `NO_PROXY` 同样让匹配的域名只走本地；对公网 URL，单次运行的 `-s` 可以覆盖它们。在 `markitai serve` 里，只有你写下的 `always` 才会开启通用远程回退，[用户令牌](./serve-reference.md#user-tokens)的任务从不使用远程阅读服务；MCP 和各语言绑定从不回退到通用远程阅读服务（`defuddle`、`jina`、`cloudflare`），但在管理员 `serve`、MCP 和各语言绑定中，遇到登录墙占位页的公开、无凭据 X 帖子仍遵循上文相同的 `api.vxtwitter.com` 回退与关闭规则。

## 拒绝自动化客户端的站点 {#sites-that-refuse-automated-clients}

| 站点 | 默认 `auto` | 处理方式 |
|------|-------------|----------|
| 掘金、CSDN、简书、博客园、SegmentFault、少数派、36氪、虎嗅、InfoQ、V2EX、dev.to、GitHub、HN、微博文章 | 静态抓取可用 | 内置[站点提取器](../html.md#reading-sites)自动清理正文 |
| 微信公众号（`mp.weixin.qq.com`）、开源中国、语雀、公开 Notion | 本机浏览器可用 | 安装 Chrome 后由 `auto` 自动切换 |
| 知乎、豆瓣、B站专栏/图文、今日头条、Reddit、Quora、Stack Overflow、Hashnode、Medium | 被拒（反爬/验证码/登录墙） | 在 CLI 使用 `--attach fallback`，或在「设置 → 配置」开启「复用本机已登录浏览器」（`fetch.playwright.attach: "fallback"`，配合 Chrome 144+/Edge 的 `chrome://inspect/#remote-debugging`）、在 macOS 桌面端点击「在内置浏览器提取」或从本机 Chrome/Edge/Brave/Arc Profile 按站点导入 Cookie（后续转换自动复用内置持久会话）、使用「设置 → 配置」里的零安装书签小工具（支持 Safari/Firefox/任意浏览器），或在浏览器中保存 HTML（非 MHTML）后本地转换，或在 `fetch.playwright.cookies` 中配置自己的登录 cookie 并配合 `-s playwright`（cookie 绝不会发给静态 HTTP 或远程服务） |

## 配置 {#configuration}

写在 `markitai.json` 里：

```json
{
  "fetch": {
    "remote_consent": "always",
    "policy": { "max_strategy_hops": 5, "local_only_patterns": ["*.corp.example"] },
    "domain_profiles": {
      "app.example.com": { "wait_for": "networkidle", "extra_wait_ms": 2000 },
      "docs.example.com": { "prefer_strategy": "static" }
    }
  }
}
```

### Policy 选项

| `fetch.policy` | 默认值 | 说明 |
|--------|---------|-------------|
| `enabled` | `true` | 开关策略排序 |
| `max_strategy_hops` | `5` | 最多尝试几种策略（1–6） |
| `strategy_priority` | `null` | 全局策略顺序 |
| `local_only_patterns` | `[]` | 只走本地的域名和 IP（`NO_PROXY` 语法） |
| `inherit_no_proxy` | `true` | `NO_PROXY` 条目也只走本地 |

### 域名配置

域名配置只作用于完全相同的 `host[:port]`，不包括子域名。

| `fetch.domain_profiles.<域名>` | 默认值 | 说明 |
|--------|---------|-------------|
| `wait_for_selector` | `null` | 等待的 CSS 选择器 |
| `wait_for` | `null` | `load`、`domcontentloaded` 或 `networkidle`；不设则继承 `fetch.playwright.wait_for` |
| `extra_wait_ms` | `null` | 额外等待上限，页面稳定即结束；不设则继承 `fetch.playwright.extra_wait_ms` |
| `prefer_strategy` | `null` | 优先尝试的策略 |
| `strategy_priority` | `null` | 完整顺序（覆盖全局顺序和 `prefer_strategy`） |
| `skip_auto_scroll` | `false` | 单内容页面不自动滚动 |
| `reject_resource_patterns` | `null` | 拦截匹配的浏览器请求，如 `["**/analytics/**"]` |

内置配置覆盖 `github.com`、`x.com` 和 `twitter.com`（包括它们的 `www.` 和 `mobile.` 主机）；你的配置只覆盖你设了的字段。

### 浏览器会话

| `fetch.playwright` | 默认值 | 说明 |
|--------|---------|-------------|
| `session_mode` | `"isolated"` | `isolated`：每个页面新开一个浏览器上下文；`domain_persistent`：在一次运行内（一次 CLI 运行、一个 serve 任务、一个 MCP 连接）按域名复用 cookie 和存储 |
| `session_ttl_seconds` | `600` | 持久会话保留时长（60–7200） |
| `attach` | `"off"` | `"off"`、`"fallback"` 或 `"always"`：通过 `DevToolsActivePort`（`chrome://inspect/#remote-debugging`）直连正在运行的本机 Chrome/Edge/Brave/Arc，直接复用已登录会话与已打开标签页（无需导出 Cookie，也不会触发 macOS「App 管理」弹窗；设为 `"off"` 时，`browser::status()` 与 `GET /api/settings/browser` 完全跳过本机浏览器探测；在 macOS `Markitai.app` 中读取浏览器 `DevToolsActivePort` 需授予「完全磁盘访问权限」，版本更新后若系统设置中的开关仍显示开启，需先关闭再重新开启） |

无头浏览器会话在两次运行之间不保留任何状态；相对地，`fetch.playwright.attach` 会复用你正在运行的浏览器配置（记录为 `fetch_strategy: "attach"`），macOS 桌面端右侧嵌入式内置浏览器则使用独立持久化的 WebKit 会话（`WKWebsiteDataStore`），支持站点拒绝时自动回退内置浏览器并原地更新失败任务（`captured_html_retry`，记录为 `fetch_strategy: "builtin_browser"`；失败、超时或用户取消的捕获可通过 `features.fetch_attempt_report` 持久化结构化 `builtin_browser` 失败步骤，且用户取消绝不触发服务端回退）、遇验证码时自动滑出右侧窗口完成一次人工验证，以及按「选 Profile → 选站点 → 导入」从本机 Chrome/Chromium 导入 Cookie（完整列出所有匹配站点并显式限制单次最多 `maxDomains: 64` 个域名）并在后续转换同站点网页时自动复用会话。内置浏览器自动回退默认**开启**，可在 macOS 桌面端**系统设置 → 配置 → 内置浏览器 → 内置浏览器自动回退**中关闭（关闭后停止站点拒访时的自动内置浏览器回退与普通单条/批量重试的内置浏览器路由，仅使用服务端策略，仍可随时手动**在内置浏览器提取**；**恢复默认**会重新开启）。无头浏览器使用的登录 cookie 写在 `fetch.playwright.cookies` 里（[配置](./configuration.md#browser-settings)）；网络代理规则见[代理](./configuration.md#proxies)。

## 静态抓取

- 它以 `markitai/<版本> (+https://github.com/Ynewtime/markitai)` 表明身份，维基百科等拒绝库 User-Agent 的站点会响应它。遇到 401 或 403 时用桌面浏览器的请求头重试一次；请求发出前连接就被断开时重试两次。超时不重试；`404` 和 `410` 绝不触发远程回退。
- PDF 响应（含经浏览器登录下载的 PDF）直接交由内置 [PDF 读取器](../pdf.md#downloaded-pdfs)处理且不作为 HTML 缓存；其他文档类型按 URL 的文件扩展名转换。
- CSV、TSV、reStructuredText、Org、LaTeX 和 notebook 文本按同格式本地文件的方式读取（CSV 会变成表格）：依据其类型（`text/csv`、`text/tab-separated-values` 等），或路径以 `.csv`、`.tsv`、`.rst`、`.org`、`.tex`、`.latex`、`.ipynb` 结尾的 `text/plain` 响应（原始文件托管站点就是这样提供它们的）。最终路径以 `.htm` 或 `.html` 结尾且以 HTML doctype/根元素开头、以 `</html>` 结尾的 `text/plain` 响应会按 HTML 解析；其他纯文本保持原样。
- 最多跟随 10 次重定向和 `<meta refresh>`；响应最大 500 MiB。markitai 自己发出的 HTTP 请求（页面、图片、远程服务）不发送 `Referer`，所以重定向不会把来源地址（以及其中的 token）告诉下一个站点。

<details>
<summary>字符编码与链接</summary>

解码顺序同浏览器：BOM、`Content-Type` 的 charset、前 1024 字节里的 `<meta charset>`，最后检测。旧标签按浏览器的方式映射（`gb2312`/`gbk` → GB18030，`shift_jis` → Windows-31J，`iso-8859-1` → Windows-1252）。相对链接和图片按重定向后的 URL 解析。

</details>

## 工作原理

### 结果校验 {#result-validation}

内容为空或过短、返回 200 的错误页、错标为文本的二进制数据、登录墙、验证页面（微信、知乎等）以及反爬或验证码页面（Cloudflare、Turnstile、reCAPTCHA、hCaptcha、Geetest、DataDome、PerimeterX、Incapsula、AWS WAF）都会校验失败并转到下一个策略（包括远程阅读服务返回此类验证页时，绝不会错当正文保存）。错误信息会说明网站做了什么、可以试试什么。

### SPA 学习 {#spa-learning}

```mermaid
flowchart LR
  S[static：页面要求 JavaScript] --> B{"浏览器能读到？"}
  B -->|是| C[记住该域名] --> N[下次先用浏览器]
  B -->|否| K[什么都不记]
```

只有这个信号写入缓存（验证码、登录墙、网络错误都不会），且只检查 HTML 页面。域名 30 天未命中即移出；`markitai cache spa-domains` 查看或清除这些域名（最多 4,096 个）。

### 页面缓存

抓取到的 HTML 和文本页面缓存 `cache.fetch_ttl_seconds`（24 小时）；带 `ETag` 或 `Last-Modified` 的页面无论 TTL 如何都会在每次运行时发起条件请求重新验证（`304` 命中缓存，有效 `200` 替换缓存）。需鉴权或私有响应不进入共享缓存。`--no-cache` 跳过读取缓存，也会要求 Jina 不使用它的缓存。

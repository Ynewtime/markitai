# 更新日志

本项目的所有重要变更都会记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，
版本号遵循[语义化版本](https://semver.org/spec/v2.0.0.html)规范
（[版本规则](https://github.com/Ynewtime/markitai/blob/main/docs/versioning.md)）。
1.x 版本是 Python 实现，见
[1.2.0 更新日志](https://github.com/Ynewtime/markitai/blob/v1.2.0/CHANGELOG.zh.md)。

## [2.13.0] - 2026-12-26

全链路 URL 抓取策略链与逐步失败诊断、工作台信息架构与系统设置重构（含统一失败归因与自动化防回归门禁）、macOS 桌面端内置浏览器回退编排与原生内联状态横幅及完整 Chrome Cookie 站点列举、轻量 `markitai-vision` 工作区拆分，以及 CI 与测试确定性升级。

### 新增

- **URL 抓取策略链、结构化状态码与尝试上报接口**：在全链路追踪有序策略链 `fetch_chain` 与逐步结果 `fetch_attempts`（`{ strategy, outcome, code?, reason? }`，覆盖 `static`、`playwright`、`attach`、`vxtwitter`、`defuddle`、`jina`、`cloudflare`、`builtin_browser`），写入 `browser_unavailable`（复用 `attempts.browser_strategy`）与 `partial_text`（保留 JS 壳正文）等结构化状态码，记录本机 CDP 复用 `fetch_strategy: "attach"` 与 `captured_html` 重试 `fetch_strategy: "builtin_browser"`，并新增 `POST /api/jobs/{job_id}/items/{item_id}/attempts`（`features.fetch_attempt_report`，向后兼容 `FORMAT = 2`，TypeScript 侧可选）以持久化失败、超时或取消的内置浏览器尝试。
- **统一失败原因分类、回退捕获协调器与 macOS 原生内联横幅**：新增统一失败原因分类器（`failure-cause.ts`）、按运行能力区分的恢复提示及按原因分组的批次失败筛选；新增串行 `RelayRun` 捕获协调器，为每次捕获配备 `AbortController` 并收敛至单个中性 `tone: "progress"` 进度槽（取消后立即停止且绝不回退服务端）；在 `mw_macos_app.m` 工具栏与 `WKWebView` 之间新增 32pt 原生内联状态/验证横幅以替代静默 `NSBeep()` 与无效网址静默丢弃（`OpenRelay` 支持可选第 4 参数 `reason="verification_required"`），并新增 `capabilities.access.auth_required` 在 `--no-auth` 下隐藏「访问令牌」。
- **轻量 `markitai-vision` crate、ZIP 预检与工作台自动化门禁**：拆分轻量 `markitai-vision` 工作区 crate，使 macOS wheel 构建 `markitai-vision-reader` 时仅编译约 30 个 crate 而非重编 411 个；在 `update::install` 中新增 ZIP `O(1)` 入口上限预检；新增并扩展工作台自动化校验脚本（`check-copy.mjs`、`check-test-style.mjs`、含无用类/断点/容器检查的 `check-css-scale.mjs` 与 145 对 `check-contrast.mjs`）。

### 变更

- **任务详情、批次排查与选项交互精简**：精简任务「详情」页并按结果形态呈现「抓取方式」（单步直连 `static` 显示纯文本，多步回退直接在「抓取方式」行内以单行不换行的方式内联展示回退轨迹——前置失败步骤与精简原因 `→` 胜出策略，失败条目在行内显示精简状态并在诊断区内联展示完整尝试链，旧服务端/历史记录自动降级读取 `fetch_chain` 或 frontmatter）；移除任务「详情」页中重复的结果摘录，未请求或未运行 LLM 时省略费用指标，单文件输出不再显示 `.zip` 下载，单标签失败条目采用紧凑贴顶高度，统一批次/总览排查视图（严格区分 `skipped ≠ done` 并移出「有提示」，按原因分组筛选失败项并展示 URL 抓取方式分布），按任务重命名「选项」分组并折叠 CLI 命令区，将版本/构建/更新状态合并为侧栏底部单个按钮。
- **按用途归类的系统设置 → 配置与内置浏览器偏好**：将**系统设置 → 配置**拆分为按用途归类的**网页抓取**、**内置浏览器**、**网页剪藏**卡片，纯布尔项统一使用 `<Switch>`、多态 `<Choice>` 遵循「关闭居左」、只读保留旧版 CLI `ask`、隐藏 `config.json` 绝对路径并采用紧凑自适应编辑器，配置页顶栏提供安全的**恢复默认**（覆盖 `macAuthAck` 与桌面端偏好并在存在未保存/无效 JSON 草稿时阻止重置）；将**内置浏览器自动回退**开关（`relayAutoFallback`，经 `NSUserDefaults` `MarkitaiRelayAutoFallback` / `localStorage` `markitai.relay.auto_fallback` 持久化）归入**系统设置 → 配置 → 内置浏览器**，无已保存站点会话时隐藏空态占位；收敛为单一 `760px` 断点（仅叶容器使用 `container-type`）并统一 `LayerStack` 弹层与 `Escape` 仲裁。
- **GitHub Actions CI 调优与基准文档刷新**：全面调优 GitHub Actions（`desktop-web.yml` 非发版 push 无 LTO 快速构建与并发组隔离、`website-check.yml` 路径收窄与 debug 二进制缓存、`check.yml` 纯 Rust vendor 缓存键 + 旧缓存自动修剪 + `intel-lint` 解耦 + `hash:1/2` 分片 + PR 纯文档收窄、Windows Defender 排除、`smoke_sdist` 快速构建、`test_web_dist.py` CI fail-closed、`release.yml` 仅干跑 `skip_tests` 与 `native.yml` 绑定/MSRV 触发）；同步基于 `v2.13.0`（`558ca3cf`）刷新全部 10 篇中英文基准测试文档与图表。

### 修复

- **macOS 回退生命周期、Chrome Cookie 导入与本机浏览器探测**：全量透传 `navGen` 并在关闭时立即递增失效与去重、校验 `CloseRelay` `operationId`、地址栏手动导航自动解绑 `retry` 身份并移除旧 `markitai:relay-pane` 事件；Chrome Cookie 导入（`mw_macos_cookies.m`）取消站点列表 64 条静默截断，改为显式返回 `maxDomains: 64` 与 `too_many_domains` 错误；`fetch.playwright.attach` 为 `off` 时 `browser::status()` 跳过本机浏览器探测；全量补齐 WebKit 输入法 `isComposing || keyCode === 229` 保护。
- **测试确定性与子进程泄漏清理**：加固剩余墙钟与 Windows tick 时序单测（含限定 `workbench.test.ts` 中 Windows 高亮缩放校准边界并提高 Bun 测试超时），并消除 3 个 macOS `ocr::reader` 子进程 `LEAK` 警告。

## [2.12.0] - 2026-12-25

全面升级 HTML、PDF、Office、EPUB、邮件、Apple Numbers、Notebook、标记语言与本地 OCR 的抽取质量与安全边界，增强工作台 Callout、任务列表与表格渲染，上线覆盖五大格式套件的 10 篇中英文公开基准测试文档与图表，并完成 Rust 与前端依赖整体升级。

### 新增

- **HTML 元数据、代码块、数学公式与 Callout 支持**：新增 BCP-47 `language` 提取与严格分离的 `published`/`modified` 多语种日期解析（URL frontmatter 中 `modified` 位于 `published` 之后），支持 `h1 == og:title` 共识、DOM/URL 路径日期兜底与扩展作者提取（含共作者与机构名称）；新增 Sphinx/Pygments、Highlight.js（含行号表）、JetBrains Writerside、PrismJS 与 GitHub 复合类代码块语言识别，MathJax v3 CHTML（`mjx-*`）公式重建与单行 `mlabeledtr` `\tag{...}`，以及 Docusaurus/VitePress/MDN `[!type]` Callout 映射。
- **Office、EPUB、邮件、Notebook 与标记语言能力扩展**：原生 PPTX 解析器新增 `<a:rPr>` 行内样式保留与 Markdown 转义；新增 OOXML（`docProps/core.xml`）、ODF（`meta.xml`）与 RTF（`\info`）有界标题/作者元数据提取；新增 Word 任务列表复选框、DOCX `<w:sym>` 符号字体映射与无引号 Unicode 货币符号（`¥`、`€`、`£`、`₩`、`₹` 等）；支持 EPUB 纯 SVG 章节、`.msg` 有界递归嵌套转发邮件与 `**Cc:**` 头、`.ipynb` `text/html` DataFrame 表格渲染、RST `list-table`/`csv-table`（禁止外部 `:file:`/`:url:` 读取）及 TeX `\multicolumn`/`\multirow` 跨行列 HTML 表格渲染。
- **工作台 Callout、任务列表与多语告警支持**：工作台预览新增安全的非交互式 GFM 任务复选框、10 类 `[!type]` Callout（符合 WCAG 2.2 AA 明暗对比规范）、感知 `rowspan`/`colspan` 视觉槽位的数字列对齐与 HTML `<table>` 行数统计、KaTeX 兼容的数学模式 `\tag{$...$}` 规范化，以及 `en`/`zh`/`ja` 三语 `modified` 元数据与 `spreadsheet.cache_sheet`、`markup.preserved_source`、`pdf.hidden_text` 转换告警本地化。
- **对外公开跨工具基准测试文档与图表**：新增覆盖 HTML、PDF、Office、图片与本地 OCR 及其他格式的 10 篇中英文公开基准测试文档（`docs/{html,pdf,office,ocr,format}-benchmarks.md` 及 `docs/zh/*`），配套 12 张响应式双语 SVG 图表、匹配子集对比、完整溯源与权衡说明、独立 Benchmarks 导航栏，以及 VitePress 中文 Callout 默认标题本地化。

### 变更

- **HTML 正文保留策略与提取性能**：将正文词数统计与去噪判定切换为 CJK 感知计数；升级宽松 JSON-LD 解析（`@graph`/`@id` 关联与控制字符/CDATA/实体恢复）、三级 CJK 感知标题后缀/面包屑清理、付费墙/`empty:hidden`/`with-ad`/老式表格布局正文保护、React Fizz 快照恢复及保守的评论/侧栏/页脚/离屏/CJK 相关推荐精准去噪；优化 SIMD HTML 预过滤与单遍有界元数据扫描。
- **图片处理与本地 OCR 默认行为**：将输入图片像素上限提升至 64 MP 并改用分块等比缩放以支持标准 600-DPI A4 扫描件（保持解码前 256 MiB 内存与 65,535 像素单边炸弹上限）；macOS Vision 默认启用带字母脚本守卫的 `detect` 策略；PaddleOCR 新增整页方向共识反方向行重读；扫描 PDF 中横线与对齐表格免遭插图裁切吞噬。
- **邮件、Excel 与 Org 提取优化**：Outlook `.msg` 改为优先提取富文本 HTML 正文；按内容特征过滤 Excel `veryHidden` 插件缓存表；自动清理 Org `:PROPERTIES:` 抽屉与标题元数据；EPUB 按 `application/oebps-package+xml` 准确筛选 `<rootfile>`。
- **核心与前端依赖升级**：升级 Rust 工作区与锁文件依赖（`cfb` 0.17.0、`quick-xml` 0.43.0、`windows-sys` 0.101.0、`zip` 9.10.1、`thiserror` 2.0.24、`uuid` 1.30.0、`napi` 3.18.0 及 29 个传递依赖，保持 MSRV `1.92`）与工作台/文档前端依赖（`marked` 18.4.4、`dompurify` 3.5.2、`@fontsource-variable/inter` 5.3.2、`@lobehub/icons-static-svg` 1.107.0 及 VitePress/Vue/Shiki/MiniSearch 更新），同步刷新依赖溯源与许可证声明。

### 修复

- **PDF 表格、色彩空间、标题与隐藏文本检测**：恢复 `booktabs` 纯横线表格、空列填空表、单列框线表与单行格线表，并将表格标题锚点移出管道表头单元格；修复连续与空格分隔 `. . .` 目录点线信任评分、ISO 32000-1 `/Separation`/`/ICCBased` 色彩求值、Type 3 字体缩放与彩色横幅白字可见性判断（大幅消除数字 PDF 误判扫描件/隐藏文本与 `--ocr` 误退化栅格 OCR，同时保持真实隐藏文本提示注入拦截）；阻止 `Figure N.`/`Table N.` 图注与长句误升标题；新增保守单页页眉页脚边栏过滤；修复粗体/LaTeX 词距、多栏栏距容忍、非覆盖插图 OCR 误判、序列号误报乱码与 `.jpg.jpg` 双重扩展名。
- **HTML 转义、公式、Callout 与元数据精度**：修复 `<annotation encoding="application/x-tex">` 优先于退化 `data-latex`/`alttext`、MathJax CHTML 矩阵包装与行内求和、字面量命令及 `<tag`/`](` 公式转义、`! ![img]` 防粘连以及对齐 Turndown 7.2.5 的图片 `alt`（含 `<` XSS 转义）、反斜杠引号标题与含空格引用链接 `<...>` 包裹；加固 Callout 过滤隐藏节点、`<script>` 标题、嵌套边界与非 MDN `.notecard` 误判；修复 Writerside UTF-8 安全缩进剥离与外层 `lang-*` 误标；保留含模板语法的标题、`<h1>` 印证副标题与 1970 年前/本地时区日期，并防止推荐链接 `<time>` 劫持发布时间。
- **Office、EPUB、Apple `.numbers`、邮件与 OCR 边界问题**：合并相邻粗体与行内代码包裹、修复表格单元格对称反引号转义、保留 XML 字面量词内下划线、修复 RTF `\info` DBCS 尾字节拆断并加固旧版 `.doc` `HYPERLINK` 解析；修复 EPUB SVG `<tspan>` 空格与 `<title>` 矢量回退；修复 Apple `.numbers` 双角点合并单元格并支持有界嵌套 `Index.zip` 解包；新增 `.eml` 空 HTML 回退、邮件头 Markdown 注入转义与 `.msg` 附件标签净化；消除 OCR 斜杠 `/` 误标斜体、修复双栏后跨栏页脚阅读顺序并过滤手写扫描件稀疏伪表格。
- **多格式安全、DoS 防护与界面修复**：消除 MathJax CHTML 指数级展开与 HTML 元数据二次方路径，对 JSON-LD `articleBody` 兜底做安全转义；阻断 PDF 循环 `/Separation` 递归、防护反向 `/Range` `clamp` panic、为 Form XObject 与函数流增加有界解压扣费与记忆化、替换非传递比较器并将分段 `booktabs` 扫描优化为 `O(N log N)`；消除 EPUB SVG `<a>` 链接克隆放大、通过共享与记忆化将 DOCX `w:num`/`numStyleLink` 优化为 `O(N)`、限制 `.msg` 嵌套树（共享 32 MiB 预算与超限纯文本回退）及 RST/Org/TeX 表格膨胀、将倾斜 OCR 横线检测优化为 `O(W)`，并修复工作台日语 320px 对比工具栏换行问题。

## [2.11.0] - 2026-12-24

macOS 桌面端右侧嵌入式内置浏览器（`NSSplitView`）与持久会话/Chromium Cookie 导入、站点拒访自动回退原地重试（`captured_html`）、任务列表表头排序与右键菜单、原生文件/文件夹选择面板修复，以及配置页与工作台多项细节打磨。

### 新增

- **macOS 桌面端右侧嵌入式内置浏览器（`NSSplitView`）**：将原有独立弹出的捕获窗口升级为嵌入主窗口右侧、可拖拽调宽的内置分屏面板，打开与关闭时保持主工作区宽度并还原窗口几何尺寸，支持「减弱动态效果」与焦点路由缩放快捷键，对固定宽度桌面网页自动双向缩放适配（`pageZoom`），顶栏提供简洁的「提取此页」主按钮、失焦域名强调地址栏及 `⋯` 菜单（导入 Cookie / 在系统浏览器打开）。
- **全局「打开网页的方式」桌面偏好**：在「系统设置 → 配置」新增基于 `NSUserDefaults` 的持久化选项，控制来源链接、对照页「打开网页」以及侧边栏「文档」「GitHub」默认在「内置浏览器」（独立浏览意图，不干扰提取任务）或「系统默认浏览器」打开，按住 `Command`/`Ctrl` 点击可临时在系统浏览器打开。
- **内置浏览器持久会话复用、Chromium Cookie 原子导入与自动回退原地重试**：支持从本机 Chromium 系浏览器（Chrome、Edge、Brave、Arc、Chromium）按「选 Profile → 选站点 → 导入」选择性导入 Cookie（采用 SQLite Online Backup API 原子读库、多租户公共后缀隔离、官方钥匙串授权、v24+ 密文前缀校验、写回读回校验与完整 `WKWebsiteDataStore` 清除），已保存站点超过 3 项时默认折叠。服务端 `POST /api/jobs/{job_id}/items/{item_id}/retry` 新增可选 `captured_html` 能力（`features.captured_html_retry`，含 `413` 体积上限、队列总内存预算、对照快照净化、旧资产原子清理与前端 `operationId` 精确绑定），支持站点拒访自动回退与单条/批次原地重试，不丢弃混合批次输入也不跨任务覆盖。
- **任务列表表头排序、右键菜单、配置页恢复默认与 macOS 稳定签名构建**：支持按「用时」「完成时间」升降序排序（运行中任务置顶）；支持单条与批次行右键快捷菜单（预览、详情、打开网页、重试、内置浏览器提取、导入 Cookie、配置参数重新转换、下载、重命名批次、删除，按 `Esc` 恢复焦点）；在「系统设置 → 配置」新增「恢复默认配置」卡片（保留已配置的模型与密钥）；`scripts/desktop_web_build.py` 新增 `--sign-identity` / `MARKITAI_MACOS_SIGN_IDENTITY` 支持本地或 Developer ID 稳定签名构建。

### 修复

- **macOS 桌面端文件/文件夹选择面板与内置浏览器 Safari UA**：在主工作区与右侧内置浏览器的 `WKUIDelegate` 实现 `runOpenPanelWithParameters:`，修复「上传」「文件夹」点击无反应的问题；通过 `WKWebViewConfiguration.applicationNameForUserAgent` 附加本机 Safari 版本标识，修复 Bilibili 提示内置浏览器版本过低的问题。
- **工作台与 macOS 桌面端细节打磨与对齐**：实现 macOS 窗口标题真正几何居中；任务批次默认折叠，将选择图标移至「任务」表头左槽并固定列宽变量消除切换抖动；「展开/折叠全部」改为纯图标；失败耗时保持中性色；清理 Peek `⋯` 菜单中重复的「复制 Markdown」；更换对照页上下双向滚动同步图标；美化瞬时通知操作按钮并在点击后自动收起；统一配置页「恢复默认配置」卡片样式并修复按钮右对齐与提示条图标居中对齐，精简并统一「Chromium 系 / 内置浏览器 / 导入 Cookie」文案，恢复侧边栏 GitHub 旁 commit 号（本地未提交或无 commit 信息时显示 `dev`），统一 `MM-DD HH:mm` 时间格式。

## [2.10.0] - 2026-12-23

工作台文档内搜索（`Cmd+F` / `Ctrl+F`）与 macOS 原生查找菜单集成、跨平台本机浏览器权限诊断，以及 Gemini 回答末尾追问清洗。

### 新增

- **工作台文档内搜索（`Cmd+F` / `Ctrl+F`）**：预览（渲染、源码、对比）与对照（渲染、源码）视图新增悬浮查找栏，支持实时匹配计数、区分大小写（`Aa`）、`Enter`/`⇧Enter` 与 `⌘G`/`Ctrl+G` 循环跳转、跨内联节点与精确 Unicode 大小写偏移匹配、CSS Custom Highlight API 零改写高亮（Preact 源码/对比声明式回退、PDF 导出自动剥离）、对照原件 iframe 快捷键转发，以及 macOS 原生「编辑 → 查找… / 查找下一个 / 查找上一个」菜单集成。
- **macOS 完全磁盘访问快捷入口（`POST /api/settings/browser/open-full-disk-access`）**：新增本机回环管理员接口及 `BrowserStatus` 可选诊断字段（`attach_permission_blocked`、`attach_port_open`、`can_open_full_disk_access`），精准识别 `DevToolsActivePort` 读取权限受阻。

### 修复

- **本机浏览器复用与 macOS「App 管理」权限诊断**：在 `always` 与 `fallback` 模式下均区分 `PermissionDenied` 与文件缺失，按平台给出准确指引（macOS 完全磁盘访问权限 / Linux 与 Windows 文件系统权限），新增工作台三语报错映射（`errLiveBrowserPermission`）、防并发覆盖的浏览器状态刷新，并在权限提示中说明版本更新后若开关仍显示开启需先关闭再重新开启。
- **Gemini 追问建议过滤清洗**：将追问建议卡片探测严格限定在单个 `model-response` 轮次内，准确过滤追问卡片、末尾冒号追问引导语及相邻分割线，同时保留加粗标签、技术性结语问句与正常正文。
- **设置界面优化**：移除「设置 → 模型」底部多余的配置来源路径脚标，并在书签小工具说明中明确新标签页与 `chrome://` 等内置页会被浏览器屏蔽脚本。

## [2.9.0] - 2026-12-23

持久化短访问码与认证限流、作用域书签剪藏收件箱、静默 macOS App 管理检测、AI 对话与调研报告混合提取，以及全保真网页对照与同步滚动。

### 新增

- **持久化短访问码与认证限流**：首次生成的 8 位短访问码（`XXXX-XXXX`）持久化保存在 `~/.markitai/serve/admin-token`（`0600`，可用 `MARKITAI_SERVE_TOKEN` 覆盖），新增按来源与全局总量限流（`429 auth_rate_limited`）、先落盘后切换轮换、校验后浏览器持久化、单标签页退出隔离及同源轮换同步。
- **作用域书签剪藏收件箱（`/api/clips/*`、`/clip`）**：独立本机回环 `X-Markitai-Clip-Key`（`~/.markitai/serve/clip-key`）支持外部浏览器将最大 50 MiB 渲染页直传桌面端或已登录工作台，通过仅推 ID 的 SSE 与原子单收件人认领暂存草稿，不打断未保存的设置编辑。
- **静默 macOS「App 管理」权限与宿主检测**：`GET /api/settings/browser` 不触发系统弹窗即返回 `app_management_status`（`granted`/`denied`/`unknown`/`not_applicable`）与归属 `.app` 宿主，切回窗口时自动复检。

### 变更

- **AI 对话与调研报告混合提取**：ChatGPT、Claude、Gemini、Grok 阅读器分离围栏式用户提问、主对话回复与侧栏深度调研报告 / Canvas / Artifact（写入 `report_count` 元数据），统一规范标题层级、过滤工作流与界面噪音并保留 ZWJ 表情及引用标注。
- **工作台配置与对照体验**：精简本机浏览器路径选择，单文档 LLM 费用上限保持 `$1` 步进并改用底部通知提示，新增对照视图可拖拽分栏，并为上传的本地 HTML 启用全保真沙箱预览（自动移除 `<meta refresh>` 重定向及已渲染页面的 `<noscript>` 拦截提示）。

### 修复

- **对照同步、HTML 地址与 CJK 加粗**：为对照视图引入缓存的最近滚动容器归属与多栏同步（未匹配标签页不误重置滚动），修复 `pre-wrap` 段落拆分与非法嵌套 `<p>`；保留本地 HTML 相对图片路径同时按 `<base href>` / canonical / `saved from url` 还原链接，收紧 X 时间线状态 ID 匹配，并避免 CJK 加粗误伤链接、标签与公式。
- **鉴权、剪藏收件箱与桌面桥接加固**：修复跨账户退出串号与 CLI/桌面端私密文件初始化竞态，增加剪藏收件箱 `128 MiB`/8 条上限与定时 TTL 清理，统一三端桌面 `window.__mwPost` 聚焦桥接（含 Windows `FlashWindowEx` 回退），并加固 Windows Sidecar 退出线程同步。

## [2.8.0] - 2026-12-22

新增本机已登录浏览器 CDP 附着、桌面端捕获窗口与书签小工具、批次命名与重命名、全格式可见字数 `word_count`，以及 HTML/PDF 提速与全仓安全加固。

### 新增

- **本机已登录浏览器实时附着（`--attach` / `fetch.playwright.attach`）**：支持 `off` / `fallback` / `always` 只读复用本地已登录的 Chromium 浏览器（在 `markitai serve` 热生效），不落盘 Cookie、不关闭浏览器，对用户令牌强制禁用。
- **浏览器引擎配置（`fetch.playwright.executable_path`）**：支持显式指定浏览器路径（含 macOS `.app` 包），在「设置 → 配置」一键安装内置 Chrome Headless Shell，并在缺少浏览器报错时直达配置入口。
- **桌面端捕获窗口与零安装书签小工具**：macOS 桌面端遇到登录墙、验证码或 Cloudflare 时可在内置持久化窗口打开并提取；Safari、Firefox 等任意浏览器可使用设置中的书签小工具提取页面。
- **批次命名与原地重命名（`PATCH /api/jobs/{job_id}`）**：提交多文件/多 URL 时可预设批次名，支持列表行（`F2`）与弹窗标题原地重命名、按批次名筛选，以及一键展开/折叠全部批次。
- **macOS 终端系统语言兜底**：未设置 `MARKITAI_LANG` 且 POSIX locale 为空或中立时，自动读取 macOS 系统首选语言。

### 变更

- **全格式统一的可见字数 `word_count`**：本地文件 frontmatter 现同步写入 `word_count`；统计改为基于最终 Markdown 可见文本（排除链接/图片地址、HTML 标签、注释与代码块语言标记，正确处理缩略词、连字符词、分组数字与 CJK 扩展区 C–I）。
- **工作台配置页分区**：将历史保留、更新检查、远端抓取、LLM 失败/费用上限、PDF 清洗与浏览器引擎拆分为热生效的「通用」区，原始 `config.json` 编辑器默认折叠。
- **macOS 浏览器发现与手动重启更新**：自动发现跳过 macOS `.app` 包以避免系统「App 管理」拦截弹窗；桌面端更新在后台校验预备，待用户点击「立即重启」后再原子替换重启。
- **网页提取与转换提速**：新增 IETF `rfcmarkup` 阅读器、SIMD 无损 HTML 预过滤，优化 Wikimedia/GitHub/YouTube/Discourse/V2EX 站点路径、PNG/JPEG 零解码校验与 PDF 并行清洗；工作台构建迁移至 Bun 1.5。

### 修复

- **工作台对照、预览与脚注**：自动展开命中 Markdown 正文的 `<details>` 折叠块；对照视图支持网页/PDF/截图双向锚点同步滚动；修复 Safari 切换视图回顶；按需捕获预览不再污染 `Files` 列表与 `.zip`；新增 GFM 脚注跳转与返回链接；中/英/日本地化反爬与验证码报错提示。
- **多站点 HTML 提取质量**：保留法律/规范分组标题与维基嵌套注释，以通用尾部噪音检测替代站点硬编码，并改进 Discourse、GitHub PR/Issue/Release、Mastodon、Bluesky、NYTimes、Wikipedia、Medium、博客园、36氪、B 站、LWN、Dev.to、Hacker News 与 BBC 的正文提取。
- **全代码库安全与可靠性加固**：加固各格式/SVG/PDF 解析边界、项目级配置剥离（`prompts`、`remote_consent`、`allow_symlinks`）、`Cache-Control` 缓存策略、回环代理头信任边界、任务/更新/SQLite 伴随文件并发安全、macOS Vision 崩溃隔离、`RENAME_SWAP` 原子更新、桌面环境变量脱敏、Python 配置脱敏与安装脚本回滚校验。

## [2.7.0] - 2026-12-21

新增 YouTube/B 站视频字幕与章节、15+ 站点 Defuddle 对齐提取、可播放 X 视频捕获、历史保留期配置与工作台弹窗改版。

### 新增

- **YouTube 与 B 站视频字幕**：抓取同源字幕与章节，生成带可点击时间戳（`**[M:SS](…)**`）的结构化文字稿。
- **多站点提取器与 Defuddle 对齐清洗**：新增 GitHub Release/PR、Reddit（含同源回退）、Discourse、LWN、AI 对话分享（ChatGPT、Claude、Gemini、Grok 及编号来源）、Medium、Substack、NYTimes、Wikipedia、LeetCode、C2 Wiki、Bluesky、Mastodon、Threads 与 LinkedIn 阅读器，并完善噪音、弹窗、首字下沉、视频嵌入与 JSON-LD 兜底处理。
- **可播放 X（Twitter）视频**：通过 CDP GraphQL 捕获直链 MP4，并支持在遵循远端授权策略下由公共镜像补齐视频地址。
- **历史保留时长配置（`history.retention_days`）**：支持 `1`–`3650` 天（默认 `7`）或 `null`（永久保留），在「设置 → 配置」保存即热生效。
- **工作台弹窗导航改版**：将「文件」提升为与「预览」「对照」「详情」并列的顶层视图，并在预览/对照工具栏新增「复制 Markdown」按钮。

### 变更

- **项目许可证**：由 `MIT` 变更为 `MITNC-1.0`（`LicenseRef-MITNC-1.0`）。

### 修复

- 修复 WebKit / Safari 下 KPI 卡片中耗时数值意外折行的问题。

## [2.6.0] - 2026-12-20

工作台 UI/UX 与深色模式重构、Apple Silicon Metal OCR 加速、PDF 并排子图与内链、转换提速及文档统一。

### 变更

- **工作台 UI/UX 与 macOS 14.0 基线**：统一亮/暗色层级、焦点环、确认弹窗、批量摘要面板、移动端设置目录、自适应表格换行开关与可执行的 POSIX 批量命令；macOS 最低版本提升至 14.0，支持透明标题栏与原生桌面交互细节。
- **Apple Silicon Metal OCR**：默认 PaddleOCR 引擎在 Apple Silicon 上启用 Metal 加速并支持自动回退 CPU（可设 `MARKITAI_OCR_DEVICE=cpu` 强制 CPU）。
- **PDF 并排子图与内部链接**：支持按各自图注拆分并排矢量图表，并将 PDF `/GoTo` 链接转换为可跳转的 `#pdf-…` 锚点。
- **提取提速与缓存统计**：并行化 PDF 文本提取，减少 XML/PDF/图片重复处理，复用五家订阅 CLI 适配逻辑，并在 `cache stats --json` 中纳入 `conversion_cache`。
- **文档体系合并**：仓库指南与官网文档统一归入 `docs/`（离线 CLI 包改带 `docs/getting-started.md`）。

### 修复

- **PDF、Office、HTML 与邮件还原度**：修复双栏阅读顺序、封面/章节标题、中文排版间隙与跨页拼接、连字、Word 表单控件、RTF 编码、Numbers 数值精度、行内代码链接、隐藏文字对比度校验及邮件附件隔离。
- **工作台与桌面端**：修复批量删除失败计数与勾选保留、Linux/Windows PDF 缩放快捷键冲突、选项弹窗状态残留、本地缓存初始化报错及 Windows ARM UTF-8 元数据解码问题。

## [2.5.1] - 2026-12-16

加固桌面端 Sidecar 握手安全、隔离 Windows MSI 安装目录并修复安装与发版脚本边界问题。

### 修复

- **桌面端 Sidecar 鉴权与进程隔离**：受控模式通过继承就绪管道与挑战-响应证明校验端口与令牌后再传输 Bearer Token，收紧句柄继承并从子进程环境剥离服务令牌。
- **Windows MSI 目录隔离与旧版 NSIS 迁移**：默认安装至 `%LOCALAPPDATA%\Programs\Markitai Desktop`（避免与 CLI 目录冲突），升级保留自定义 `INSTALLFOLDER`，改为原生 MSI 事务清理旧版 NSIS 残留。
- **安装脚本与 PDF 捕获**：修复 `setup.sh` 下 curl 4xx 退出码 0 及 wget 降级跳转问题，`prepare-version` 支持失败回滚，PDF 提取失败时零拷贝保留原文件供对照查看。

## [2.5.0] - 2026-12-11

推出纯 C11/Win32/WebView2 原生 Windows 桌面端与 WiX v5 MSI 安装包，支持 PDF URL 对照查看并大幅提升 PDF/Office/MSG 转换质量。

### 变更

- **原生 Windows 桌面壳与 MSI 安装包**：以纯 C11/Win32/WebView2 替代 Go + NSIS 包装器，提供多语言（`en-US` / `zh-CN` / `ja-JP`）WiX v5 MSI 安装包（`markitai-<ver>-amd64.msi`）。

### 修复

- **PDF URL 对照与同步**：`application/pdf` 网页链接可直接打开交互式 PDF 对照视图，新增单元格级表格匹配、大纲联动及按需捕获去重。
- **PDF 提取质量**：改进 Form XObject 与横线表、跨页表格合并、TeX 数学符号与 CFF/Type1C 编码恢复、窄双栏/`wrapfigure` 拆分、表格竖线转义、斜体/上下标嵌套及全文断词拼接。
- **Office、MSG 与 RTF**：`.msg` 优先还原 SMTP 地址与 CJK 代码页并解压压缩 RTF/HTML 正文；提取 `.xlsx`/`.xlsb` 文本框、`.ppt` Symbol/Wingdings 符号、`.ods` 批注、`.odt`/`.doc` 嵌入对象与 PPTX 演讲者备注表格/图表；保留 RTF 组中 `\*` 后的正文；明确拒绝 Word/PowerPoint 95 旧格式。
- **桌面端与解析器加固**：修复 Windows 单实例管道权限、COM/退出清理、不中断 CLI 的多语言 MSI 升级，以及 ODF/MSG/PDF 解析资源上限。

## [2.4.1] - 2026-12-11

GitHub Release 正式分发三端桌面安装包并支持 macOS 应用内更新，实现 CLI 与桌面端共存、按需 URL 对照与模型批量编辑。

### 新增

- **三端桌面安装包与 macOS 应用内更新**：随 GitHub Release 发布 macOS `.dmg`、Windows 安装包及 Linux `.deb`/`.tar.gz`，macOS 桌面端支持校验 `SHA256SUMS` 后的应用内自动更新。
- **按需 URL 对照捕获（`POST /api/jobs/{job_id}/items/{item_id}/original/capture`）**：对未保留原件的 URL 历史记录按需抓取安全 HTML 快照或截图。
- **模型批量编辑与动态 `reasoning_efforts`**：模型设置页新增批量编辑/删除；按提供商与模型动态展示支持的推理强度（含 Codex `ultra`）。

### 变更

- **CLI 与桌面端共存**：拆分锁与上传状态作用域，`markitai serve` 与桌面端可共享 `MARKITAI_HOME` 并行运行。
- **订阅变体折叠与弹窗交互**：合并 `agy/` 与 `cursor-agent/` 的 effort 后缀变体为模型 + 强度选择器；转换选项改为草稿式「取消 / 应用」。

### 修复

- **学术 PDF 提取**：过滤竖排页边印记（如 arXiv 编号），支持 ICC/校准色彩空间，改进 Form XObject 图表与遮罩光栅图提取。
- **X 多图提取与隐私提示**：恢复新版 X 静态多图提取，稳定 Windows ARM 测试，并收紧远端图片隐私提示至实际使用视觉模型的本地文档。

## [2.4.0] - 2026-12-10

macOS/Linux 原生 C11 桌面端、纯 Rust `qppocr`、本地转换缓存、Cursor/Antigravity 订阅、SOCKS5 代理及 `Markitai` / `markitai-cli` 更名。

### 新增

- **Cursor CLI（`cursor-agent/`）与 Antigravity CLI（`agy/`）**：支持按需模型发现、登录状态检测、本地默认配置读取与无头流式调用。
- **macOS 菜单栏「检查更新…」**：在应用菜单集成多语言更新检查。
- **本地转换缓存与 SQLite 批处理账本**：新增内容寻址的本地转换缓存（遵循 `--no-cache`）与 v3 SQLite WAL 批处理所有权账本。
- **SOCKS5 / SOCKS5H 代理**：在抓取、LLM 接口与系统代理发现中支持 `socks5://` / `socks5h://`，并安全透传 HTTP(S) 代理给订阅 CLI。

### 变更

- **命名调整与移除 `mkai`**：桌面端更名为 `Markitai`（Linux 启动命令 `markitai-desktop`），CLI 压缩包更名为 `markitai-cli-v<ver>-<target>`，不再创建 `mkai` 别名（升级时自动清理旧别名）。
- **动态订阅默认模型与 `reasoning_effort`**：改为按需读取本地 CLI 配置或官方旗舰默认模型，五家订阅提供商统一支持 `reasoning_effort`。
- **CLI 与桌面端减重提速**：以纯 Rust `qppocr` 替代 `tract-onnx`，macOS/Linux 桌面端由 Go 迁至原生 C11/ObjC/GTK，精简 MCP 服务并压缩内置资源。
- **详情检查器与 Toast 改版**：重构详情 KPI 面板与语义化 Toast，并将五家订阅 CLI 文档合并为统一指南。

### 修复

- **X / Twitter 提取**：修复新版 X 静态页面与 1080p 视频提取，并在允许远端时以 `api.vxtwitter.com` 挽救登录墙/年龄限制占位页。
- **模型设置页**：打开页面不再自动探测本地订阅 CLI，并对不支持的协议隐藏 `reasoning_effort`。
- **全仓安全与稳定性审计**：加固 DNS 绑定公网抓取、进程组清理、桌面 IPC/内存安全、更新回滚日志、MCP 帧上限、服务并发/SSE 竞态与 SVG 清洗。

## [2.3.2] - 2026-10-27

修复工作台更新检查的限流状态持久化与代理 403 误判。

### 修复

- 重启或执行 `markitai update` 后继续记住 GitHub API 限流重置时间，不再把代理/镜像的 403 误判为 GitHub 限流。
- 自动更新检查未发现新版本时同样提示「已是最新版本」，且在 `update.check: false` 时仅允许安装手动查到的版本。

## [2.3.1] - 2026-10-27

工作台新增手动检查更新，并修复 TUN 代理下的 URL 抓取。

### 新增

- 工作台侧栏/设置页新增手动检查更新按钮（`↻`）。

### 变更

- `update.check: false` 与 `MARKITAI_NO_UPDATE_CHECK=1` 仅关闭自动检查（手动检查仍可用）；任意终端命令结束后均可提示新版本；重新运行安装脚本会再次询问缺失的可选组件。

### 修复

- 保留 X 评论原始排序（作者自评居前）；修复 Clash、Surge 等 Fake-IP TUN 代理下的 URL 与浏览器抓取，并改进超时代理提示。

## [2.3.0] - 2026-10-26

工作台新增更多服务商区域地址预设、简化文档菜单，并修复上传与自更新问题。

### 新增

- 内置服务商区域与 Coding Plan 地址预设；支持 MiniMax、阿里云百炼与 Z.ai 密钥区域自动识别；新增 Perplexity、Z.ai、Fireworks AI、Helicone 与 Cohere 模型列表加载。

### 变更

- 统一文档操作菜单（下载、复制 Markdown、重新转换…、删除），桌面端服务商筛选改为标签行，扩充中/日文提示，更新安装时跳过已安装的可选组件，统一中文帮助全角冒号。

### 修复

- 修复选文件夹误触发转换、反代上传错误被吞成 502、ReportLab PDF 列表与 X 作者评论归类、Ctrl-C 退出丢失历史，以及更新器磁盘不足、超时回滚、多实例、`sudo` 与 Windows `serve/control` 权限问题。

## [2.2.0] - 2026-10-26

新增 `markitai update`、每日新版本提示与本地工作台一键自更新。

### 新增

- 新增 `markitai update` 原地更新安装脚本版本（支持提示重启 `markitai serve`），每日提示新版本（可用 `update.check: false` 或 `MARKITAI_NO_UPDATE_CHECK=1` 关闭），并支持在本地工作台直接更新。

### 修复

- 降级时拒绝误读或覆盖新版本写入的数据；访问令牌文件不可读时不再清空用户保存的模型。

## [2.1.0] - 2026-10-25

新增 Kimi Code 提供商、工作台多项交互改进及 2.0.0 问题修复。

### 新增

- 新增 **Kimi Code** 提供商（`kimi_code/<model>`），任务详情展示对应 CLI 命令，列表支持全选，侧栏支持 `Ctrl`/`⌘`+`B` 折叠。

### 变更

- `markitai serve` 启动信息跟随终端语言，转换选项移入弹窗，文档链接指向 `markitai.dev`。

### 修复

- 恢复有损 WebP 输出、中文终端语言识别、Kimi 国内区密钥、PDF 表格换行、文件名/历史/报错中的 URL 凭据脱敏、Windows Path 注册表类型保留，以及小模型丢标记时的重复计费。

## [2.0.0] - 2026-10-24

Rust 重写的首个正式版，取代 Python 版 Markitai 1.2.0；单一原生程序运行，不再依赖 Python、Node.js 或 Go 运行时。

#### 安装或升级

- **macOS / Linux**：`curl -fsSL https://markitai.dev/setup.sh | sh`
- **Windows（PowerShell）**：`powershell -ExecutionPolicy ByPass -c "irm https://markitai.dev/setup.ps1 | iex"`
- **Python（`3.10+`）**：`uv tool upgrade markitai` 或 `pip install -U markitai`（提供 macOS arm64/x64、Linux glibc 2.28+ x64/arm64、Windows x64/arm64 六平台 abi3 wheel）。
- 原有 `~/.markitai` 配置、`.env`、缓存与历史均直接保留并兼容；迁移细节见[兼容说明](https://github.com/Ynewtime/markitai/blob/v2.0.0/docs/compatibility.md#coming-from-python-markitai-12)。

### 新增

- **统一原生核心**：同一核心驱动独立 CLI、内置 `markitai serve` 三语工作台、stdio MCP 服务（`markitai mcp` / `markitai-mcp`）以及 Python、Node.js、Go 进程内绑定。
- **全新工作台**：支持原文与 Markdown 左右**对照**（含 PDF 大纲/缩放、HTML 快照与截图区块联动）、基础/LLM **差异**、KaTeX 公式、Mermaid 图表、内联 SVG、批量删除/重转、分级用户访问令牌与个人/共享模型，以及凭据脱敏的在线配置编辑。
- **格式与媒体**：原生支持 RST、Org、TeX、Outlook `.msg` 与 Apple Numbers；全平台内置 HEIC/HEIF 与 AVIF 解码；进程内 PDF 渲染（`hayro` / CoreGraphics）与可选 LibreOffice 渲染。
- **PDF 与本地 OCR**：PDF 文本层乱码/字形校验与逐页来源（`page_sources`）、隐藏文字清洗（`security.pdf_sanitize`），并以便携 PaddleOCR 作为默认本地 OCR（`markitai doctor --fix` 安装模型，macOS Vision 改为按需启用）。
- **输出与模型路由**：版本化 JSON 输出（`-f json`）、`--text-only` 纯文本模式、95+ 模型路由（含免 SDK 的 AWS Bedrock 与 Vertex AI）、OpenAI 与 Anthropic `--llm-batch`（兼容收取 1.2 遗留批次）、图片分析结果缓存，以及附带 `SHA256SUMS` 与构建溯源签名的发布包。

### 变更

- **相较 1.2 的破坏性变更**：页码/幻灯片标记默认关闭（`--page-markers` 开启）；`markitai serve` 本机访问同样要求 Bearer 令牌；远端抓取回退改为按需启用（`fetch.remote_consent: always` 恢复 1.2 行为）；参数错误退出码为 `2`，`✓ Wrote …` 输出至 stderr；批处理专属参数不再接受单文件；提取图片改按内容哈希命名；目录批处理默认跳过符号链接（`output.allow_symlinks: true` 跟随）；ChatGPT 订阅改走官方 Codex CLI（`markitai auth chatgpt login`）。

### 移除

- 移除 `markitai doctor --timings` / `--suggest-extras`、`MARKITAI_PDF_WORKERS`、`MARKITAI_STATIC_HTTP`、终端内联图片（`image.stdout_fetch_external`）、Microsoft Office 页面渲染（`office.macos_fallback`，改用 LibreOffice）及 LiteLLM 设备码 ChatGPT 登录。旧版 `batch.heavy_task_limit` 与 Python extras（如 `markitai[all]`）保留为空操作兼容。

### 已知问题

- macOS 15 按需启用 Vision OCR 时日语可能被误判为中文（需设 `ocr.lang: ja`）；质量低于 100 的有损 WebP 暂回退为 JPEG（已在 2.1.0 修复）；发布包未代码签名（请通过 `SHA256SUMS` / `gh attestation verify` 校验）。

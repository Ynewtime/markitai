# 更新日志

本项目的所有重要变更都会记录在此文件中。

格式基于 [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)，
版本号遵循[语义化版本](https://semver.org/spec/v2.0.0.html)规范。

## [1.2.0] - 2026-09-28

### 新增

- **`llm.on_failure`**：LLM 增强失败时默认保留基础 `.md` 并提示原因；设为 `"fail"` 则直接失败。
- **全入口可执行警告**：在 stderr、`--json`、网页工作台、Python API 与 MCP 中统一报告扫描页、隐藏文字及 OCR/截图/幻灯片/LLM 失败。
- **批处理与缓存增强**：`.urls` 列表支持 `--resume`、Ctrl-C 保存进度、`--json` 输出 `--llm-batch` 交接信息、新增 `cache.fetch_ttl_seconds`（默认 24 小时）、`markitai.enable_worker_processes()` 与公开 API 异常类。

### 变更

- **PDF、LLM 与工作台提速**：PDF 改为多进程并行提取（最高快 4 倍），LLM 批处理与长文档分块增强并行，网页任务上限由 50 提升至 1,000。
- **OCR、权限与命名**：OCR 按阅读顺序输出（需 RapidOCR `>=3.9`），新文件遵循 umask（`0644`），子命令支持 `-c`/`--config-json`，提取图片按输出文件名隔离，网页提取同步至 Defuddle 0.19.4。

### 修复

- 修复批处理误扫自身产物与续传覆盖、LLM 占位符丢失与拒答缓存、`--llm-batch` 收取与 Anthropic 图片、网页编码解码与重定向链接、截图超时、多帧 TIFF、工作台 Ctrl-C/重试/并发删除竞态及 MCP 错误返回。

## [1.1.0] - 2026-09-14

- **整体提速约 6 倍**：大幅削减启动与重复解析开销（URL 快 5.8 倍、Office/PDF 快 5.6 倍、批处理快 6.6 倍），输出质量不变。
- **代理、X 与域名配置**：修复 Clash 等 Fake-IP 代理下的公网判定、允许远端时免浏览器抓取 X 帖子、域名配置按字段局部覆盖，以及按用户去重的远端/VLM 提示。

## [1.0.1] - 2026-09-10

### 新增

- 新增 `--json` 结构化结果、`--no-remote-fetch`、`--log-level` 及 MCP 输出配置文件与并发上限。

### 变更

- `markitai serve` 登录地址改用 `#token=`，`config` 命令默认脱敏密钥（`--show-secrets` 可查看），精简网页工作台并移除 Tailwind，CLI 进度移至 stderr。

### 修复

- 修复 MCP 输出同名覆盖、陈旧 LLM 产物、重试/重启状态与并发 ZIP 下载、匿名远端抓取的公网地址固定、批处理产物/配置保留及退出码一致性。

## [1.0.0] - 2026-09-09

### 新增

- **Python 库与 MCP 服务**：新增 `markitai.convert` / `aconvert`（返回 `ConversionOutput`）、内置 stdio MCP 服务（`markitai mcp` / `markitai-mcp`）并上线 MCP Registry。
- **输出配置与 `--llm-batch`**：新增 `--profile rag|obsidian|okf`（CLI 与网页工作台），以及半价 OpenAI/Anthropic `--llm-batch`（覆盖图片分析与页面截图）。
- **成本与视觉熔断**：新增 `llm.max_requests_per_document`、`llm.max_vision_pages_per_document`、`llm.max_cost_per_document_usd`、显式 VLM-OCR 命名与禁用开关（`MARKITAI_NO_VLM_OCR=1`）、长图分片截图、LaTeX 公式提示词与 `--record-history`。
- **更多原生格式与工具**：基础包原生支持 `.tsv`、`.xml`、`.rst`、`.org`、`.tex`、`.odt`、`.ods` 与 `.rtf`，新增 `markitai[legacy]` 转换 `.doc`/`.ppt`、Substack 提取、Linux 桌面代理发现、完整布尔反向参数、`/llms.txt` 与 `NOTICE` 许可证审查。

### 变更

- **安装包瘦身与架构统一**：将 RapidOCR 移入 `markitai[ocr]` 并移除 OpenCV（安装包减少 155 MB）；统一 LLM 路由（`MarkitaiRouter`）、URL 流水线与提供商表；修复提示词缓存前缀；按需惰性加载转换器；升级 `pymupdf4llm>=1.28.2` 与 Defuddle 0.19.3；`--no-pure` 优先级高于 `MARKITAI_PURE`。

### 移除

- 移除 Windows/macOS Office 自动化、`kreuzberg` extra/后端、旧抓取别名参数（`--playwright`、`--defuddle`、`--static`、`--jina`、`--cloudflare`、`--kreuzberg`，改用 `-s`/`-b`）、废弃页面提示词键及 FFmpeg 检查。

### 修复

- 修复 OpenAI 默认模型过期、Azure `api_version`、`--ocr` 分页标记、失败路径输出配置、无配置文件的 `--llm`、`--resume` 状态写入、推理模型批处理、路由回退、Claude 与截断响应计费、按提示词分键的缓存、CMYK JPEG、`screenshot.viewport_*`、`NO_PROXY`、移动端选项分组与 wheel 内置 `LICENSE`/`NOTICE`。

### 安全

- `markitai serve` 启用访问令牌鉴权，`--host 0.0.0.0` 拦截内网与云元数据 SSRF 并给出局域网风险警告，X 增强遵守 `fetch.remote_consent=ask`。

## [0.23.0] - 2026-07-18

### 新增

- **网页预览导出 PDF**：将渲染后的 Markdown 导出为带页眉/页脚与跨页重复表头的 A4 PDF。

### 变更

- 网页工作台适配手机与窄窗布局（`<=780px`），并将批量下载按钮移至转换选项旁。

### 修复

- 本地服务拦截跨源与 DNS 重绑定请求（支持 `--allowed-host`），修复原地重试、跨批次 OCR 阈值污染、含空格/中文图片 alt 匹配、X 引用截断、API 地址编辑及历史压缩包清理。

## [0.22.0] - 2026-07-14

### 新增

- **`markitai serve` 本地网页工作台**：支持上传文件/目录、提交 URL、配置并测试模型、单条重试、对照 Base/LLM 结果、复制 CLI 命令与 7 天历史记录。

### 修复

- 修复文件名含空格或括号的 PDF 嵌入图片分析，以及 Windows 网页下载嵌套路径分隔符问题。

## [0.21.1] - 2026-07-12

### 修复

- 排除仅提供 Linux wheel 的 `litellm 1.92.0`，避免 macOS/Windows 安装时触发源码编译失败。

## [0.21.0] - 2026-07-12

### 变更

- `.xls` 改用纯 Python（`xlrd`）转换，持久 LLM 缓存按模型池隔离，结构化 LLM 调用接入完整重试循环，`.urls` 批处理支持视觉增强，并重构抓取/LLM/CLI 模块。

### 移除

- 暂移除 Python 3.14 支持（限定 `>=3.11,<3.14`）及 Excel COM/AppleScript 自动化。

### 修复

- 修复跨会话 LLM 缓存永远未命中的问题、macOS Word/PowerPoint AppleScript 绑定与更新后首启恢复、截断输出污染缓存、`-I` 配置报错、`defuddle` 代理重建、`weight: 0` 缓存作用域及 Copilot JSONC 登录状态解析。

## [0.20.0] - 2026-07-10

### 新增

- 缺少 LibreOffice 时支持 macOS 可选调用 Microsoft Office 转换旧版文档与导出 PPTX 幻灯片（`office.macos_fallback`）。

### 变更

- 公网 URL 自动启用远端回退（私网与含凭据 URL 保持本地），`doctor` 改为校验真实可用性，`markitai init` 默认保留现有配置，官网首选 `setup.sh`/`setup.ps1` 安装。

### 修复

- 统一 `--quiet` 静默输出、无 OCR/LLM 时图片转换返回失败、重跑安装脚本保留意图、首页浅色模式命令区对比度及按平台限定的 ONNX Runtime 约束。

### 安全

- `config list` 默认脱敏密钥，日志/诊断/输出名剥离 URL 凭据，隔离 macOS Office 临时副本，无终端安装默认不装可选组件（除非设 `MARKITAI_INSTALL_OPTIONAL=1`）。

## [0.19.0] - 2026-07-10

### 新增

- 单文件、URL 与 stdout 转换新增多阶段实时进度清单（`StageList`）。

### 变更

- 公网 URL 的 `fetch.remote_consent` 默认由 `ask` 改为 `always`（含凭据 URL 视为私有），并改进交互式确认提示。

### 修复

- 修复 CLI 批处理 `--resume` 失效、输出命名回退为追加后缀（`sample.pdf.md`）、上线 `setup.ps1`、消除提示词 `REMINDER` 泄漏、修复 URL/批处理图片 alt 与裸 JSON、保护社交帖子引用与中文排版、ChatGPT 传输错误支持重试，并在 LLM 降级时标记 `llm_enhanced: false`。

### 移除

- 移除旧版 `ProgressReporter` / `OutputManager` 接口并精简多余传递依赖。

## [0.18.0] - 2026-07-09

### 变更

- 提升网页提取与 Defuddle 的一致性（评测均值 `91.04` → `92.72`）。

## [0.17.0] - 2026-07-08

### 新增

- 支持 `COPILOT_GITHUB_TOKEN` 鉴权与慢阶段耗时显示。

### 变更

- 本地提供商关闭多余的扩展思考输出，并更新默认推荐模型。

### 修复

- Cloudflare 抓取改用 `/content` 端点以复用站点提取器，并减少重复重试日志。

### 移除

- 因 Google 下线 OAuth 流程移除 `gemini-cli/` 提供商。

## [0.16.0] - 2026-07-07

### 新增

- 新增 B 站图文（opus）提取器与反爬/验证码识别（Cloudflare、极验、reCAPTCHA、hCaptcha）。

### 变更

- X/Twitter 恢复 DOM 优先提取，不足时回退 FxTwitter/oEmbed。

### 修复

- 修复 X Article 链接匹配、抓取性能与 frontmatter 字数统计。

## [0.15.0] - 2026-07-04

### 新增

- 支持 Python 3.14、分组 `--help`、PDF 乱码/扫描页检测、重复页眉页脚去除、VLM 复读拦截、Defuddle HTML/脚注对齐、统一 `-s/--strategy` 参数、`fetch.remote_consent`、`security.pdf_sanitize`、逐页 OCR 路由、原生 `.eml` 与 `markitai[heif]`。

### 变更

- 禁止混用输入路径与子命令、`-o out.md` 精确写入目标路径、诊断移至 stderr、`image.stdout_persist` 默认开启、报告仅在批处理生成，输出命名改为替换扩展名（已于 0.19.0 撤销）。

### 修复

- 重写 X/Twitter DOM 提取器、`markitai init` 改为合并配置，并修复 30 余项缓存、Playwright 泄漏、LLM 并发重试、图片方向/透明通道、配置校验与符号链接安全问题。

### 安全

- 上游发布签名版后解除 `litellm` 供应链安全钉版（`>=1.83.0`）。

## [0.14.0] - 2026-03-25

- 新增：Steam News 提取器；结构化 MathML 转 LaTeX；LibreOffice 功能性检测
- 修复：PDF 数学公式回退；Steam BBCode XSS 防护；不稳定集成测试
- 安全：`litellm` 钉版至 `<1.82.7`（供应链事件应对）

## [0.13.1] - 2026-03-23

- 新增：配置编辑器改版（模糊搜索、滚动列表、原地刷新）与 66 项 Pydantic 字段说明
- 修复：Esc 键支持、布尔编辑器一致性与 `Literal` 取值保留

## [0.12.1] - 2026-03-22

- 新增：stdout 模式终端内联图片（Kitty/iTerm2）与中文使用指南
- 修复：静默/stdout 模式 LLM 报错可见性、Kitty 图片格式与 `init` 重复条目

## [0.12.0] - 2026-03-20

- 新增：原生 HTML 提取流水线（`webextract`），支持 GitHub Discussions、X 讨论串与 YouTube；新增 `--static` 与 `--kreuzberg`
- 变更：HTML 文件默认改走 `webextract`
- 修复：URL stdout 回退、共享缓存线程安全与配置原子写入

## [0.11.2] - 2026-03-14

- 修复：Windows 内存检测、延迟创建 `~/.markitai/`，以及输出/日志目录默认 `None`

## [0.11.1] - 2026-03-14

- 新增：交互式向导支持 pure 模式
- 修复：`--pure` 误触发视觉/截图路径与过严的短内容阈值

## [0.11.0] - 2026-03-13

- 新增：`--pure` 透明直通模式与 `--keep-base` 参数
- 修复：URL 流程统一遵循 `--pure`/`--llm`/`--keep-base`

## [0.10.0] - 2026-03-12

- 新增：无配置文件时自动从环境变量与已登录 CLI 检测模型提供商
- 变更：`-v` 改为 `--verbose`，`-V` 为 `--version`；延迟导入缩短冷启动（约 5 s → 0.3 s）
- 修复：图片 alt 语言跟随文档语言

## [0.9.2] - 2026-03-11

- 修复：Copilot/Claude 登录继承 stdio 及更清晰的错误提示

## [0.9.1] - 2026-03-09

- 新增：`markitai doctor --suggest-extras`
- 修复：安装脚本登录守卫/extras 解析与 Rich 标记转义

## [0.9.0] - 2026-03-09

- 新增：全局/按域名抓取策略优先级、`local_only_patterns` 与 `inherit_no_proxy`
- 修复：LLM 不再误译混合语言页面

## [0.8.1] - 2026-03-06

- 新增：Defuddle 抓取策略与 `--defuddle` 参数
- 变更：默认抓取链优先使用 Defuddle/Jina

## [0.8.0] - 2026-03-06

- 新增：20+ 种文件格式（HTML、CSV、EPUB、MSG、IPYNB、Numbers、TSV、XML、ODS、ODT、SVG、RTF、RST、ORG、TEX、EML）与 GIF/BMP/TIFF 图片
- 修复：Claude Agent SDK 兼容升级、i18n 测试隔离与导入期日志噪音

## [0.7.0] - 2026-03-05

- 新增：ChatGPT（`chatgpt/`）OAuth 设备码提供商、Gemini CLI 提供商（已于 0.17.0 移除）与 `weight: 0` 禁用路由
- 修复：全部模型权重为 0 时路由器除零错误

## [0.6.1] - 2026-03-05

- 修复：Claude Agent SDK 兼容性与环境变量鉴权预检查

## [0.6.0] - 2026-03-04

- 新增：Cloudflare Browser Rendering / Workers AI `toMarkdown`、带域名配置的抓取策略引擎与可插拔静态 HTTP 后端
- 修复：视觉路由器除零错误与死代码清理

## [0.5.2] - 2026-02-07

- 修复：SQLite 连接泄漏、Windows 路径、OAuth 过期误报与 Pyright 警告

## [0.5.1] - 2026-02-07

- 新增：Playwright 自动滚动、DOM 噪音清理与 `python -m markitai`
- 变更：更新默认模型，缓存指纹改用完整内容哈希

## [0.5.0] - 2026-02-06

- 新增：`markitai init` 配置向导、交互模式（`-I`）与 `doctor --fix`
- 变更：延迟加载提速约 3 倍，精简批处理进度展示
- 修复：Windows LibreOffice/FFmpeg 检测与 Playwright 等待卡死

## [0.4.2] - 2026-02-03

- 变更：优化 SPA 页面 Playwright 等待默认值
- 修复：X/Twitter 等待 JS 渲染及缓存目录配置生效

## [0.4.1] - 2026-02-02

- 新增：`markitai doctor`、本地提供商自适应超时与 Claude Agent 提示词缓存

## [0.4.0] - 2026-01-28

- 新增：Claude Agent SDK 与 GitHub Copilot SDK 提供商、HTTP 条件缓存（`ETag`/`Last-Modified`）与 `--quiet`/`-q`
- 变更：重组 `cli/`、`llm/`、`providers/` 模块结构

## [0.3.2] - 2026-01-27

- 新增：中文 README 与安装脚本

## [0.3.1] - 2026-01-27

- 新增：SPA 域名自动学习与 Windows 性能调优
- 修复：提示词泄漏防护与自动代理检测

## [0.3.0] - 2026-01-26

- 新增：直接转换 URL 与 `.urls` 列表、多策略抓取与 SQLite 缓存/截图、`--no-cache-for`、`cache stats -v`、双语 VitePress 文档站、MIT 许可证与 CI/CD

## [0.2.4] - 2026-01-21

- 修复：Office/PPTX 兼容补丁、符号链接安全加固、LLM 空响应重试与 frontmatter 字段顺序

## [0.2.3] - 2026-01-20

- 新增：带 LRU 淘汰的持久化 SQLite LLM 缓存（`cache stats`/`clear`）、视觉感知路由与 PDF/图片并行处理

## [0.2.2] - 2026-01-20

- 新增：集中管理 `constants.py` 并扩充单元测试覆盖

## [0.2.1] - 2026-01-20

- 新增：按文件统计 LLM 用量/成本、类型化用量/资产模型与跨平台 Office 检测
- 变更：冲突重命名改为 `.v2.md` 自然顺序

## [0.2.0] - 2026-01-19

- 新增：Monorepo 重写（`uv` 工作区、LiteLLM 路由、JSON Schema 配置校验）
- 破坏性变更：全新配置与 CLI 语法；要求 Python 3.13+；移除旧版 `src/markitai/`

## [0.1.6] - 2026-01-14

- 修复：模型路由缺陷与文档准确性

## [0.1.5] - 2026-01-13

- 变更：提示词管理与清洗模块重构

## [0.1.4] - 2026-01-13

- 修复：LLM JSON 解析边界与日志格式

## [0.1.3] - 2026-01-12

- 变更：采用 `src` 目录布局并新增 CI 工作流

## [0.1.2] - 2026-01-12

- 新增：网络重试/超时健壮性与 AI 助手指南（`CLAUDE.md`、`AGENTS.md`）

## [0.1.1] - 2026-01-11

- 变更：重构为服务层架构

## [0.1.0] - 2026-01-10

- 新增：基于能力的模型路由、提供商惰性初始化、超时并发回退、`--fast` 模式与按模型统计

## [0.0.1] - 2026-01-08

- 新增：首次发布，含 CLI（`convert`/`batch`/`config`/`provider`）、Office/PDF/HTML 转换、5 家 LLM 提供商、图片处理与可续传批处理

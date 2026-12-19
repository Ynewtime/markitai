# 代码签名策略（Code signing policy）

Markitai 当前的发布产物与桌面安装包未进行 Windows Authenticode 或 Apple Developer ID 代码签名，也未经 Apple 公证（macOS 桌面应用包仅使用 `codesign -s -` 进行本地 ad hoc 签名）。运行前请先核对 `SHA256SUMS` 与 [GitHub 构建溯源证明（Build Provenance Attestations）](https://github.com/Ynewtime/markitai/attestations)。

## 范围与构建溯源

- 官方 Windows 发布产物（`markitai-<version>-amd64.msi` 及 Windows CLI 压缩包 `markitai-cli-v<version>-*-pc-windows-msvc.zip`）以及 macOS、Linux 安装包/压缩包，全部在 GitHub 官方托管的 Actions runner 上从 [Ynewtime/markitai](https://github.com/Ynewtime/markitai) `main` 分支的发布 tag 自动构建；Windows 二进制文件包含一致的 PE 版本元数据（`ProductName = Markitai`，`ProductVersion = <version>`）。
- 每次发布同时提供 `SHA256SUMS` 校验文件与 [GitHub 构建溯源证明（Build Provenance Attestations）](https://github.com/Ynewtime/markitai/attestations)。
- 由于当前各平台发布构建尚未进行代码签名/公证，运行前请先核对 `SHA256SUMS`（macOS Gatekeeper 与 Windows SmartScreen 的处理说明见[快速开始](./getting-started.md#platform-notes)和[桌面应用文档](../desktop-web.md#unsigned-builds)）。

## 团队角色与成员

所有项目维护者均在 GitHub 上强制启用双因素认证（MFA）。

- **提交者与审阅者（Committers and reviewers）：** [Ynewtime](https://github.com/Ynewtime)（仓库维护者；所有外部 Pull Request 合入前均需维护者审阅）
- **发布维护者（Release maintainers）：** [Ynewtime](https://github.com/Ynewtime)（正式版本均从 `main` 分支打 tag 并仅通过 GitHub Actions 发布）

## 隐私策略（Privacy policy）

本程序不会向任何其他网络系统传输信息，除非由用户或安装、操作本程序的人员明确发起请求。

具体说明如下：

- **无遥测与统计：** Markitai 不收集任何使用遥测、访问统计、广告数据或自动崩溃报告。
- **本地转换：** 在不启用 `--llm` 且转换本地文件时，不会就文档内容发起任何网络请求。
- **URL 抓取：** 转换网页链接时仅直接访问用户指定的目标地址；Defuddle、Jina、Cloudflare 等第三方远程抓取服务仅在用户显式配置并同意后才会启用（见[抓取策略](./fetch-policy.md)），并适用相应服务的隐私政策。唯一的默认例外针对被未登录/年龄限制遮罩（`BlurredMediaTombstone`）拦截的公开、无凭据 X/Twitter 帖子链接：`auto` 会附带提示回退到公开 X 镜像（`api.vxtwitter.com`），可通过 `fetch.remote_consent: never`、`--no-remote-fetch`、`MARKITAI_NO_REMOTE_FETCH=1`、`local_only_patterns`/`NO_PROXY`、配置 `fetch.playwright.cookies` 或 `serve` 用户令牌任务关闭。
- **LLM 增强：** 默认关闭（`llm.enabled: false`）；仅在用户主动开启并配置模型提供商 API 或订阅 CLI 后，才会将文档内容发送到用户指定的服务商（见[配置说明](./configuration.md)），并适用该服务商的隐私政策。
- **可选的更新检查：** 交互式终端运行 CLI 以及独立运行的回环 `markitai serve` 服务会在后台请求 `https://github.com/Ynewtime/markitai/releases/latest/download/SHA256SUMS`（成功后每天检查一次；请求失败时按 1 小时起步退避重试，上限 24 小时；CI、管道、`--json`、`-q`、`mcp`、桌面应用托管服务与源码构建会自动跳过）。该请求不发送任何个人数据、文件内容或设备标识，可通过 `markitai config set update.check false` 或 `MARKITAI_NO_UPDATE_CHECK=1` 关闭。手动执行 `markitai update` 或 macOS 菜单 **Check for Updates…** 仅在用户主动触发时访问 GitHub Releases。
- **可选的组件下载：** 仅在用户主动执行 `markitai doctor --fix` 或首次使用本地 `--ocr` 时，按需从 `huggingface.co` / `www.modelscope.cn` 下载开源 Paddle OCR ONNX 模型，或下载 Chrome for Testing 无头浏览器。

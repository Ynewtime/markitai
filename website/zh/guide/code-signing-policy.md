# 代码签名策略（Code signing policy）

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

Windows 发布产物的免费代码签名由 [SignPath.io](https://about.signpath.io/) 提供，代码签名证书由 [SignPath Foundation](https://signpath.org/) 签发。

## 签名范围与构建溯源

- 已签名的 Windows 发布产物（`markitai-setup-<version>-amd64.exe` 及 Windows CLI 压缩包 `markitai-cli-v<version>-*-pc-windows-msvc.zip`）全部在 GitHub 官方托管的 Actions runner 上从 [Ynewtime/markitai](https://github.com/Ynewtime/markitai) `main` 分支的发布 tag 自动构建，并包含一致的 PE 版本元数据（`ProductName = Markitai`，`ProductVersion = <version>`）。
- 每次发布同时提供 `SHA256SUMS` 校验文件与 [GitHub 构建溯源证明（Build Provenance Attestations）](https://github.com/Ynewtime/markitai/attestations)。
- SignPath 签名启用前的历史版本，以及 macOS 与 Linux 安装包/压缩包仍为未签名/未公证构建；运行前请先核对 `SHA256SUMS`（见[快速开始](/zh/guide/getting-started)）。

## 团队角色与成员

所有项目维护者均在 GitHub 与 SignPath 上强制启用双因素认证（MFA）。

- **提交者与审阅者（Committers and reviewers）：** [Ynewtime](https://github.com/Ynewtime)（仓库维护者；所有外部 Pull Request 合入前均需维护者审阅）
- **签名审批者（Approvers）：** [Ynewtime](https://github.com/Ynewtime)（每次发布签名请求均需在 SignPath 后台人工审批）

## 隐私策略（Privacy policy）

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

本程序不会向任何其他网络系统传输信息，除非由用户或安装、操作本程序的人员明确发起请求。

具体说明如下：

- **无遥测与统计：** Markitai 不收集任何使用遥测、访问统计、广告数据或自动崩溃报告。
- **本地转换：** 在不启用 `--llm` 且转换本地文件时，不会就文档内容发起任何网络请求。
- **URL 抓取：** 转换网页链接时仅直接访问用户指定的目标地址；Defuddle、Jina、Cloudflare 等第三方远程抓取服务仅在用户显式配置并同意后才会启用（见[抓取策略](/zh/guide/fetch-policy)），并适用相应服务的隐私政策。
- **LLM 增强：** 默认关闭（`llm.enabled: false`）；仅在用户主动开启并配置模型提供商 API 或订阅 CLI 后，才会将文档内容发送到用户指定的服务商（见[配置说明](/zh/guide/configuration)），并适用该服务商的隐私政策。
- **可选的更新检查：** 交互式终端运行 CLI 时每天最多在后台请求一次 `https://github.com/Ynewtime/markitai/releases/latest/download/SHA256SUMS`（CI、管道、`--json`、`-q`、`mcp` 与源码构建会自动跳过）。该请求不发送任何个人数据、文件内容或设备标识，可通过 `markitai config set update.check false` 或 `MARKITAI_NO_UPDATE_CHECK=1` 关闭。手动执行 `markitai update` 或 macOS 菜单 **Check for Updates…** 仅在用户主动触发时访问 GitHub Releases。
- **可选的组件下载：** 仅在用户主动执行 `markitai doctor --fix` 或首次使用本地 `--ocr` 时，按需从 `huggingface.co` / `www.modelscope.cn` 下载开源 Paddle OCR ONNX 模型，或下载 Chrome for Testing 无头浏览器。

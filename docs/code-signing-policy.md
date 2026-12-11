# Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

## Scope and build provenance

- Signed Windows release binaries (`markitai-setup-<version>-amd64.exe` and Windows CLI archives `markitai-cli-v<version>-*-pc-windows-msvc.zip`) are built exclusively on GitHub-hosted Actions runners from tagged commits on `main` of [`Ynewtime/markitai`](https://github.com/Ynewtime/markitai), with matching PE version metadata (`ProductName = Markitai`, `ProductVersion = <version>`).
- Every release also publishes `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations).
- Releases published prior to SignPath signing activation and macOS/Linux packages are unsigned / non-notarized; verify them with `SHA256SUMS` and provenance attestations before running (see [Markitai desktop](desktop-web.md#unsigned-builds) and [Quick start](quickstart.md#unsigned-builds-on-macos)).

## Team roles and members

All project maintainers enforce multi-factor authentication (MFA) on both GitHub and SignPath.

- **Committers and reviewers:** [Ynewtime](https://github.com/Ynewtime) (repository maintainer; all external pull requests require maintainer review before merge)
- **Approvers:** [Ynewtime](https://github.com/Ynewtime) (every release signing request requires manual approval in SignPath)

## Privacy policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

Specifically:

- **No telemetry:** Markitai collects no usage telemetry, analytics, advertisements, or automatic crash reports.
- **Local conversion:** Converting local documents and images without `--llm` performs no network requests for document content.
- **URL fetching:** Converting a URL fetches the user-requested target URL directly. Third-party remote extraction services (Defuddle, Jina, Cloudflare) are used only when explicitly configured and consented to by the user (`fetch.strategy` / `fetch.remote_consent`), subject to each service's privacy policy.
- **LLM enhancement:** Disabled by default (`llm.enabled: false`). When enabled by the user, document content is sent only to the LLM provider API or subscription CLI configured by the user, subject to that provider's privacy policy.
- **Optional update checks:** Interactive terminal CLI runs may check `https://github.com/Ynewtime/markitai/releases/latest/download/SHA256SUMS` at most once per day in the background (skipped in CI, pipes, `--json`, `-q`, `mcp`, and source builds). This request sends no personal data, file contents, or unique identifiers, and can be disabled with `markitai config set update.check false` or `MARKITAI_NO_UPDATE_CHECK=1`. Manual `markitai update` and macOS **Check for Updates…** contact GitHub Releases only when invoked by the user.
- **Optional component downloads:** Running `markitai doctor --fix` or first-use local `--ocr` downloads open-source Paddle OCR ONNX models (from `huggingface.co` / `www.modelscope.cn`) or Chrome for Testing headless shell when requested.

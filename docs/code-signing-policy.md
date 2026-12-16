# Code signing policy

Markitai release binaries and desktop installers currently carry no Windows Authenticode or Apple Developer ID signature and are not Apple-notarized (macOS desktop bundles are ad hoc signed only with `codesign -s -`). Verify downloads with `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations) before running.

## Scope and build provenance

- Official Windows release packages (`markitai-<version>-amd64.msi` and Windows CLI archives `markitai-cli-v<version>-*-pc-windows-msvc.zip`), as well as macOS and Linux packages, are built exclusively on GitHub-hosted Actions runners from tagged commits on `main` of [`Ynewtime/markitai`](https://github.com/Ynewtime/markitai). Windows binaries carry matching PE version metadata (`ProductName = Markitai`, `ProductVersion = <version>`).
- Every release publishes `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations).
- Because release builds are currently unsigned / non-notarized, see [Markitai desktop](desktop-web.md#unsigned-builds) and [Quick start](quickstart.md#unsigned-builds-on-macos) for macOS Gatekeeper and Windows SmartScreen handling after verifying `SHA256SUMS`.

## Team roles and members

All project maintainers enforce multi-factor authentication (MFA) on GitHub.

- **Committers and reviewers:** [Ynewtime](https://github.com/Ynewtime) (repository maintainer; all external pull requests require maintainer review before merge)
- **Release maintainers:** [Ynewtime](https://github.com/Ynewtime) (official releases are tagged on `main` and published exclusively through GitHub Actions)

## Privacy policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

Specifically:

- **No telemetry:** Markitai collects no usage telemetry, analytics, advertisements, or automatic crash reports.
- **Local conversion:** Converting local documents and images without `--llm` performs no network requests for document content.
- **URL fetching:** Converting a URL fetches the user-requested target URL directly. Third-party remote extraction services (Defuddle, Jina, Cloudflare) are used only when explicitly configured and consented to by the user (`fetch.strategy` / `fetch.remote_consent`), subject to each service's privacy policy.
- **LLM enhancement:** Disabled by default (`llm.enabled: false`). When enabled by the user, document content is sent only to the LLM provider API or subscription CLI configured by the user, subject to that provider's privacy policy.
- **Optional update checks:** Interactive terminal CLI runs and standalone (non-desktop loopback) `markitai serve` instances may check `https://github.com/Ynewtime/markitai/releases/latest/download/SHA256SUMS` in the background (once per day after success; failed checks retry with a 1-hour backoff, capped at 24 hours; skipped in CI, pipes, `--json`, `-q`, `mcp`, the desktop app's supervised server, and source builds). This request sends no personal data, file contents, or unique identifiers, and can be disabled with `markitai config set update.check false` or `MARKITAI_NO_UPDATE_CHECK=1`. Manual `markitai update` and macOS **Check for Updates…** contact GitHub Releases only when invoked by the user.
- **Optional component downloads:** Running `markitai doctor --fix` or first-use local `--ocr` downloads open-source Paddle OCR ONNX models (from `huggingface.co` / `www.modelscope.cn`) or Chrome for Testing headless shell when requested.

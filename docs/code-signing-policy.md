# Code signing policy

Markitai release binaries and desktop installers currently carry no Windows Authenticode or Apple Developer ID signature and are not Apple-notarized (macOS desktop bundles are ad hoc signed only with `codesign -s -`). Verify downloads with `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations) before running.

## Scope and build provenance

- Official Windows release packages (`markitai-<version>-amd64.msi` and Windows CLI archives `markitai-cli-v<version>-*-pc-windows-msvc.zip`), as well as macOS and Linux packages, are built exclusively on GitHub-hosted Actions runners from tagged commits on `main` of [Ynewtime/markitai](https://github.com/Ynewtime/markitai). Windows binaries carry matching PE version metadata (`ProductName = Markitai`, `ProductVersion = <version>`).
- Every release publishes `SHA256SUMS` and [GitHub build provenance attestations](https://github.com/Ynewtime/markitai/attestations).
- Because release builds are currently unsigned / non-notarized, verify downloads against `SHA256SUMS` before running (see [Getting Started](./getting-started.md#platform-notes) and [Markitai desktop](./desktop-web.md#unsigned-builds) for macOS Gatekeeper and Windows SmartScreen handling).

## Team roles and members

All project maintainers enforce multi-factor authentication (MFA) on GitHub.

- **Committers and reviewers:** [Ynewtime](https://github.com/Ynewtime) (repository maintainer; all external pull requests require maintainer review before merge)
- **Release maintainers:** [Ynewtime](https://github.com/Ynewtime) (official releases are tagged on `main` and published exclusively through GitHub Actions)

## Privacy policy

This program will not transfer any information to other networked systems unless specifically requested by the user or the person installing or operating it.

Specifically:

- **No telemetry:** Markitai sends no usage telemetry, analytics, advertisements, or automatic crash reports.
- **Local conversion:** Converting local files without `--llm` makes no network requests for document content.
- **URL fetching:** Converting a URL fetches the requested address directly. Third-party remote extraction services (Defuddle, Jina, Cloudflare) are used only when explicitly configured and consented to by the user (see [Fetch Policy](./fetch-policy.md)), subject to each service's privacy policy. One default exception applies to public, non-credentialed X/Twitter status URLs gated behind an unauthenticated login/age tombstone (`BlurredMediaTombstone`): `auto` may fall back to the public X mirror (`api.vxtwitter.com`) with a notice unless disabled via `fetch.remote_consent: never`, `--no-remote-fetch`, `MARKITAI_NO_REMOTE_FETCH=1`, `local_only_patterns`/`NO_PROXY`, configured `fetch.playwright.cookies`, or user-token `serve` jobs.
- **LLM enhancement:** Disabled by default (`llm.enabled: false`). When enabled by the user, document content is sent only to the LLM provider API or subscription CLI configured by the user (see [Configuration](./configuration.md)), subject to that provider's privacy policy.
- **Optional update checks:** Interactive terminal CLI runs and standalone (non-desktop loopback) `markitai serve` instances check `https://github.com/Ynewtime/markitai/releases/latest/download/SHA256SUMS` in the background (once per day after success; failed checks retry with a 1-hour backoff, capped at 24 hours; skipped in CI, pipes, `--json`, `-q`, `mcp`, the desktop app's supervised server, and source builds). No personal data, files, or unique identifiers are transmitted. Disable automatic checks with `markitai config set update.check false` or `MARKITAI_NO_UPDATE_CHECK=1`. Manual `markitai update` and macOS **Check for Updates…** contact GitHub Releases only when invoked by the user.
- **Optional component downloads:** `markitai doctor --fix` or first-use local `--ocr` downloads open-source Paddle OCR ONNX models (from `huggingface.co` / `www.modelscope.cn`) or Chrome for Testing headless shell when requested.

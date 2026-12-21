//! The Chinese of the doctor's check messages and remedies. The messages are
//! the English JSON values; the terminal shows these in `zh`, and any text
//! this table does not know (a path, an error from a library) stays as it is.

/// Static texts and their Chinese.
const KNOWN: &[(&str, &str)] = &[
    (
        "No native local OCR backend is available on this platform",
        "此平台没有可用的本机 OCR 后端",
    ),
    (
        "Use a supported macOS host or configure a vision model for supported VLM workflows",
        "请使用受支持的 macOS 主机，或为支持的 VLM 流程配置视觉模型",
    ),
    (
        "macOS Vision API is present, but this x86_64 build runs under Rosetta on Apple silicon, where Vision text recognition fails",
        "已有 macOS Vision API，但此 x86_64 版本在 Apple 芯片上通过 Rosetta 运行，Vision 文字识别在这种情况下会失败",
    ),
    (
        "Use the native arm64 build of markitai for local OCR",
        "请使用 markitai 的原生 arm64 版本进行本地 OCR",
    ),
    ("macOS Vision API is available", "macOS Vision API 可用"),
    (
        "Set ocr.lang to a language the portable OCR models read",
        "请把 ocr.lang 设为便携 OCR 模型能识别的语言",
    ),
    (
        "Restore an ordinary owned private models directory/file; doctor --fix refuses unsafe paths before downloading",
        "请恢复为普通的、归你所有的私有模型目录或文件；doctor --fix 在下载前会拒绝不安全的路径",
    ),
    (
        "Replace only the damaged managed model files, after verifying each new size and SHA-256:",
        "只替换已损坏的受管模型文件，并先校验每个新文件的大小和 SHA-256：",
    ),
    (
        "Run markitai doctor --fix to replace only damaged managed model files, after verifying each new size and SHA-256",
        "运行 markitai doctor --fix，只替换已损坏的受管模型文件，并先校验每个新文件的大小和 SHA-256",
    ),
    (
        "Download them now from their official sources (each verified by SHA-256):",
        "现在从各模型的官方来源下载（每个文件都校验 SHA-256）：",
    ),
    (
        "Run markitai doctor --fix to download them now from their official sources (each verified by SHA-256)",
        "运行 markitai doctor --fix，现在从各模型的官方来源下载（每个文件都校验 SHA-256）",
    ),
    (
        "Launch and CDP connection succeeded in a private profile; no remote page was opened",
        "已在私有配置中启动并连上 CDP；没有打开任何远程页面",
    ),
    (
        "Run markitai doctor --fix to install the official headless shell, or set MARKITAI_BROWSER_EXECUTABLE to an installed Chrome/Chromium executable",
        "运行 markitai doctor --fix 安装官方无头浏览器，或把 MARKITAI_BROWSER_EXECUTABLE 设为已安装的 Chrome/Chromium 可执行文件",
    ),
    (
        "Installed browser app found (version check only)",
        "已找到已安装的浏览器应用（只检查了版本）",
    ),
    (
        "Explicitly configured browser app found (version check only; requires macOS App Management permission)",
        "已找到显式配置的浏览器应用（仅检查了版本；需在 macOS「系统设置 → 隐私与安全 → App 管理」中授权）",
    ),
    (
        "MARKITAI_BROWSER_EXECUTABLE is set, so only that path is tried and doctor --fix will not replace it: point it at a working Chrome/Chromium executable, or unset it to use an installed browser or markitai doctor --fix",
        "已设置 MARKITAI_BROWSER_EXECUTABLE，因此只尝试该路径，doctor --fix 也不会替换它：请指向可用的 Chrome/Chromium 可执行文件，或取消设置以使用已安装的浏览器或 markitai doctor --fix",
    ),
    (
        "fetch.playwright.executable_path is set, so only that path is tried and doctor --fix will not replace it: point it at a working Chrome/Chromium executable or macOS .app bundle, or set it to null to use markitai doctor --fix",
        "已设置 fetch.playwright.executable_path，因此只尝试该路径，doctor --fix 也不会替换它：请指向可用的 Chrome/Chromium 可执行文件或 macOS .app 应用，或设为 null 以使用 markitai doctor --fix",
    ),
    (
        "No standalone headless browser installed (macOS .app browsers require explicit configuration and App Management permission)",
        "未安装独立无头浏览器（macOS .app 浏览器需显式配置并在系统设置中授予 App 管理权限）",
    ),
    (
        "Run markitai doctor --fix to install Chrome Headless Shell, or set fetch.playwright.executable_path (or MARKITAI_BROWSER_EXECUTABLE) to a local .app browser and grant App Management permission in macOS System Settings",
        "运行 markitai doctor --fix 安装官方 Chrome Headless Shell，或显式设置 fetch.playwright.executable_path（或 MARKITAI_BROWSER_EXECUTABLE）为本机 .app 浏览器并在 macOS 系统设置中授予 App 管理权限",
    ),
    (
        "Install the official headless shell (recommended on macOS; no App Management permission needed):",
        "安装官方无头浏览器（macOS 推荐，无需 App 管理权限）：",
    ),
    (
        "or set fetch.playwright.executable_path (or MARKITAI_BROWSER_EXECUTABLE) to /Applications/Google Chrome.app and grant App Management permission in macOS System Settings.",
        "或把 fetch.playwright.executable_path（或 MARKITAI_BROWSER_EXECUTABLE）设为 /Applications/Google Chrome.app，并在 macOS「系统设置 → 隐私与安全 → App 管理」中授权。",
    ),
    (
        "Install the official headless shell:",
        "安装官方无头浏览器：",
    ),
    (
        "or set MARKITAI_BROWSER_EXECUTABLE to an installed Chrome/Chromium executable.",
        "或把 MARKITAI_BROWSER_EXECUTABLE 设为已安装的 Chrome/Chromium 可执行文件。",
    ),
    (
        "No installed executable was found",
        "没有找到已安装的可执行文件",
    ),
    (
        "Chromium is installed but slow to start (no headless launch within 90 s, in two tries); a first launch after installing can be that slow while antivirus scans it, so run markitai doctor again",
        "Chromium 已安装但启动缓慢（两次尝试共 90 秒内都没有完成无头启动）；安装后的首次启动可能因杀毒软件扫描而这么慢，请再次运行 markitai doctor",
    ),
    (
        "Run markitai doctor again in a minute",
        "请一分钟后再次运行 markitai doctor",
    ),
    (
        "The installed backend could not complete its bounded startup check",
        "已安装的后端没能完成有时限的启动检查",
    ),
    (
        "Chromium does not start as root with its sandbox on; run markitai as a regular user (in a container, a non-root USER)",
        "Chromium 在开启沙箱时不能以 root 身份启动；请以普通用户运行 markitai（在容器中设置非 root 的 USER）",
    ),
    (
        "Installed, and it answers --version",
        "已安装，且能响应 --version",
    ),
    (
        "Install LibreOffice: winget install --id TheDocumentFoundation.LibreOffice --exact; Office screenshots also require the native PDF page renderer",
        "安装 LibreOffice：winget install --id TheDocumentFoundation.LibreOffice --exact；Office 截图还需要原生 PDF 页面渲染器",
    ),
    (
        "Install LibreOffice: brew install --cask libreoffice; Office screenshots also require the native PDF page renderer",
        "安装 LibreOffice：brew install --cask libreoffice；Office 截图还需要原生 PDF 页面渲染器",
    ),
    (
        "Install LibreOffice using your distribution package manager and put soffice on PATH; Office screenshots also require the native PDF page renderer",
        "用发行版的包管理器安装 LibreOffice，并让 soffice 在 PATH 中；Office 截图还需要原生 PDF 页面渲染器",
    ),
    (
        "Install LibreOffice (Office screenshots also require the native PDF page renderer):",
        "安装 LibreOffice（Office 截图还需要原生 PDF 页面渲染器）：",
    ),
    (
        "Install LibreOffice with the distribution's package manager and put soffice on PATH (Office screenshots also require the native PDF page renderer):",
        "用发行版的包管理器安装 LibreOffice，并让 soffice 在 PATH 中（Office 截图还需要原生 PDF 页面渲染器）：",
    ),
    (
        "Old .doc and .ppt files are read by built-in readers; nothing to install",
        "旧版 .doc 和 .ppt 由内置读取器读取，无需安装",
    ),
    (
        "Native server and embedded web interface are included",
        "已包含原生服务和内嵌的网页界面",
    ),
    (
        "Installed official runtime matches the native adapter protocol",
        "已安装的官方运行时与原生适配器的协议一致",
    ),
    (
        "The installed Copilot runtime could not verify its supported protocol",
        "已安装的 Copilot 运行时无法确认它支持的协议",
    ),
    (
        "Install the supported official Copilot CLI; no Python SDK is required",
        "请安装受支持的官方 Copilot CLI；不需要 Python SDK",
    ),
    (
        "Official runtime reports an authenticated account; model access was not probed",
        "官方运行时报告已登录账号；没有探测模型访问权限",
    ),
    (
        "Run markitai auth copilot login",
        "运行 markitai auth copilot login",
    ),
    (
        "Installed official runtime matches the native adapter version",
        "已安装的官方运行时与原生适配器的版本一致",
    ),
    (
        "The installed Claude runtime could not verify its supported version",
        "已安装的 Claude 运行时无法确认它支持的版本",
    ),
    (
        "Install the supported official Claude CLI; no Python SDK is required",
        "请安装受支持的官方 Claude CLI；不需要 Python SDK",
    ),
    (
        "Official runtime reports an authenticated subscription; model access was not probed",
        "官方运行时报告已登录订阅；没有探测模型访问权限",
    ),
    (
        "Run markitai auth claude login",
        "运行 markitai auth claude login",
    ),
    (
        "Installed Codex runtime matches the pinned adapter version",
        "已安装的 Codex 运行时与固定的适配器版本一致",
    ),
    (
        "Installed Codex runtime could not verify its supported version",
        "已安装的 Codex 运行时无法确认它支持的版本",
    ),
    (
        "Install official Codex 0.159.0 or later; chatgpt/<model> takes any model it offers",
        "请安装官方 Codex 0.159.0 或更新版本；chatgpt/<model> 可使用它提供的任何模型",
    ),
    (
        "Official runtime reports a ChatGPT login; model entitlement and inference were not probed",
        "官方运行时报告已登录 ChatGPT；没有探测模型权限和推理",
    ),
    (
        "Run markitai auth chatgpt login",
        "运行 markitai auth chatgpt login",
    ),
    (
        "Vision routing is configured; provider availability and image capability have not been probed",
        "已配置视觉路由；没有探测提供商是否可用以及图片能力",
    ),
    (
        "No routable vision model is configured",
        "没有配置可路由的视觉模型",
    ),
    (
        "Configure a supported model and its model_info.supports_vision capability",
        "请配置受支持的模型，并设置其 model_info.supports_vision",
    ),
    (
        "Disabled by MARKITAI_NO_VLM_OCR; OCR uses the local backend",
        "已被 MARKITAI_NO_VLM_OCR 关闭；OCR 使用本地后端",
    ),
    (
        "Vision requests are configured; no model request was made",
        "已配置视觉请求；没有发出模型请求",
    ),
    (
        "Unavailable without a routable vision model",
        "没有可路由的视觉模型时不可用",
    ),
    (
        "Unset MARKITAI_NO_VLM_OCR to allow VLM OCR",
        "取消设置 MARKITAI_NO_VLM_OCR 即可使用 VLM OCR",
    ),
    (
        "Configure a supported vision model",
        "请配置受支持的视觉模型",
    ),
    (
        "Optional: run markitai init to save the detected model in a configuration file",
        "可选：运行 markitai init，把检测到的模型保存到配置文件",
    ),
    (
        "Set the provider's API key (for example OPENAI_API_KEY) or configure llm.model_list",
        "请设置提供商的 API 密钥（例如 OPENAI_API_KEY），或配置 llm.model_list",
    ),
    (
        "No models configured in llm.model_list",
        "llm.model_list 中没有配置模型",
    ),
    (
        "Set a provider API key such as OPENAI_API_KEY (optionally with MODEL), or run markitai init or configure llm.model_list",
        "请设置提供商的 API 密钥（如 OPENAI_API_KEY，可再设 MODEL），或运行 markitai init，或配置 llm.model_list",
    ),
    (
        "Models are configured, but all have weight 0 (disabled)",
        "已配置模型，但权重全为 0（已停用）",
    ),
    (
        "Set weight > 0 on at least one model to enable LLM use",
        "请至少给一个模型设置大于 0 的权重，才能使用 LLM",
    ),
    // What the official subscription runtimes report about their sign-in.
    ("Claude CLI is not signed in", "Claude CLI 未登录"),
    (
        "Claude CLI is authenticated through a non-subscription or unrecognized method",
        "Claude CLI 使用的不是订阅登录，或登录方式无法识别",
    ),
    (
        "Codex CLI is not signed in with a ChatGPT subscription",
        "Codex CLI 未用 ChatGPT 订阅登录",
    ),
    (
        "Copilot is not authenticated; run markitai auth copilot login",
        "Copilot 未认证；请运行 markitai auth copilot login",
    ),
    (
        "The supported official Claude CLI is not installed",
        "未安装受支持的官方 Claude CLI",
    ),
    (
        "The supported official Codex CLI is not installed",
        "未安装受支持的官方 Codex CLI",
    ),
    (
        "Copilot CLI is unavailable; install the supported official runtime",
        "Copilot CLI 不可用；请安装受支持的官方运行时",
    ),
    (
        "Copilot protocol version is unsupported; the adapter requires protocol 3",
        "Copilot 协议版本不受支持；适配器需要协议 3",
    ),
    (
        "Official Codex login status could not be verified",
        "无法确认官方 Codex 的登录状态",
    ),
    (
        "Copilot runtime returned an invalid or unsupported response",
        "Copilot 运行时返回了无效或不受支持的响应",
    ),
    (
        "Set litellm_params.api_key on the model or its provider connection",
        "请在模型或其提供商连接上设置 litellm_params.api_key",
    ),
    (
        "An active API provider is not implemented in this native runtime",
        "此原生运行时尚未实现某个已启用的 API 提供商",
    ),
    (
        "Choose a supported API provider",
        "请选择受支持的 API 提供商",
    ),
    (
        "No active API model has usable credentials and an endpoint",
        "没有任何已启用的 API 模型同时具备可用的凭据和端点",
    ),
    (
        "Check model/provider credentials, API base and routing configuration",
        "请检查模型/提供商的凭据、API 地址和路由配置",
    ),
];

/// The Chinese of `text` when it is a message or remedy of the doctor,
/// otherwise `text` as it is.
pub(super) fn zh(text: &str) -> String {
    if let Some((_, chinese)) = KNOWN.iter().find(|(english, _)| *english == text) {
        return (*chinese).to_owned();
    }
    portable_ocr(text)
        .or_else(|| unset_keys(text))
        .or_else(|| runtime_reports(text))
        .or_else(|| newer_runtime(text))
        .or_else(|| {
            with_tail(
                text,
                "MARKITAI_BROWSER_EXECUTABLE does not name an executable file: ",
                "MARKITAI_BROWSER_EXECUTABLE 指向的不是可执行文件：",
            )
        })
        .or_else(|| {
            with_tail(
                text,
                "fetch.playwright.executable_path does not name an executable file: ",
                "fetch.playwright.executable_path 指向的不是可执行文件：",
            )
        })
        .or_else(|| {
            with_tail(
                text,
                "Configure llm.model_list in ",
                "请在此配置 llm.model_list：",
            )
        })
        .or_else(|| detected_models(text))
        .unwrap_or_else(|| text.to_owned())
}

/// `{runtime} {installed} is newer than {verified}, the release …`.
fn newer_runtime(text: &str) -> Option<String> {
    let (head, verified) = text
        .strip_suffix(", the release this adapter was verified with; it is used, and every message it sends is still checked")?
        .rsplit_once(" is newer than ")?;
    Some(format!(
        "{head} 比本适配器验证过的 {verified} 更新；仍会使用它，并检查它发来的每条消息"
    ))
}

/// `N active model(s); M supported API provider(s)` and the runtime reports
/// that name a runtime or a release.
fn runtime_reports(text: &str) -> Option<String> {
    if let Some((active, rest)) = text.split_once(" active model(s); ")
        && let Some(providers) = rest.strip_suffix(" supported API provider(s)")
    {
        return Some(format!(
            "{active} 个生效模型；{providers} 个受支持的 API 供应商"
        ));
    }
    if let Some((runtime, release)) = text
        .strip_prefix("Installed ")
        .and_then(|rest| rest.split_once(" is older than the supported release "))
    {
        return Some(format!(
            "已安装的 {runtime} 比受支持的最低版本 {release} 更旧"
        ));
    }
    for (english, chinese) in [
        (" executable is unavailable", "可执行文件不可用"),
        (
            " executable must be a regular file",
            "可执行文件必须是普通文件",
        ),
        (
            " runtime deadline exceeded; completion is unknown",
            "运行时超时；无法确定是否完成",
        ),
        (
            " runtime process communication failed",
            "运行时进程通信失败",
        ),
        (
            " returned an invalid or conflicting protocol response",
            "返回了无效或相互矛盾的协议响应",
        ),
    ] {
        if let Some(runtime) = text.strip_suffix(english)
            && !runtime.is_empty()
            && runtime.len() <= 40
        {
            return Some(format!("{runtime} {chinese}"));
        }
    }
    None
}

/// The doctor's lines about API keys that are not set.
fn unset_keys(text: &str) -> Option<String> {
    if let Some(rest) = text.strip_prefix("Set it with: ") {
        let (command, rest) = rest.split_once(" (or add ")?;
        let (line, file) = rest.strip_suffix(')')?.split_once(" to ")?;
        return Some(format!("设置方法：{command}（或把 {line} 写入 {file}）"));
    }
    let rest = text.strip_prefix("Not set: ")?;
    let (named, rest) = rest.split_once("; ")?;
    let named = if named == "an API key" {
        "API key"
    } else {
        named
    };
    if let Some(rest) = rest.strip_prefix("no model can be used without ") {
        let pronoun = if rest == "them" { "它们" } else { "它" };
        return Some(format!(
            "未设置：{named}；没有{pronoun}，任何模型都无法使用"
        ));
    }
    let (left, used) = rest
        .strip_suffix(" still used")?
        .split_once(" model(s) left out, ")?;
    Some(format!(
        "未设置：{named}；{left} 个模型被忽略，仍有 {used} 个在用"
    ))
}

fn with_tail(text: &str, english: &str, chinese: &str) -> Option<String> {
    text.strip_prefix(english)
        .map(|rest| format!("{chinese}{rest}"))
}

/// `No llm.model_list; …` with the models the environment names.
fn detected_models(text: &str) -> Option<String> {
    let rest = text.strip_prefix("No llm.model_list; ")?;
    if let Some(names) = rest.strip_prefix("--llm uses ").and_then(|rest| {
        rest.strip_suffix(" detected from MODEL, signed-in subscriptions or provider API keys")
    }) {
        return Some(format!(
            "未配置 llm.model_list；--llm 会使用从 MODEL、已登录的订阅或提供商 API 密钥检测到的 {names}"
        ));
    }
    let rest = rest.strip_prefix("the environment names ")?;
    if let Some(names) = rest.strip_suffix(", but its provider API key is not set") {
        return Some(format!(
            "未配置 llm.model_list；环境变量指向 {names}，但没有设置它的提供商 API 密钥"
        ));
    }
    let (names, variable) = rest.rsplit_once(", but ")?;
    let variable = variable.strip_suffix(" is not set")?;
    Some(format!(
        "未配置 llm.model_list；环境变量指向 {names}，但未设置 {variable}"
    ))
}

/// `Portable PaddleOCR engine (tract): …` and its four states.
fn portable_ocr(text: &str) -> Option<String> {
    let rest = text.strip_prefix("Portable PaddleOCR engine (")?;
    let (engine, rest) = rest.split_once("): ")?;
    let head = format!("便携 PaddleOCR 引擎（{engine}）：");
    // `N of the M model files the configured ocr.lang needs (S MB) are not installed; the first OCR downloads them`
    if let Some((missing, rest)) = rest.split_once(" of the ")
        && let Some((total, rest)) = rest.split_once(" model files the configured ocr.lang needs (")
        && let Some((size, tail)) = rest.split_once(" MB) ")
        && tail == "are not installed; the first OCR downloads them"
    {
        return Some(format!(
            "{head}配置的 ocr.lang 需要 {total} 个模型文件，其中 {missing} 个（{size} MB）尚未安装；首次 OCR 时会自动下载"
        ));
    }
    // `the M model files the configured ocr.lang needs are installed and match their SHA-256`
    if let Some(total) = rest.strip_prefix("the ").and_then(|rest| {
        rest.strip_suffix(
            " model files the configured ocr.lang needs are installed and match their SHA-256",
        )
    }) {
        return Some(format!(
            "{head}配置的 ocr.lang 需要的 {total} 个模型文件均已安装，且与 SHA-256 一致"
        ));
    }
    if let Some(detail) = rest.strip_prefix("unsafe model path: ") {
        return Some(format!("{head}模型路径不安全：{detail}"));
    }
    // `N damaged model file(s); DETAIL; ordinary OCR will not overwrite them`
    if let Some((count, rest)) = rest.split_once(" damaged model file(s); ")
        && let Some(detail) = rest.strip_suffix("; ordinary OCR will not overwrite them")
    {
        return Some(format!(
            "{head}{count} 个模型文件已损坏；{detail}；普通 OCR 不会覆盖它们"
        ));
    }
    Some(format!("{head}{rest}"))
}

#[cfg(test)]
mod tests {
    use super::zh;

    #[test]
    fn known_messages_and_the_portable_ocr_states_read_in_chinese() {
        assert_eq!(
            zh("No installed executable was found"),
            "没有找到已安装的可执行文件"
        );
        assert_eq!(
            zh(
                "Portable PaddleOCR engine (tract): 4 of the 4 model files the configured ocr.lang needs (45.2 MB) are not installed; the first OCR downloads them"
            ),
            "便携 PaddleOCR 引擎（tract）：配置的 ocr.lang 需要 4 个模型文件，其中 4 个（45.2 MB）尚未安装；首次 OCR 时会自动下载"
        );
        assert_eq!(
            zh(
                "Portable PaddleOCR engine (qppocr, tract fallback): the 4 model files the configured ocr.lang needs are installed and match their SHA-256"
            ),
            "便携 PaddleOCR 引擎（qppocr, tract fallback）：配置的 ocr.lang 需要的 4 个模型文件均已安装，且与 SHA-256 一致"
        );
        assert_eq!(
            zh("Configure llm.model_list in /x/config.json"),
            "请在此配置 llm.model_list：/x/config.json"
        );
        assert_eq!(
            zh(
                "No llm.model_list; --llm uses openai/gpt-x detected from MODEL, signed-in subscriptions or provider API keys"
            ),
            "未配置 llm.model_list；--llm 会使用从 MODEL、已登录的订阅或提供商 API 密钥检测到的 openai/gpt-x"
        );
        assert_eq!(
            zh("Not set: DEEPSEEK_API_KEY; 1 model(s) left out, 2 still used"),
            "未设置：DEEPSEEK_API_KEY；1 个模型被忽略，仍有 2 个在用"
        );
        assert_eq!(
            zh("Not set: A_KEY, B_KEY; no model can be used without them"),
            "未设置：A_KEY, B_KEY；没有它们，任何模型都无法使用"
        );
        assert_eq!(
            zh("Set it with: export A_KEY=your_key (or add A_KEY=your_key to ~/.markitai/.env)"),
            "设置方法：export A_KEY=your_key（或把 A_KEY=your_key 写入 ~/.markitai/.env）"
        );
        assert_eq!(
            zh("No llm.model_list; the environment names groq/x, but GROQ_API_KEY is not set"),
            "未配置 llm.model_list；环境变量指向 groq/x，但未设置 GROQ_API_KEY"
        );
        for english in [
            "2 active model(s); 1 supported API provider(s)",
            "Claude CLI is not signed in",
            "Claude CLI is authenticated through a non-subscription or unrecognized method",
            "Codex CLI is not signed in with a ChatGPT subscription",
            "Copilot is not authenticated; run markitai auth copilot login",
            "The supported official Claude CLI is not installed",
            "The supported official Codex CLI is not installed",
            "Copilot CLI is unavailable; install the supported official runtime",
            "Copilot protocol version is unsupported; the adapter requires protocol 3",
            "Official Codex login status could not be verified",
            "Installed Claude CLI is older than the supported release 2.1.284",
            "Installed Copilot CLI is older than the supported release 1.0.90-2",
            "Codex executable is unavailable",
            "Claude runtime deadline exceeded; completion is unknown",
            "Copilot runtime process communication failed",
            "Codex returned an invalid or conflicting protocol response",
            "Codex 0.171.0 is newer than 0.159.0, the release this adapter was verified with; it is used, and every message it sends is still checked",
            "Install official Codex 0.159.0 or later; chatgpt/<model> takes any model it offers",
        ] {
            let chinese = zh(english);
            assert!(
                chinese
                    .chars()
                    .any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
                "{english} -> {chinese}"
            );
        }
        assert_eq!(
            zh("2 active model(s); 1 supported API provider(s)"),
            "2 个生效模型；1 个受支持的 API 供应商"
        );
        // What the table does not know stays as it is.
        assert_eq!(zh("something else"), "something else");
    }
}

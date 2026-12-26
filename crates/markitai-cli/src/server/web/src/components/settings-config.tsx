// Edit config (admin only, v1.13): the configuration file the Models page names
// as its source, as text. The server sends it with every secret masked (`sk…7890`);
// a masked value left where it is keeps the stored secret. The text is checked
// as JSON while it is typed; Review shows the changes as a diff, and Save sends
// them with the revision they were made against (a file changed meanwhile is
// refused, as every settings write is). The server refuses a configuration it
// cannot use and says why; the model list applies at once, the rest at restart.
// The textarea knows only LF, so the page edits the text with LF line breaks and
// sends it back with the file's own (CRLF on Windows), keeping its BOM.
// v1.16: a user token edits its own models the same way (`/api/me/config`): a
// document of its models, connections and weights for the shared models, never
// the server's configuration.
import { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { setUnsaved } from "../lib/unsaved.ts";
import {
  ApiError,
  fetchBrowserSettings,
  fetchClipKey,
  fetchConfigDocument,
  installManagedBrowser,
  openAppManagementSettings,
  openFullDiskAccessSettings,
  saveConfigDocument,
  type ConfigScope,
} from "../api/client.ts";
import type { BrowserAttachMode, BrowserSettingsStatus, ConfigDocument } from "../api/types.ts";
import type { Dict } from "../i18n/index.ts";
import { copyText } from "../lib/clipboard.ts";
import { buildBookmarkletHref, buildBookmarkletHtml, isDesktopRelayAvailable, openDesktopRelay } from "../lib/page-capture.ts";
import { clearRelaySessionCookies, listRelaySessionCookies, removeRelayDomain, type OpenWebPageMode, type RelayCookieDomain } from "../lib/relay-session.ts";
import { compareLines, foldRows } from "../lib/diff.ts";
import { jsonProblem } from "../lib/config-text.ts";
import { shortenPath } from "../lib/format.ts";
import { editorText, fileText, textLayout } from "../lib/line-endings.ts";
import { toast } from "../lib/toast.ts";
import { ConfirmPopover } from "./confirm-popover.tsx";
import { Icon, Logo } from "./icons.tsx";
import { JsonHighlight } from "./json-highlight.tsx";
import { DiffRows } from "./markdown-view.tsx";
import { StateBlock } from "./state-block.tsx";

type Stage = "edit" | "review";
const RETENTION_CHOICES: readonly (number | null)[] = [7, 30, 90, null];
export const RELAY_LIST_COLLAPSE_THRESHOLD = 3;

function readRetentionDays(text: string): number | null | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return 7;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const history = (parsed as Record<string, unknown>).history;
    if (history === undefined) return 7;
    if (!history || typeof history !== "object" || Array.isArray(history)) return "invalid";
    const days = (history as Record<string, unknown>).retention_days;
    if (days === undefined) return 7;
    if (days === null) return null;
    if (typeof days === "number" && Number.isInteger(days) && days >= 1 && days <= 3650) return days;
    return "invalid";
  } catch {
    return "invalid";
  }
}

function withRetentionDays(text: string, value: number | null): string | null {
  const trimmed = text.trim();
  try {
    const parsed: unknown = trimmed ? JSON.parse(trimmed) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const root = parsed as Record<string, unknown>;
    const existing = root.history;
    const history = existing && typeof existing === "object" && !Array.isArray(existing) ? { ...(existing as Record<string, unknown>) } : {};
    history.retention_days = value;
    root.history = history;
    return `${JSON.stringify(root, null, 2)}\n`;
  } catch {
    return null;
  }
}

function readBrowserExecutable(text: string): string | null | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return null;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const fetch = (parsed as Record<string, unknown>).fetch;
    if (fetch === undefined) return null;
    if (!fetch || typeof fetch !== "object" || Array.isArray(fetch)) return "invalid";
    const playwright = (fetch as Record<string, unknown>).playwright;
    if (playwright === undefined) return null;
    if (!playwright || typeof playwright !== "object" || Array.isArray(playwright)) return "invalid";
    const executable = (playwright as Record<string, unknown>).executable_path;
    if (executable === undefined || executable === null) return null;
    if (typeof executable === "string" && executable.trim().length > 0) return executable.trim();
    return "invalid";
  } catch {
    return "invalid";
  }
}

function withBrowserExecutable(text: string, value: string | null): string | null {
  const trimmed = text.trim();
  try {
    const parsed: unknown = trimmed ? JSON.parse(trimmed) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const root = parsed as Record<string, unknown>;
    const existingFetch = root.fetch;
    const fetch = existingFetch && typeof existingFetch === "object" && !Array.isArray(existingFetch)
      ? { ...(existingFetch as Record<string, unknown>) }
      : {};
    const existingPw = fetch.playwright;
    const playwright = existingPw && typeof existingPw === "object" && !Array.isArray(existingPw)
      ? { ...(existingPw as Record<string, unknown>) }
      : {};
    if (value === null) {
      delete playwright.executable_path;
      if (Object.keys(playwright).length === 0) {
        delete fetch.playwright;
      } else {
        fetch.playwright = playwright;
      }
      if (Object.keys(fetch).length === 0) {
        delete root.fetch;
      } else {
        root.fetch = fetch;
      }
    } else {
      playwright.executable_path = value;
      fetch.playwright = playwright;
      root.fetch = fetch;
    }
    return `${JSON.stringify(root, null, 2)}\n`;
  } catch {
    return null;
  }
}

function looksLikeMacAppBundle(path: string | null | undefined): boolean {
  if (!path) return false;
  const lower = path.trim().toLowerCase();
  return lower.endsWith(".app") || lower.includes(".app/");
}

function readBrowserAttach(text: string): BrowserAttachMode | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return "off";
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const fetch = (parsed as Record<string, unknown>).fetch;
    if (fetch === undefined) return "off";
    if (!fetch || typeof fetch !== "object" || Array.isArray(fetch)) return "invalid";
    const playwright = (fetch as Record<string, unknown>).playwright;
    if (playwright === undefined) return "off";
    if (!playwright || typeof playwright !== "object" || Array.isArray(playwright)) return "invalid";
    const attach = (playwright as Record<string, unknown>).attach;
    if (attach === undefined || attach === null) return "off";
    if (attach === "off" || attach === "fallback" || attach === "always") return attach;
    return "invalid";
  } catch {
    return "invalid";
  }
}

function withBrowserAttach(text: string, value: BrowserAttachMode): string | null {
  const trimmed = text.trim();
  try {
    const parsed: unknown = trimmed ? JSON.parse(trimmed) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const root = parsed as Record<string, unknown>;
    const existingFetch = root.fetch;
    const fetch = existingFetch && typeof existingFetch === "object" && !Array.isArray(existingFetch)
      ? { ...(existingFetch as Record<string, unknown>) }
      : {};
    const existingPw = fetch.playwright;
    const playwright = existingPw && typeof existingPw === "object" && !Array.isArray(existingPw)
      ? { ...(existingPw as Record<string, unknown>) }
      : {};
    if (value === "off") {
      delete playwright.attach;
      if (Object.keys(playwright).length === 0) {
        delete fetch.playwright;
      } else {
        fetch.playwright = playwright;
      }
      if (Object.keys(fetch).length === 0) {
        delete root.fetch;
      } else {
        root.fetch = fetch;
      }
    } else {
      playwright.attach = value;
      fetch.playwright = playwright;
      root.fetch = fetch;
    }
    return `${JSON.stringify(root, null, 2)}\n`;
  } catch {
    return null;
  }
}

type RemoteConsent = "always" | "ask" | "never";
type LlmFailureMode = "fallback" | "fail";
type PdfSanitizeMode = "off" | "warn" | "remove";

function withSectionField(text: string, section: string, key: string, value: unknown): string | null {
  const trimmed = text.trim();
  try {
    const parsed: unknown = trimmed ? JSON.parse(trimmed) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const root = parsed as Record<string, unknown>;
    const existing = root[section];
    const group = existing && typeof existing === "object" && !Array.isArray(existing) ? { ...(existing as Record<string, unknown>) } : {};
    if (value === undefined) {
      delete group[key];
      if (Object.keys(group).length === 0) delete root[section];
      else root[section] = group;
    } else {
      group[key] = value;
      root[section] = group;
    }
    return `${JSON.stringify(root, null, 2)}\n`;
  } catch {
    return null;
  }
}

const MAC_AUTH_ACK_KEY = "markitai.macAppMgmtAck";

function readMacAuthAck(): string {
  try {
    return localStorage.getItem(MAC_AUTH_ACK_KEY) ?? "";
  } catch {
    return "";
  }
}

function writeMacAuthAck(path: string): void {
  try {
    if (path) localStorage.setItem(MAC_AUTH_ACK_KEY, path);
    else localStorage.removeItem(MAC_AUTH_ACK_KEY);
  } catch {
    // ignore storage errors
  }
}

function readUpdateCheck(text: string): boolean | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return true;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const update = (parsed as Record<string, unknown>).update;
    if (update === undefined) return true;
    if (!update || typeof update !== "object" || Array.isArray(update)) return "invalid";
    const check = (update as Record<string, unknown>).check;
    if (check === undefined) return true;
    if (typeof check === "boolean") return check;
    return "invalid";
  } catch {
    return "invalid";
  }
}

export function readRemoteConsent(text: string): RemoteConsent | "unset" | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return "unset";
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const fetch = (parsed as Record<string, unknown>).fetch;
    if (fetch === undefined) return "unset";
    if (!fetch || typeof fetch !== "object" || Array.isArray(fetch)) return "invalid";
    const consent = (fetch as Record<string, unknown>).remote_consent;
    if (consent === undefined) return "unset";
    if (consent === "always" || consent === "ask" || consent === "never") return consent;
    return "invalid";
  } catch {
    return "invalid";
  }
}

function readLlmOnFailure(text: string): LlmFailureMode | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return "fallback";
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const llm = (parsed as Record<string, unknown>).llm;
    if (llm === undefined) return "fallback";
    if (!llm || typeof llm !== "object" || Array.isArray(llm)) return "invalid";
    const mode = (llm as Record<string, unknown>).on_failure;
    if (mode === undefined) return "fallback";
    if (mode === "fallback" || mode === "fail") return mode;
    return "invalid";
  } catch {
    return "invalid";
  }
}

export function parseCostLimitDraft(raw: string): number | null {
  const trimmed = raw.trim();
  // Reject blank inputs instead of silently converting empty text to 0 (unlimited).
  if (!trimmed) return null;
  const value = Number(trimmed);
  if (!Number.isFinite(value) || value < 0) return null;
  if (value === 0) return 0;
  // Preserve up to micro-dollar (6 decimal) precision matching core's accounting
  // engine, and reject tiny positive inputs that would round down to 0 (unlimited).
  const rounded = Math.round(value * 1_000_000) / 1_000_000;
  return rounded > 0 ? rounded : null;
}

function readLlmMaxCost(text: string): number | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return 0;
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const llm = (parsed as Record<string, unknown>).llm;
    if (llm === undefined) return 0;
    if (!llm || typeof llm !== "object" || Array.isArray(llm)) return "invalid";
    const limit = (llm as Record<string, unknown>).max_cost_per_document_usd;
    if (limit === undefined) return 0;
    if (typeof limit === "number" && Number.isFinite(limit) && limit >= 0) return limit;
    return "invalid";
  } catch {
    return "invalid";
  }
}

function readPdfSanitize(text: string): PdfSanitizeMode | "invalid" {
  const trimmed = text.trim();
  if (!trimmed) return "warn";
  try {
    const parsed: unknown = JSON.parse(trimmed);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "invalid";
    const security = (parsed as Record<string, unknown>).security;
    if (security === undefined) return "warn";
    if (!security || typeof security !== "object" || Array.isArray(security)) return "invalid";
    const mode = (security as Record<string, unknown>).pdf_sanitize;
    if (mode === undefined) return "warn";
    if (mode === "off" || mode === "warn" || mode === "remove") return mode;
    return "invalid";
  } catch {
    return "invalid";
  }
}

function formatCostDraft(value: number | "invalid"): string {
  if (value === "invalid") return "";
  return String(value);
}

/** Reset only the settings managed on the Config page back to their built-in defaults,
 * leaving models, API keys, auth tokens, and any unrelated config keys untouched. */
export function resetConfigPageDefaults(text: string): string | null {
  const trimmed = text.trim();
  try {
    const parsed: unknown = trimmed ? JSON.parse(trimmed) : {};
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const root = { ...(parsed as Record<string, unknown>) };

    const deleteNested = (section: string, key: string) => {
      const existing = root[section];
      if (!existing || typeof existing !== "object" || Array.isArray(existing)) return;
      const group = { ...(existing as Record<string, unknown>) };
      delete group[key];
      if (Object.keys(group).length === 0) delete root[section];
      else root[section] = group;
    };

    deleteNested("update", "check");
    deleteNested("history", "retention_days");
    deleteNested("fetch", "remote_consent");
    deleteNested("llm", "on_failure");
    deleteNested("llm", "max_cost_per_document_usd");
    deleteNested("security", "pdf_sanitize");

    const existingFetch = root.fetch;
    if (existingFetch && typeof existingFetch === "object" && !Array.isArray(existingFetch)) {
      const fetchGroup = { ...(existingFetch as Record<string, unknown>) };
      const existingPw = fetchGroup.playwright;
      if (existingPw && typeof existingPw === "object" && !Array.isArray(existingPw)) {
        const pwGroup = { ...(existingPw as Record<string, unknown>) };
        delete pwGroup.executable_path;
        delete pwGroup.attach;
        if (Object.keys(pwGroup).length === 0) delete fetchGroup.playwright;
        else fetchGroup.playwright = pwGroup;
      }
      if (Object.keys(fetchGroup).length === 0) delete root.fetch;
      else root.fetch = fetchGroup;
    }

    return `${JSON.stringify(root, null, 2)}\n`;
  } catch {
    return null;
  }
}

export function hasNonDefaultConfigPageSettings(
  text: string,
  opts?: { openWebPageMode?: OpenWebPageMode; relayAutoFallback?: boolean; desktopRelay?: boolean },
): boolean {
  if (opts?.desktopRelay && opts.openWebPageMode === "system") return true;
  if (opts?.desktopRelay && opts.relayAutoFallback === false) return true;
  const update = readUpdateCheck(text);
  if (update !== true && update !== "invalid") return true;
  const retention = readRetentionDays(text);
  if (retention !== 7 && retention !== "invalid") return true;
  const consent = readRemoteConsent(text);
  if (consent !== "unset" && consent !== "invalid") return true;
  const onFailure = readLlmOnFailure(text);
  if (onFailure !== "fallback" && onFailure !== "invalid") return true;
  const maxCost = readLlmMaxCost(text);
  if (maxCost !== 0 && maxCost !== "invalid") return true;
  const sanitize = readPdfSanitize(text);
  if (sanitize !== "warn" && sanitize !== "invalid") return true;
  const exec = readBrowserExecutable(text);
  if (exec !== null && exec !== "invalid") return true;
  const attach = readBrowserAttach(text);
  if (attach !== "off" && attach !== "invalid") return true;
  return false;
}

export function ConfigSettings({
  t,
  scope = "admin",
  retentionEditable = false,
  browserEditable = false,
  clipInbox = false,
  updateCheck: updateCheckAction = null,
  relayDomains = [],
  onRelayDomainsChange,
  openWebPageMode = "in_app",
  onOpenWebPageModeChange,
  relayAutoFallback = true,
  onRelayAutoFallbackChange,
  onOpenCookieImport,
  describe,
  onSaved,
}: {
  t: Dict;
  /** The admin's config file, or v1.16 a user token's own models. */
  scope?: ConfigScope;
  /** Whether the backend accepts `history.retention_days` (Rust serve). */
  retentionEditable?: boolean;
  /** Whether the backend exposes `/api/settings/browser*` (`features.browser_settings`). */
  browserEditable?: boolean;
  /** Whether the backend exposes `/api/clips/*` (`features.clip_inbox`). */
  clipInbox?: boolean;
  /** Manual update check action for standalone serve or native desktop host. */
  updateCheck?: { checking: boolean; disabled: boolean; title?: string; run: () => void } | null;
  /** Domains configured to reuse the macOS desktop built-in browser persistent session. */
  relayDomains?: readonly string[];
  onRelayDomainsChange?: (domains: string[]) => void;
  /** Where source links and Compare's "Open the page" open in macOS Desktop. */
  openWebPageMode?: OpenWebPageMode;
  onOpenWebPageModeChange?: (mode: OpenWebPageMode) => void;
  /** Whether blocked URLs automatically fall back to the desktop built-in browser. */
  relayAutoFallback?: boolean;
  onRelayAutoFallbackChange?: (enabled: boolean) => void;
  onOpenCookieImport?: (domain?: string) => void;
  describe: (error: unknown) => { text: string; detail: string };
  onSaved: () => void;
}) {
  const user = scope === "user";
  const [doc, setDoc] = useState<ConfigDocument | null>(null);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [text, setText] = useState("");
  const [stage, setStage] = useState<Stage>("edit");
  const [saving, setSaving] = useState(false);
  const [failure, setFailure] = useState<{ text: string; detail: string; stale: boolean; source: "retention" | "general" | "browser" | "file" } | null>(null);
  const [opened, setOpened] = useState<Set<number>>(() => new Set());
  const [fileToggled, setFileToggled] = useState<boolean | null>(null);
  const [costDraft, setCostDraft] = useState("0");
  const [browser, setBrowser] = useState<BrowserSettingsStatus | null>(null);
  const [browserModeDraft, setBrowserModeDraft] = useState<"managed" | "local" | null>(null);
  const [browserPathDraft, setBrowserPathDraft] = useState("");
  const [installingBrowser, setInstallingBrowser] = useState(false);
  const [openingAuth, setOpeningAuth] = useState(false);
  const [openingDiskAuth, setOpeningDiskAuth] = useState(false);
  const [macAuthAck, setMacAuthAck] = useState<string>(readMacAuthAck);
  const [clipKey, setClipKey] = useState<string | null>(null);
  const [clipKeyState, setClipKeyState] = useState<"idle" | "loading" | "ready" | "error">("idle");
  const [relayCookies, setRelayCookies] = useState<RelayCookieDomain[]>([]);
  const [clearingDomain, setClearingDomain] = useState<string | null>(null);
  const [relayListOpen, setRelayListOpen] = useState(false);
  const [resetConfirmOpen, setResetConfirmOpen] = useState(false);
  const resetButtonRef = useRef<HTMLButtonElement>(null);
  const desktopRelay = isDesktopRelayAvailable();
  const refreshRelayCookies = () => {
    if (!desktopRelay) return;
    void listRelaySessionCookies().then((res) => {
      if (res.ok) setRelayCookies(res.domains);
    });
  };
  useEffect(() => {
    refreshRelayCookies();
  }, [desktopRelay, relayDomains.join(",")]);
  const relayDomainRows = useMemo(() => {
    const map = new Map<string, { domain: string; cookieCount: number; autoReuse: boolean }>();
    for (const d of relayDomains) {
      map.set(d, { domain: d, cookieCount: 0, autoReuse: true });
    }
    for (const c of relayCookies) {
      const existing = map.get(c.domain);
      if (existing) existing.cookieCount = c.cookieCount;
      else map.set(c.domain, { domain: c.domain, cookieCount: c.cookieCount, autoReuse: false });
    }
    return [...map.values()].sort((a, b) => Number(b.autoReuse) - Number(a.autoReuse) || a.domain.localeCompare(b.domain));
  }, [relayDomains, relayCookies]);
  const handleClearRelayDomain = async (domain: string) => {
    setClearingDomain(domain);
    try {
      const ok = await clearRelaySessionCookies(domain);
      if (!ok) {
        toast({ id: "relay-session-clear", tone: "error", text: t.cookieImportErrGeneric });
        return;
      }
      const next = removeRelayDomain(domain);
      onRelayDomainsChange?.(next);
      refreshRelayCookies();
      toast({ id: "relay-session-clear", tone: "success", text: t.configRelaySessionClearedToast(domain) });
    } finally {
      setClearingDomain(null);
    }
  };
  const fileBodyId = useId();
  const relayListId = useId();
  const browserPathId = useId();
  const costInputId = useId();
  const editor = useRef<HTMLTextAreaElement>(null);
  const reviewHeading = useRef<HTMLHeadingElement>(null);
  const editEpoch = useRef(0);
  const browserReqId = useRef(0);

  const syncDraftsFromText = (sourceText: string) => {
    const configured = readBrowserExecutable(sourceText);
    setBrowserPathDraft(typeof configured === "string" ? configured : "");
    setBrowserModeDraft(null);
    setCostDraft(formatCostDraft(readLlmMaxCost(sourceText)));
  };

  const applyBrowserStatus = (reqId: number, value: BrowserSettingsStatus) => {
    if (reqId !== browserReqId.current) return false;
    setBrowser(value);
    setInstallingBrowser(value.installing);
    return true;
  };

  const loadBrowser = () => {
    if (!browserEditable || user) return;
    const reqId = ++browserReqId.current;
    fetchBrowserSettings().then(
      (value) => {
        applyBrowserStatus(reqId, value);
      },
      () => {},
    );
  };

  const loadClipKey = () => {
    if (!clipInbox || user) {
      setClipKey(null);
      setClipKeyState("idle");
      return;
    }
    setClipKeyState("loading");
    fetchClipKey().then(
      (value) => {
        setClipKey(value.key);
        setClipKeyState("ready");
      },
      () => {
        setClipKey(null);
        setClipKeyState("error");
      },
    );
  };

  const load = () => {
    setLoadError(null);
    fetchConfigDocument(scope).then(
      (value) => {
        setDoc(value);
        setText(editorText(value.text ?? ""));
        const loadedText = editorText(value.text ?? "");
        const configured = readBrowserExecutable(loadedText);
        setBrowserPathDraft(typeof configured === "string" ? configured : "");
        setBrowserModeDraft(null);
        setCostDraft(formatCostDraft(readLlmMaxCost(loadedText)));
        setStage("edit");
        setFailure(null);
      },
      (error: unknown) => setLoadError(error),
    );
    loadBrowser();
    loadClipKey();
  };
  useLayoutEffect(load, [browserEditable, clipInbox, scope]);

  // The file's text as the server sent it; the editor's text has LF breaks only.
  const raw = doc?.text ?? "";
  const original = useMemo(() => editorText(raw), [raw]);
  const layout = useMemo(() => textLayout(raw), [raw]);
  const changed = doc !== null && text !== original;
  // A reload after an update would lose the edit: the page offers it instead.
  useEffect(() => {
    setUnsaved("config", changed);
    return () => setUnsaved("config", false);
  }, [changed]);
  // Checked as it is typed, a moment after the last key.
  const [problem, setProblem] = useState<string | null>(null);
  useEffect(() => {
    const timer = setTimeout(() => setProblem(jsonProblem(text, t)), 250);
    return () => clearTimeout(timer);
  }, [text, t]);
  const diff = useMemo(() => (stage === "review" ? compareLines(original, text) : null), [stage, original, text]);
  useEffect(() => {
    if (stage === "review") requestAnimationFrame(() => reviewHeading.current?.focus());
  }, [stage]);

  const save = async () => {
    if (!doc || saving) return;
    setSaving(true);
    setFailure(null);
    try {
      const next = await saveConfigDocument(doc.revision, fileText(raw, text), scope);
      setDoc(next);
      const savedText = editorText(next.text ?? "");
      setText(savedText);
      syncDraftsFromText(savedText);
      setStage("edit");
      setOpened(new Set());
      // The toast stack reads it out; a restart it needs is said with it.
      toast({ id: "config-saved", tone: next.restart_required === true ? "warning" : "success", text: user ? t.userConfigSaved : next.restart_required === true ? t.configSavedRestart : t.configSaved });
      onSaved();
      loadBrowser();
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "file" });
    } finally {
      setSaving(false);
    }
  };

  const retention = useMemo(() => (retentionEditable && !user ? readRetentionDays(text) : "invalid"), [retentionEditable, user, text]);
  const pickRetention = async (value: number | null) => {
    if (!doc || doc.read_only || saving || retention === value) return;
    const nextText = withRetentionDays(text, value);
    if (nextText === null) return;
    if (changed) {
      setText(nextText);
      setFileToggled(true);
      setFailure(null);
      return;
    }
    setSaving(true);
    setFailure(null);
    const startEpoch = editEpoch.current;
    try {
      const next = await saveConfigDocument(doc.revision, fileText(raw, nextText), scope);
      setDoc(next);
      if (editEpoch.current === startEpoch) {
        const savedText = editorText(next.text ?? "");
        setText(savedText);
        syncDraftsFromText(savedText);
      }
      setStage("edit");
      setOpened(new Set());
      toast({ id: "config-saved", tone: next.restart_required === true ? "warning" : "success", text: next.restart_required === true ? t.configSavedRestart : t.configSaved });
      onSaved();
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "retention" });
    } finally {
      setSaving(false);
    }
  };

  const updateCheck = useMemo(() => (retentionEditable && !user ? readUpdateCheck(text) : "invalid"), [retentionEditable, user, text]);
  const remoteConsent = useMemo(() => (retentionEditable && !user ? readRemoteConsent(text) : "invalid"), [retentionEditable, user, text]);
  const llmOnFailure = useMemo(() => (retentionEditable && !user ? readLlmOnFailure(text) : "invalid"), [retentionEditable, user, text]);
  const llmMaxCost = useMemo(() => (retentionEditable && !user ? readLlmMaxCost(text) : "invalid"), [retentionEditable, user, text]);
  const pdfSanitize = useMemo(() => (retentionEditable && !user ? readPdfSanitize(text) : "invalid"), [retentionEditable, user, text]);

  const parsedCostDraft = useMemo(() => parseCostLimitDraft(costDraft), [costDraft]);

  const saveGeneralField = async (section: string, key: string, value: unknown) => {
    if (!doc || doc.read_only || saving) return;
    const nextText = withSectionField(text, section, key, value);
    if (nextText === null) return;
    if (changed) {
      setText(nextText);
      if (section === "llm" && key === "max_cost_per_document_usd" && typeof value === "number") {
        setCostDraft(String(value));
      }
      setFileToggled(true);
      setFailure(null);
      return;
    }
    setSaving(true);
    setFailure(null);
    const startEpoch = editEpoch.current;
    try {
      const next = await saveConfigDocument(doc.revision, fileText(raw, nextText), scope);
      setDoc(next);
      if (editEpoch.current === startEpoch) {
        const savedText = editorText(next.text ?? "");
        setText(savedText);
        syncDraftsFromText(savedText);
      }
      setStage("edit");
      setOpened(new Set());
      const unlimitedCost = section === "llm" && key === "max_cost_per_document_usd" && value === 0;
      toast({
        id: "config-saved",
        tone: next.restart_required === true ? "warning" : "success",
        text: next.restart_required === true ? t.configSavedRestart : unlimitedCost ? t.configLlmCostUnlimited : t.configSaved,
      });
      onSaved();
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "general" });
    } finally {
      setSaving(false);
    }
  };

  const configuredBrowser = useMemo(() => (browserEditable && !user ? readBrowserExecutable(text) : "invalid"), [browserEditable, user, text]);
  const configuredAttach = useMemo(() => (browserEditable && !user ? readBrowserAttach(text) : "invalid"), [browserEditable, user, text]);
  const browserEnvOverride = browser?.configured_source === "env";
  const browserMode: "managed" | "local" = browserModeDraft ?? (typeof configuredBrowser === "string" ? "local" : "managed");

  const hasAttachPermissionBlock = (browser?.attach_permission_blocked?.length ?? 0) > 0;

  useEffect(() => {
    if (!browserEditable || user) return;
    const watchMacFocus = browser?.platform === "macos" && (browserMode === "local" || hasAttachPermissionBlock);
    const watchAttachFocus = configuredAttach !== "off";
    if (!watchMacFocus && !watchAttachFocus) return;
    // Refresh on focus so grants/revocations in System Settings or starting/stopping Chrome reflect automatically.
    const onFocus = () => loadBrowser();
    window.addEventListener("focus", onFocus);
    return () => window.removeEventListener("focus", onFocus);
  }, [browserEditable, user, browser?.platform, browserMode, hasAttachPermissionBlock, configuredAttach]);

  const saveBrowserAttach = async (value: BrowserAttachMode) => {
    if (!doc || doc.read_only || saving || configuredAttach === value) return;
    const nextText = withBrowserAttach(text, value);
    if (nextText === null) return;
    if (changed) {
      setText(nextText);
      setFileToggled(true);
      setFailure(null);
      return;
    }
    setSaving(true);
    setFailure(null);
    const startEpoch = editEpoch.current;
    try {
      const next = await saveConfigDocument(doc.revision, fileText(raw, nextText), scope);
      setDoc(next);
      if (editEpoch.current === startEpoch) {
        const savedText = editorText(next.text ?? "");
        setText(savedText);
        syncDraftsFromText(savedText);
      }
      setStage("edit");
      setOpened(new Set());
      toast({ id: "config-saved", tone: next.restart_required === true ? "warning" : "success", text: next.restart_required === true ? t.configSavedRestart : t.configSaved });
      onSaved();
      loadBrowser();
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "browser" });
    } finally {
      setSaving(false);
    }
  };

  const copyInspectUrl = async () => {
    const ok = await copyText("chrome://inspect/#remote-debugging");
    if (ok) toast({ id: "browser-inspect-copied", tone: "success", text: t.configBrowserAttachCopied });
  };

  const clipBookmarkletPending = clipInbox && !user && clipKeyState !== "ready";
  const bookmarkletHref = useMemo(
    () =>
      typeof window !== "undefined" && !clipBookmarkletPending
        ? buildBookmarkletHref(window.location.origin, clipInbox ? clipKey : null)
        : "javascript:void(0)",
    [clipInbox, clipKey, clipBookmarkletPending],
  );

  const applyCostLimit = () => {
    if (parsedCostDraft === null) {
      toast({ id: "config-cost-invalid", tone: "error", text: t.configLlmCostInvalid });
      return;
    }
    if (parsedCostDraft !== llmMaxCost) {
      void saveGeneralField("llm", "max_cost_per_document_usd", parsedCostDraft);
    }
  };

  const copyBookmarklet = async () => {
    if (clipBookmarkletPending) {
      if (clipKeyState === "error") loadClipKey();
      return;
    }
    const ok = await copyText(bookmarkletHref);
    if (ok) toast({ id: "browser-bookmarklet-copied", tone: "success", text: t.configBookmarkletCopied });
  };

  const exportBookmarkletHtml = () => {
    if (typeof window === "undefined") return;
    if (clipBookmarkletPending) {
      if (clipKeyState === "error") loadClipKey();
      return;
    }
    const html = buildBookmarkletHtml(window.location.origin, clipInbox ? clipKey : null, t.configBookmarkletLink);
    const blob = new Blob([html], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "markitai-bookmarklet.html";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 3000);
    toast({ id: "browser-bookmarklet-exported", tone: "success", text: t.configBookmarkletExported });
  };

  const hintBookmarkletDrag = () => {
    toast({ id: "browser-bookmarklet-drag", tone: "success", text: t.configBookmarkletDragHint });
  };

  const ackMacAuth = (targetPath: string) => {
    setMacAuthAck(targetPath);
    writeMacAuthAck(targetPath);
  };

  const recheckMacAuth = async () => {
    if (!browserEditable || user) return;
    const reqId = ++browserReqId.current;
    try {
      const next = await fetchBrowserSettings();
      if (!applyBrowserStatus(reqId, next)) return;
      if (next.app_management_status === "granted") {
        toast({ id: "browser-mac-auth-recheck", tone: "success", text: t.configBrowserMacAuthRecheckGranted });
      } else if (next.app_management_status === "denied") {
        toast({ id: "browser-mac-auth-recheck", tone: "warning", text: t.configBrowserMacAuthRecheckDenied(next.app_management_host) });
      }
    } catch (error) {
      toast({ id: "browser-mac-auth-recheck", tone: "error", text: describe(error).text });
    }
  };

  const saveBrowserPath = async (value: string | null) => {
    if (!doc || doc.read_only || saving) return;
    const normalized = value === null ? null : value.trim();
    if (normalized !== null && normalized.length === 0) return;
    const nextText = withBrowserExecutable(text, normalized);
    if (nextText === null) return;
    if (changed) {
      setText(nextText);
      setBrowserPathDraft(normalized ?? "");
      setBrowserModeDraft(normalized === null ? "managed" : "local");
      setFileToggled(true);
      setFailure(null);
      return;
    }
    setSaving(true);
    setFailure(null);
    const startEpoch = editEpoch.current;
    try {
      const next = await saveConfigDocument(doc.revision, fileText(raw, nextText), scope);
      setDoc(next);
      if (editEpoch.current === startEpoch) {
        setText(editorText(next.text ?? ""));
        setBrowserPathDraft(normalized ?? "");
        setBrowserModeDraft(normalized === null ? "managed" : "local");
      }
      setStage("edit");
      setOpened(new Set());
      const matchedApp =
        normalized !== null
          ? browser?.detected_apps.find((app) => app.app_path === normalized || app.executable_path === normalized)
          : undefined;
      const savedMessage =
        next.restart_required === true
          ? t.configSavedRestart
          : normalized !== null
            ? t.configBrowserLocalSavedToast(matchedApp?.name ?? shortenPath(normalized))
            : t.configSaved;
      toast({ id: "config-saved", tone: next.restart_required === true ? "warning" : "success", text: savedMessage });
      onSaved();
      loadBrowser();
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "browser" });
    } finally {
      setSaving(false);
    }
  };

  const pickBrowserMode = (mode: "managed" | "local") => {
    if (saving || installingBrowser || stage !== "edit" || configuredBrowser === "invalid") return;
    setFailure(null);
    if (mode === "managed") {
      setBrowserModeDraft("managed");
      if (configuredBrowser !== null) {
        void saveBrowserPath(null);
      }
      return;
    }
    setBrowserModeDraft("local");
    if (!browserPathDraft.trim()) {
      const first = browser?.detected_apps?.[0]?.app_path ?? "";
      if (first) setBrowserPathDraft(first);
    }
  };

  const handleInstallBrowser = async () => {
    if (installingBrowser || saving) return;
    setInstallingBrowser(true);
    setFailure(null);
    const reqId = ++browserReqId.current;
    try {
      const next = await installManagedBrowser();
      applyBrowserStatus(reqId, next);
      toast({ id: "browser-installed", tone: "success", text: t.configBrowserInstalledToast });
      onSaved();
    } catch (error) {
      const described = describe(error);
      setFailure({ ...described, stale: false, source: "browser" });
    } finally {
      setInstallingBrowser(false);
    }
  };

  const handleOpenAppManagement = async () => {
    if (openingAuth) return;
    setOpeningAuth(true);
    setFailure(null);
    try {
      await openAppManagementSettings();
      toast({ id: "browser-auth-opened", tone: "success", text: t.configBrowserMacAuthOpened });
    } catch (error) {
      const described = describe(error);
      setFailure({ ...described, stale: false, source: "browser" });
    } finally {
      setOpeningAuth(false);
    }
  };

  const handleOpenFullDiskAccess = async () => {
    if (openingDiskAuth) return;
    setOpeningDiskAuth(true);
    setFailure(null);
    try {
      await openFullDiskAccessSettings();
      toast({ id: "browser-disk-auth-opened", tone: "success", text: t.configBrowserAttachPermOpened });
    } catch (error) {
      const described = describe(error);
      setFailure({ ...described, stale: false, source: "browser" });
    } finally {
      setOpeningDiskAuth(false);
    }
  };

  const recheckAttach = async () => {
    if (!browserEditable || user) return;
    const reqId = ++browserReqId.current;
    try {
      const next = await fetchBrowserSettings();
      if (!applyBrowserStatus(reqId, next)) return;
      if (next.live_browsers && next.live_browsers.length > 0) {
        const summary = next.live_browsers.map((b) => `${b.name} (:${b.port})`).join(", ");
        toast({ id: "browser-attach-recheck", tone: "success", text: t.configBrowserAttachRecheckFound(summary) });
      } else if (next.attach_permission_blocked && next.attach_permission_blocked.length > 0) {
        toast({
          id: "browser-attach-recheck",
          tone: "warning",
          text:
            next.platform === "macos"
              ? t.configBrowserAttachRecheckBlocked(next.app_management_host)
              : t.configBrowserAttachRecheckBlockedFs(next.attach_permission_blocked.join(" / ")),
        });
      } else {
        toast({ id: "browser-attach-recheck", tone: "warning", text: t.configBrowserAttachRecheckNone });
      }
    } catch (error) {
      toast({ id: "browser-attach-recheck", tone: "error", text: describe(error).text });
    }
  };

  const showHeadPath = !user && (Boolean(loadError) || !doc || doc.text === null);
  const head = (
    <div class="page-head config-head">
      <div>
        <h1 id="config-title">{t.navConfig}</h1>
        {doc && showHeadPath && (
          <p class="config-path">
            {doc.path && <code title={doc.path}>{shortenPath(doc.path)}</code>}
            {!doc.exists && <span class="config-new"> · {t.configAbsent}</span>}
          </p>
        )}
        {user && <p class="config-path">{t.userConfigSubtitle}</p>}
      </div>
    </div>
  );

  if (loadError) {
    return (
      <section class="settings-page" aria-labelledby="config-title">
        {head}
        <StateBlock icon="WarningCircle" title={t.configLoadFailed} text={describe(loadError).text} secondary={{ label: t.retryLoad, run: load }} tone="error" />
      </section>
    );
  }
  if (!doc) {
    return (
      <section class="settings-page" aria-labelledby="config-title">
        {head}
        <p class="pane-note">{t.loading}</p>
      </section>
    );
  }
  if (doc.text === null) {
    return (
      <section class="settings-page" aria-labelledby="config-title">
        {head}
        <StateBlock icon="WarningCircle" title={t.configUnreadableTitle} text={user ? t.userConfigUnreadable : t.configUnreadableText(doc.problem ?? "")} secondary={{ label: t.retryLoad, run: load }} tone="error" />
      </section>
    );
  }

  const canResetDefaults = useMemo(
    () =>
      !doc?.read_only &&
      hasNonDefaultConfigPageSettings(changed ? original : text, {
        openWebPageMode,
        relayAutoFallback,
        desktopRelay,
      }),
    [doc?.read_only, changed, original, text, openWebPageMode, relayAutoFallback, desktopRelay],
  );

  const handleResetDefaults = async (): Promise<boolean> => {
    if (!doc || doc.read_only || saving) return false;
    const baseText = resetConfigPageDefaults(text) ?? resetConfigPageDefaults(original);
    if (baseText === null) return false;
    const serverNeedsWrite = baseText !== original;
    setSaving(true);
    setFailure(null);
    const startEpoch = editEpoch.current;
    try {
      let restartRequired = false;
      if (serverNeedsWrite) {
        const next = await saveConfigDocument(doc.revision, fileText(raw, baseText), scope);
        setDoc(next);
        restartRequired = next.restart_required === true;
        if (editEpoch.current === startEpoch) {
          const savedText = editorText(next.text ?? "");
          setText(savedText);
          syncDraftsFromText(savedText);
        }
      } else if (changed && editEpoch.current === startEpoch) {
        setText(original);
        syncDraftsFromText(original);
      }
      if (desktopRelay && onOpenWebPageModeChange && openWebPageMode !== "in_app") {
        onOpenWebPageModeChange("in_app");
      }
      if (desktopRelay && onRelayAutoFallbackChange && !relayAutoFallback) {
        onRelayAutoFallbackChange(true);
      }
      if (macAuthAck) {
        setMacAuthAck("");
        writeMacAuthAck("");
      }
      setStage("edit");
      setOpened(new Set());
      toast({
        id: "config-reset",
        tone: restartRequired ? "warning" : "success",
        text: restartRequired ? t.configSavedRestart : t.configResetDone,
      });
      if (serverNeedsWrite) {
        onSaved();
        loadBrowser();
      }
      return true;
    } catch (error) {
      const stale = error instanceof ApiError && error.status === 409 && (error.reason === "stale_revision" || error.reason === "config_changed");
      const described = describe(error);
      setFailure({ ...described, stale, source: "file" });
      return false;
    } finally {
      setSaving(false);
    }
  };

  const showGeneral = retentionEditable && !user && !doc.read_only;
  const fileOpen = user || (fileToggled ?? !showGeneral);

  const renderFailure = (source: "retention" | "general" | "browser" | "file") =>
    failure && failure.source === source ? (
      <div class="config-failure" role="alert">
        <p class="line-error">{failure.stale ? (user ? t.userConfigStale : t.configStale) : failure.text}</p>
        {failure.detail && !failure.stale && <p class="config-detail">{failure.detail}</p>}
        {failure.stale && (
          <button type="button" class="btn btn-sm" onClick={load}>
            {user ? t.userConfigReload : t.configReloadFile}
          </button>
        )}
      </div>
    ) : null;

  const fileContent = (
    <>
      {user && <p class="config-note">{t.userConfigNote}</p>}
      {doc.read_only && <p class="config-note is-warn">{t.configReadOnly}</p>}
      {doc.masked > 0 && <p class="config-note">{user ? t.userConfigMasked(doc.masked) : t.configMasked(doc.masked)}</p>}
      {(layout.kind === "crlf" || layout.kind === "cr") && <p class="config-note">{t.configEndings(layout.kind === "crlf" ? "CRLF" : "CR")}</p>}
      {layout.kind === "mixed" && <p class="config-note">{t.configEndingsMixed(layout.counts, layout.newline === "\r\n" ? "CRLF" : layout.newline === "\n" ? "LF" : "CR")}</p>}
      {layout.bom && <p class="config-note">{t.configBom}</p>}
      {stage === "edit" ? (
        <div class="config-editor">
          <label class="sr-only" for="config-text">
            {user ? t.userConfigEditorLabel : t.configEditorLabel}
          </label>
          <div class="config-code">
            <JsonHighlight text={text} editor={editor} />
            <textarea
              ref={editor}
              id="config-text"
              value={text}
              spellcheck={false}
              autoComplete="off"
              autoCapitalize="off"
              wrap="off"
              readOnly={doc.read_only || saving}
              aria-invalid={problem !== null || undefined}
              aria-describedby="config-check"
              onInput={(event) => {
                editEpoch.current += 1;
                setText(event.currentTarget.value);
                setFailure(null);
              }}
            />
          </div>
        </div>
      ) : (
        <div class="config-review">
          <h3 ref={reviewHeading} class="group-title" tabIndex={-1}>
            {t.configReviewTitle}
          </h3>
          {diff?.kind === "rows" ? (
            <div class="diff config-diff" aria-label={t.configReviewTitle}>
              <p class="doc-meta diff-meta">
                {user ? t.userConfigName : "config.json"} · +{diff.added} -{diff.removed}
              </p>
              {foldRows(diff.rows).map((segment, index) =>
                segment.kind === "rows" || opened.has(index) ? (
                  <DiffRows key={index} rows={segment.rows} marks={{ add: t.diffAdded, del: t.diffRemoved }} />
                ) : (
                  <button key={index} type="button" class="diff-fold" onClick={() => setOpened((previous) => new Set(previous).add(index))}>
                    <Icon name="CaretDown" size={13} />
                    {t.configFold(segment.rows.length)}
                  </button>
                ),
              )}
            </div>
          ) : (
            <p class="pane-note">{t.diffTooLarge}</p>
          )}
        </div>
      )}
      {renderFailure("file")}
      {(stage === "edit" || !doc.read_only) && (
        <div class={stage === "edit" ? "config-actions is-foot" : "config-actions"}>
          {stage === "edit" && (
            <p
              id="config-check"
              class={problem ? "config-check is-error" : !doc.exists && !changed ? "config-check is-muted" : "config-check"}
              aria-live="polite"
            >
              <Icon name={problem ? "WarningCircle" : !doc.exists && !changed ? "Info" : "Check"} size={14} />
              <span>{problem ?? (!doc.exists && !changed ? t.configNotCreatedHint : changed ? t.configValidChanged : t.configValid)}</span>
            </p>
          )}
          {doc.read_only ? null : stage === "edit" ? (
            <>
              <button type="button" class="btn" disabled={!changed} onClick={() => (setText(original), setFailure(null))}>
                {t.configDiscard}
              </button>
              <button type="button" class="btn btn-primary config-review-btn" disabled={!changed || problem !== null} onClick={() => setStage("review")}>
                {t.configReview}
              </button>
            </>
          ) : (
            <>
              <button type="button" class="btn" onClick={() => (setStage("edit"), requestAnimationFrame(() => editor.current?.focus()))}>
                {t.configBackToEdit}
              </button>
              <button type="button" class="btn btn-primary" disabled={saving} aria-busy={saving || undefined} onClick={() => void save()}>
                {saving ? t.saving : t.configSave}
              </button>
            </>
          )}
        </div>
      )}
    </>
  );

  if (user) {
    return (
      <section class="settings-page config-page" aria-labelledby="config-title">
        {head}
        <div class="settings-body">{fileContent}</div>
      </section>
    );
  }

  return (
    <section class="settings-page config-page" aria-labelledby="config-title">
      {head}
      <div class="settings-body config-sections">
        {showGeneral && (
          <>
            <section class="config-section config-general" aria-labelledby="config-general-title">
              <h2 id="config-general-title" class="group-title">
                {t.configGeneralTitle}
              </h2>
              <div class="config-card">
                <div class="setting config-update-row">
                  <div class="setting-copy">
                    <h3 id="config-update-check-label">{t.configUpdateCheckTitle}</h3>
                    <p>{t.configUpdateCheckDesc}</p>
                  </div>
                  <div class="config-update-controls">
                    {updateCheckAction && (
                      <button
                        type="button"
                        class="btn config-update-btn"
                        disabled={updateCheckAction.disabled}
                        aria-busy={updateCheckAction.checking || undefined}
                        title={updateCheckAction.title}
                        onClick={updateCheckAction.run}
                      >
                        {updateCheckAction.checking ? <span class="spinner" aria-hidden="true" /> : <Icon name="ArrowClockwise" size={14} />}
                        <span>{updateCheckAction.checking ? t.updChecking : t.configUpdateCheckNow}</span>
                      </button>
                    )}
                    <div class="choice" role="radiogroup" aria-labelledby="config-update-check-label">
                      {(
                        [
                          [true, t.configUpdateCheckOn],
                          [false, t.configUpdateCheckOff],
                        ] as const
                      ).map(([enabled, label]) => (
                        <button
                          key={String(enabled)}
                          type="button"
                          role="radio"
                          aria-checked={updateCheck === enabled}
                          class={updateCheck === enabled ? "is-on" : undefined}
                          disabled={saving || stage !== "edit" || updateCheck === "invalid"}
                          onClick={() => updateCheck !== enabled && void saveGeneralField("update", "check", enabled)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                <div class="setting config-retention">
                  <div class="setting-copy">
                    <h3 id="config-retention-label">{t.configRetentionTitle}</h3>
                    <p>{t.configRetentionDesc}</p>
                  </div>
                  <div class="config-retention-control">
                    <div class="choice" role="radiogroup" aria-labelledby="config-retention-label">
                      {RETENTION_CHOICES.map((option) => (
                        <button
                          key={option === null ? "forever" : String(option)}
                          type="button"
                          role="radio"
                          aria-checked={retention === option}
                          class={retention === option ? "is-on" : undefined}
                          disabled={saving || stage !== "edit" || retention === "invalid"}
                          onClick={() => void pickRetention(option)}
                        >
                          {option === null ? t.configRetentionForever : t.configRetentionDays(option)}
                        </button>
                      ))}
                    </div>
                    {typeof retention === "number" && !RETENTION_CHOICES.includes(retention) && (
                      <span class="config-retention-custom">{t.configRetentionCustom(retention)}</span>
                    )}
                  </div>
                </div>
              </div>
              {renderFailure("retention")}
            </section>
            <section class="config-section config-safety" aria-labelledby="config-safety-title">
              <h2 id="config-safety-title" class="group-title">
                {t.configConversionSafetyTitle}
              </h2>
              <div class="config-card">
                <div class="setting">
                  <div class="setting-copy">
                    <h3 id="config-remote-consent-label">{t.configRemoteConsentTitle}</h3>
                    <p>{t.configRemoteConsentDesc}</p>
                  </div>
                  <div class="choice" role="radiogroup" aria-labelledby="config-remote-consent-label">
                    {(
                      [
                        ["unset", t.configRemoteConsentDefault],
                        ["always", t.configRemoteConsentAlways],
                        ["ask", t.configRemoteConsentAsk],
                        ["never", t.configRemoteConsentNever],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        role="radio"
                        aria-checked={remoteConsent === mode}
                        class={remoteConsent === mode ? "is-on" : undefined}
                        disabled={saving || stage !== "edit" || remoteConsent === "invalid"}
                        onClick={() => remoteConsent !== mode && void saveGeneralField("fetch", "remote_consent", mode === "unset" ? undefined : mode)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
                <div class="setting">
                  <div class="setting-copy">
                    <h3 id="config-llm-failure-label">{t.configLlmFailureTitle}</h3>
                    <p>{t.configLlmFailureDesc}</p>
                  </div>
                  <div class="choice" role="radiogroup" aria-labelledby="config-llm-failure-label">
                    {(
                      [
                        ["fallback", t.configLlmFailureFallback],
                        ["fail", t.configLlmFailureFail],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        role="radio"
                        aria-checked={llmOnFailure === mode}
                        class={llmOnFailure === mode ? "is-on" : undefined}
                        disabled={saving || stage !== "edit" || llmOnFailure === "invalid"}
                        onClick={() => llmOnFailure !== mode && void saveGeneralField("llm", "on_failure", mode)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
                <div class="setting">
                  <div class="setting-copy">
                    <h3 id="config-llm-cost-label">{t.configLlmCostTitle}</h3>
                    <p>{t.configLlmCostDesc}</p>
                  </div>
                  <div class="config-cost-control">
                    <label class="sr-only" for={costInputId}>
                      {t.configLlmCostLabel}
                    </label>
                    <div class={parsedCostDraft === null ? "config-cost-field is-invalid" : "config-cost-field"}>
                      <span class="config-cost-prefix" aria-hidden="true">
                        $
                      </span>
                      <input
                        id={costInputId}
                        type="number"
                        min="0"
                        step="1"
                        inputMode="decimal"
                        class="config-cost-input"
                        value={costDraft}
                        aria-invalid={parsedCostDraft === null || undefined}
                        disabled={saving || stage !== "edit" || llmMaxCost === "invalid"}
                        onInput={(event) => {
                          setCostDraft(event.currentTarget.value);
                          setFailure(null);
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Enter") {
                            event.preventDefault();
                            applyCostLimit();
                          }
                        }}
                      />
                    </div>
                    <button
                      type="button"
                      class="btn btn-primary config-cost-apply"
                      disabled={saving || stage !== "edit" || llmMaxCost === "invalid" || parsedCostDraft === llmMaxCost}
                      onClick={applyCostLimit}
                    >
                      {t.configLlmCostApply}
                    </button>
                  </div>
                </div>
                <div class="setting">
                  <div class="setting-copy">
                    <h3 id="config-pdf-sanitize-label">{t.configPdfSanitizeTitle}</h3>
                    <p>{t.configPdfSanitizeDesc}</p>
                  </div>
                  <div class="choice" role="radiogroup" aria-labelledby="config-pdf-sanitize-label">
                    {(
                      [
                        ["off", t.configPdfSanitizeOff],
                        ["warn", t.configPdfSanitizeWarn],
                        ["remove", t.configPdfSanitizeRemove],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        role="radio"
                        aria-checked={pdfSanitize === mode}
                        class={pdfSanitize === mode ? "is-on" : undefined}
                        disabled={saving || stage !== "edit" || pdfSanitize === "invalid"}
                        onClick={() => pdfSanitize !== mode && void saveGeneralField("security", "pdf_sanitize", mode)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              {renderFailure("general")}
            </section>
          </>
        )}
        <section class="config-section config-browser-section" aria-labelledby="config-browser-section-title">
          <h2 id="config-browser-section-title" class="group-title">
            {t.configBrowserSectionTitle}
          </h2>
          <div class="config-card">
            {showGeneral && browserEditable && (
              <>
                <div class="setting config-browser">
                    <div class="config-browser-head">
                      <div class="setting-copy">
                        <h3 id="config-browser-label">{t.configBrowserTitle}</h3>
                        <p>{t.configBrowserDesc}</p>
                      </div>
                      {!browserEnvOverride && (
                        <div class="choice" role="radiogroup" aria-labelledby="config-browser-label">
                          <button
                            type="button"
                            role="radio"
                            aria-checked={browserMode === "managed"}
                            class={browserMode === "managed" ? "is-on" : undefined}
                            disabled={saving || installingBrowser || stage !== "edit" || configuredBrowser === "invalid"}
                            onClick={() => pickBrowserMode("managed")}
                          >
                            {t.configBrowserModeManaged}
                          </button>
                          <button
                            type="button"
                            role="radio"
                            aria-checked={browserMode === "local"}
                            class={browserMode === "local" ? "is-on" : undefined}
                            disabled={saving || installingBrowser || stage !== "edit" || configuredBrowser === "invalid"}
                            onClick={() => pickBrowserMode("local")}
                          >
                            {t.configBrowserModeLocal}
                          </button>
                        </div>
                      )}
                    </div>
                    {browser && (
                      <div class="config-browser-panel">
                      {browserEnvOverride ? (
                        <div class="config-browser-status">
                          <Icon name={browser.available ? "Info" : "WarningCircle"} size={15} />
                          <span>
                            {t.configBrowserEnvOverride} <code>{browser.configured_path}</code>
                          </span>
                        </div>
                      ) : browserMode === "managed" ? (
                        browser.managed_installed || (browser.available && browser.source === "system") ? (
                          <div class="config-browser-managed-row">
                            <div class="config-browser-status is-ready">
                              <Icon name="Check" size={15} />
                              <span>
                                {browser.managed_installed ? t.configBrowserReadyManaged : t.configBrowserReadySystem}
                                {(browser.managed_path || browser.executable) && (
                                  <>
                                    {" "}
                                    <code title={browser.managed_path ?? browser.executable ?? undefined}>
                                      {shortenPath(browser.managed_path ?? browser.executable ?? "")}
                                    </code>
                                  </>
                                )}
                              </span>
                            </div>
                          </div>
                        ) : (
                          <div class="config-browser-managed-row">
                            <div class="config-browser-status">
                              <Icon name="Info" size={15} />
                              <span>
                                {browser.platform === "macos"
                                  ? t.configBrowserNotInstalledMac
                                  : t.configBrowserNotInstalled}
                              </span>
                            </div>
                            {browser.can_install_managed && (
                              <button
                                type="button"
                                class="btn btn-primary btn-sm"
                                disabled={installingBrowser || saving}
                                aria-busy={installingBrowser || undefined}
                                onClick={() => void handleInstallBrowser()}
                              >
                                <Icon name="DownloadSimple" size={14} />
                                {installingBrowser ? t.configBrowserInstallingBtn : t.configBrowserInstallBtn}
                              </button>
                            )}
                          </div>
                        )
                      ) : (
                        <div class="config-browser-local">
                          <div class="config-browser-local-row">
                            {browser.detected_apps.length > 1 ? (
                              <select
                                class="config-browser-select"
                                aria-label={t.configBrowserDetectedApps}
                                value={
                                  browser.detected_apps.find(
                                    (app) => browserPathDraft.trim() === app.app_path || browserPathDraft.trim() === app.executable_path,
                                  )?.app_path ?? "__custom__"
                                }
                                disabled={saving || stage !== "edit" || configuredBrowser === "invalid"}
                                onChange={(event) => {
                                  const picked = event.currentTarget.value;
                                  if (picked !== "__custom__") void saveBrowserPath(picked);
                                }}
                              >
                                {browser.detected_apps.map((app) => (
                                  <option key={app.app_path} value={app.app_path}>
                                    {app.name}
                                  </option>
                                ))}
                                <option value="__custom__">{t.configBrowserCustomOption}</option>
                              </select>
                            ) : browser.detected_apps.length === 1 &&
                              browserPathDraft.trim() !== browser.detected_apps[0]!.app_path &&
                              browserPathDraft.trim() !== browser.detected_apps[0]!.executable_path ? (
                              <button
                                type="button"
                                class="btn config-browser-chip"
                                title={browser.detected_apps[0]!.app_path}
                                disabled={saving || stage !== "edit"}
                                onClick={() => void saveBrowserPath(browser.detected_apps[0]!.app_path)}
                              >
                                {t.configBrowserUseDetected(browser.detected_apps[0]!.name)}
                              </button>
                            ) : null}
                            <div class="config-browser-input-row">
                              <label class="sr-only" for={browserPathId}>
                                {t.configBrowserPathLabel}
                              </label>
                              <input
                                id={browserPathId}
                                type="text"
                                class="config-browser-input"
                                value={browserPathDraft}
                                placeholder={browser.platform === "macos" ? t.configBrowserPathPlaceholderMac : t.configBrowserPathPlaceholder}
                                disabled={saving || stage !== "edit" || configuredBrowser === "invalid"}
                                onInput={(event) => {
                                  setBrowserPathDraft(event.currentTarget.value);
                                  setFailure(null);
                                }}
                                onKeyDown={(event) => {
                                  if (event.key === "Enter") {
                                    event.preventDefault();
                                    void saveBrowserPath(browserPathDraft);
                                  }
                                }}
                              />
                              <button
                                type="button"
                                class="btn btn-primary config-browser-apply"
                                disabled={
                                  saving ||
                                  stage !== "edit" ||
                                  configuredBrowser === "invalid" ||
                                  !browserPathDraft.trim() ||
                                  browserPathDraft.trim() === configuredBrowser
                                }
                                onClick={() => void saveBrowserPath(browserPathDraft)}
                              >
                                {t.configBrowserPathApply}
                              </button>
                            </div>
                          </div>
                        </div>
                      )}
                      {browser.problem && (
                        <p class="config-browser-problem" role="alert">
                          <Icon name="WarningCircle" size={14} />
                          <span>
                            {t.configBrowserProblem} {browser.problem}
                          </span>
                        </p>
                      )}
                      {(() => {
                        const macTarget = (browserPathDraft.trim() || (typeof configuredBrowser === "string" ? configuredBrowser : "")).trim();
                        const targetsMacApp =
                          browser.platform === "macos" &&
                          (browser.is_app_bundle ||
                            (browserMode === "local" && (looksLikeMacAppBundle(browserPathDraft) || looksLikeMacAppBundle(typeof configuredBrowser === "string" ? configuredBrowser : null))));
                        if (!targetsMacApp) return null;
                        const macStatus = browser.app_management_status;
                        if (macStatus === "granted" && !browser.problem) return null;
                        const knownDenied = macStatus === "denied";
                        const acked = !knownDenied && !browser.problem && Boolean(macTarget) && macAuthAck === macTarget;
                        if (acked) return null;
                        return (
                          <div class={browser.problem ? "config-browser-auth is-warn" : "config-browser-auth"}>
                            <div class="config-browser-auth-copy">
                              <p class="config-browser-auth-title">
                                <Icon name={browser.problem ? "Warning" : "Info"} size={14} />
                                {knownDenied ? t.configBrowserMacAuthDeniedTitle : t.configBrowserMacAuthTitle}
                              </p>
                              <p class="config-browser-auth-desc">
                                {knownDenied ? t.configBrowserMacAuthDeniedDesc(browser.app_management_host) : t.configBrowserMacAuthDesc}
                              </p>
                            </div>
                            <div class="config-browser-auth-actions">
                              {knownDenied ? (
                                <button type="button" class="btn btn-sm" disabled={saving} onClick={() => void recheckMacAuth()}>
                                  {t.configBrowserAttachRefresh}
                                </button>
                              ) : (
                                !browser.problem &&
                                macTarget && (
                                  <button type="button" class="btn btn-sm" onClick={() => ackMacAuth(macTarget)}>
                                    {t.configBrowserMacAuthAck}
                                  </button>
                                )
                              )}
                              {browser.can_open_app_management && (
                                <button
                                  type="button"
                                  class="btn btn-sm"
                                  disabled={openingAuth}
                                  onClick={() => void handleOpenAppManagement()}
                                >
                                  {t.configBrowserMacAuthBtn}
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })()}
                    </div>
                  )}
                  </div>
                  {browser && (
                    <>
                      <div class="setting config-browser">
                        <div class="config-browser-attach-head">
                          <div class="setting-copy">
                            <h3>{t.configBrowserAttachTitle}</h3>
                            <p>{t.configBrowserAttachDesc}</p>
                          </div>
                          {!doc.read_only && (
                            <div class="choice" role="radiogroup" aria-label={t.configBrowserAttachTitle}>
                              {(
                                [
                                  ["off", t.configBrowserAttachOff],
                                  ["fallback", t.configBrowserAttachFallback],
                                  ["always", t.configBrowserAttachAlways],
                                ] as const
                              ).map(([mode, label]) => (
                                <button
                                  key={mode}
                                  type="button"
                                  role="radio"
                                  aria-checked={configuredAttach === mode}
                                  class={configuredAttach === mode ? "is-on" : undefined}
                                  disabled={saving || stage !== "edit" || configuredAttach === "invalid"}
                                  onClick={() => void saveBrowserAttach(mode)}
                                >
                                  {label}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                        {(configuredAttach === "fallback" || configuredAttach === "always") && (
                          browser.live_browsers && browser.live_browsers.length > 0 ? (
                            <div class="config-browser-attach-status">
                              <div class="config-browser-status is-ready">
                                <Icon name="Check" size={15} />
                                <span>
                                  {t.configBrowserAttachDetected(
                                    browser.live_browsers.map((b) => `${b.name} (:${b.port})`).join(", "),
                                  )}
                                </span>
                              </div>
                              <div class="config-browser-attach-actions">
                                <button type="button" class="btn btn-sm" disabled={saving} onClick={() => void recheckAttach()}>
                                  {t.configBrowserAttachRefresh}
                                </button>
                              </div>
                            </div>
                          ) : browser.attach_permission_blocked && browser.attach_permission_blocked.length > 0 ? (
                            <div class="config-browser-auth is-warn">
                              <div class="config-browser-auth-copy">
                                <p class="config-browser-auth-title">
                                  <Icon name="Warning" size={14} />
                                  {browser.platform === "macos"
                                    ? browser.attach_port_open
                                      ? t.configBrowserAttachPermPortTitle
                                      : t.configBrowserAttachPermTitle
                                    : browser.attach_port_open
                                      ? t.configBrowserAttachPermFsPortTitle
                                      : t.configBrowserAttachPermFsTitle}
                                </p>
                                <p class="config-browser-auth-desc">
                                  {browser.platform === "macos"
                                    ? browser.attach_port_open
                                      ? t.configBrowserAttachPermPortDesc(
                                          browser.attach_permission_blocked.join(" / "),
                                          browser.app_management_host,
                                        )
                                      : t.configBrowserAttachPermDesc(
                                          browser.attach_permission_blocked.join(" / "),
                                          browser.app_management_host,
                                        )
                                    : t.configBrowserAttachPermFsDesc(browser.attach_permission_blocked.join(" / "))}
                                </p>
                              </div>
                              <div class="config-browser-auth-actions">
                                <button type="button" class="btn btn-sm" onClick={() => void copyInspectUrl()}>
                                  {t.configBrowserAttachCopyUrl}
                                </button>
                                <button type="button" class="btn btn-sm" disabled={saving} onClick={() => void recheckAttach()}>
                                  {t.configBrowserAttachRefresh}
                                </button>
                                {browser.platform === "macos" && browser.can_open_full_disk_access && (
                                  <button
                                    type="button"
                                    class="btn btn-sm"
                                    disabled={openingDiskAuth}
                                    onClick={() => void handleOpenFullDiskAccess()}
                                  >
                                    {t.configBrowserAttachPermBtn}
                                  </button>
                                )}
                              </div>
                            </div>
                          ) : (
                            <div class="config-browser-attach-status">
                              <div class="config-browser-status">
                                <Icon name="Info" size={15} />
                                <span>{t.configBrowserAttachNotFound}</span>
                              </div>
                              <div class="config-browser-attach-actions">
                                <button type="button" class="btn btn-sm" onClick={() => void copyInspectUrl()}>
                                  {t.configBrowserAttachCopyUrl}
                                </button>
                                <button type="button" class="btn btn-sm" disabled={saving} onClick={() => void recheckAttach()}>
                                  {t.configBrowserAttachRefresh}
                                </button>
                              </div>
                            </div>
                          )
                        )}
                      </div>
                    </>
                  )}
              </>
            )}
            {desktopRelay && (
              <>
                {onOpenWebPageModeChange && (
                  <div class="setting">
                    <div class="setting-copy">
                      <h3>{t.configOpenWebPageTitle}</h3>
                      <p>{t.configOpenWebPageDesc}</p>
                    </div>
                    <div class="choice" role="radiogroup" aria-label={t.configOpenWebPageTitle}>
                      {(
                        [
                          ["in_app", t.configOpenWebPageInApp],
                          ["system", t.configOpenWebPageSystem],
                        ] as const
                      ).map(([mode, label]) => (
                        <button
                          key={mode}
                          type="button"
                          role="radio"
                          aria-checked={openWebPageMode === mode}
                          class={openWebPageMode === mode ? "is-on" : undefined}
                          onClick={() => onOpenWebPageModeChange(mode)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                {onRelayAutoFallbackChange && (
                  <div class="setting">
                    <div class="setting-copy">
                      <h3 id="config-relay-autofallback-label">{t.configRelayAutoFallbackTitle}</h3>
                      <p>{t.configRelayAutoFallbackDesc}</p>
                    </div>
                    <div class="choice" role="radiogroup" aria-labelledby="config-relay-autofallback-label">
                      {(
                        [
                          [true, t.configRelayAutoFallbackOn],
                          [false, t.configRelayAutoFallbackOff],
                        ] as const
                      ).map(([enabled, label]) => (
                        <button
                          key={String(enabled)}
                          type="button"
                          role="radio"
                          aria-checked={relayAutoFallback === enabled}
                          class={relayAutoFallback === enabled ? "is-on" : undefined}
                          onClick={() => relayAutoFallback !== enabled && onRelayAutoFallbackChange(enabled)}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
                <div class="setting config-relay-session">
                <div class="config-browser-attach-head">
                  <div class="setting-copy">
                    <h3>{t.configRelaySessionTitle}</h3>
                    <p>{t.configRelaySessionDesc}</p>
                  </div>
                  <div class="config-browser-attach-actions">
                    {onOpenCookieImport && (
                      <button type="button" class="btn btn-sm" onClick={() => onOpenCookieImport(undefined)}>
                        <Icon name="Key" size={14} />
                        {t.configRelaySessionImportBtn}
                      </button>
                    )}
                    <button type="button" class="btn btn-sm" onClick={() => openDesktopRelay()}>
                      <Icon name="Globe" size={14} />
                      {t.configRelaySessionOpenBtn}
                    </button>
                  </div>
                </div>
                {relayDomainRows.length > 0 &&
                  (() => {
                    const collapsible = relayDomainRows.length > RELAY_LIST_COLLAPSE_THRESHOLD;
                    const visible = !collapsible || relayListOpen;
                    return (
                      <div class={collapsible ? "config-relay-box is-collapsible" : "config-relay-box"}>
                        {collapsible && (
                          <button
                            type="button"
                            class={relayListOpen ? "config-relay-toggle is-open" : "config-relay-toggle"}
                            aria-expanded={relayListOpen}
                            aria-controls={relayListOpen ? relayListId : undefined}
                            onClick={() => setRelayListOpen((open) => !open)}
                          >
                            <span class="config-relay-toggle-text">{t.configRelaySessionSummary(relayDomainRows.length)}</span>
                            <span class="config-relay-toggle-action">
                              <span>{relayListOpen ? t.configFileCollapse : t.configFileExpand}</span>
                              <Icon name="CaretDown" size={13} />
                            </span>
                          </button>
                        )}
                        {visible && (
                          <ul id={collapsible ? relayListId : undefined} class="config-relay-domains">
                            {relayDomainRows.map((entry) => (
                              <li key={entry.domain} class="config-relay-domain-row">
                                <span class="config-relay-domain-name">{entry.domain}</span>
                                <span class="config-relay-domain-meta">
                                  {entry.autoReuse && <span class="config-relay-tag">{t.configRelaySessionAutoTag}</span>}
                                  {entry.cookieCount > 0 && <span class="config-relay-count">{t.cookieImportCookieCount(entry.cookieCount)}</span>}
                                </span>
                                <button
                                  type="button"
                                  class="text-link config-relay-clear"
                                  disabled={clearingDomain === entry.domain}
                                  onClick={() => void handleClearRelayDomain(entry.domain)}
                                >
                                  {t.configRelaySessionClearBtn}
                                </button>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    );
                  })()}
                </div>
              </>
            )}
            <div class="setting">
              <div class="setting-copy">
                <h3>{t.configBookmarkletTitle}</h3>
                <p>{t.configBookmarkletDesc}</p>
              </div>
              <div class="config-browser-attach-actions">
                <a
                  class="btn btn-sm config-bookmarklet-link"
                  href={bookmarkletHref}
                  draggable={!clipBookmarkletPending}
                  aria-disabled={clipBookmarkletPending || undefined}
                  title={t.configBookmarkletDragHint}
                  onClick={(event) => {
                    event.preventDefault();
                    if (clipKeyState === "error") loadClipKey();
                    else if (!clipBookmarkletPending) hintBookmarkletDrag();
                  }}
                >
                  <Logo size={14} />
                  <span>{t.configBookmarkletLink}</span>
                </a>
                <button
                  type="button"
                  class="btn btn-sm"
                  disabled={clipKeyState === "loading"}
                  onClick={exportBookmarkletHtml}
                  title={t.configBookmarkletExportHint}
                >
                  <Icon name="DownloadSimple" size={14} />
                  {t.configBookmarkletExport}
                </button>
                <button type="button" class="btn btn-sm" disabled={clipKeyState === "loading"} onClick={() => void copyBookmarklet()}>
                  {t.configBookmarkletCopy}
                </button>
              </div>
            </div>
          </div>
          {renderFailure("browser")}
        </section>
        <section class="config-section config-file-section" aria-labelledby="config-file-title">
          <h2 id="config-file-title" class="group-title">
            {t.configFileTitle}
          </h2>
          <div class={fileOpen ? "config-file-card is-open" : "config-file-card"}>
            <button
              type="button"
              class="config-file-toggle"
              aria-expanded={fileOpen}
              aria-controls={fileOpen ? fileBodyId : undefined}
              onClick={() => setFileToggled(!fileOpen)}
            >
              <span class="config-file-icon" aria-hidden="true">
                <Icon name="FileCode" size={16} />
              </span>
              <span class="config-file-meta">
                <span class="config-file-path">
                  <code title={doc.path ?? undefined}>{doc.path ? shortenPath(doc.path) : "config.json"}</code>
                  {!doc.exists && <span class="config-new"> · {t.configAbsent}</span>}
                  {changed && !fileOpen && <span class="config-file-dirty"> · {t.configUnsavedHint}</span>}
                </span>
                <span class="config-file-desc">{doc.read_only ? t.configFileReadOnlyDesc : t.configFileDesc}</span>
              </span>
              <span class="config-file-action">
                <span>{fileOpen ? t.configFileCollapse : t.configFileExpand}</span>
                <Icon name="CaretDown" size={14} />
              </span>
            </button>
            {fileOpen && (
              <div id={fileBodyId} class="config-file-body">
                {fileContent}
              </div>
            )}
          </div>
        </section>
        {showGeneral && (
          <section class="config-section config-reset-section" aria-labelledby="config-reset-title">
            <div class="config-card">
              <div class="setting">
                <div class="setting-copy">
                  <h2 id="config-reset-title">{t.configResetTitle}</h2>
                  <p>{t.configResetDesc}</p>
                </div>
                <button
                  ref={resetButtonRef}
                  type="button"
                  class="btn btn-sm"
                  disabled={saving || stage !== "edit" || !canResetDefaults}
                  aria-haspopup="dialog"
                  aria-expanded={resetConfirmOpen}
                  onClick={() => setResetConfirmOpen((open) => !open)}
                >
                  <Icon name="ArrowCounterClockwise" size={14} />
                  {t.configResetBtn}
                </button>
              </div>
              <ConfirmPopover
                triggerLabel={t.configResetBtn}
                title={t.configResetConfirmTitle}
                description={t.configResetConfirmDesc}
                confirmLabel={t.configResetBtn}
                cancelLabel={t.cancel}
                busyLabel={t.configResetBusy}
                anchor={() => resetButtonRef.current}
                open={resetConfirmOpen}
                onClose={() => setResetConfirmOpen(false)}
                onConfirm={handleResetDefaults}
              />
            </div>
          </section>
        )}
      </div>
    </section>
  );
}

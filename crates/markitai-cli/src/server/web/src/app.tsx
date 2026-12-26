// The workbench: a sidebar shell around three views — Convert (`/`),
// Conversions (`/jobs`) and Settings (`/settings/…`). The Conversions view
// keeps the selected item and the open preview in its address, so reloads and
// Back return to them. Notices sit in the page, never over its buttons.
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "preact/hooks";
import { ApiError, claimClip, clearPrimed, documentPath, fetchBlob, fetchCapabilities, fetchOriginal, filePath, itemArchivePath, NetworkError, NoAnswerError, openClipStream, primeBoot, recordFetchAttempt, setItemAssets, setTicketDownloads } from "./api/client.ts";
import { EventStream, ReconnectBackoff } from "./api/events.ts";
import { confirmTokenPersistence, onTokenRotated, setToken } from "./api/token.ts";
import type { BuiltinBrowserAttemptCode, Capabilities, ConvertDefaultsView, JobOptions } from "./api/types.ts";
import { CloudflareDialog } from "./components/cloudflare-dialog.tsx";
import { CookieImportDialog } from "./components/cookie-import-dialog.tsx";
import { ConvertPage } from "./components/convert-page.tsx";
import { DropOverlay } from "./components/drop-overlay.tsx";
import { NoticeStack, type Note } from "./components/notes.tsx";
import { onToast, toast, withLead } from "./lib/toast.ts";
import { OptionsPanel } from "./components/options-panel.tsx";
import { Shell, useSidebar } from "./components/shell.tsx";
import type { PanelState } from "./components/conversions-page.tsx";
import { StateBlock } from "./components/state-block.tsx";
import { TokenDialog } from "./components/token-dialog.tsx";
import { UpdateCheck, UpdateEntry, UpdatePanel } from "./components/update.tsx";
import { UrlInput } from "./components/url-input.tsx";
import type { InspectorContext, ItemActionsApi, JobActionsApi, ShowItemsOptions } from "./components/inspector.tsx";
import { useCloudflareConsent } from "./hooks/use-cloudflare-consent.ts";
import { useConnectivity } from "./hooks/use-connectivity.ts";
import { useConversions } from "./hooks/use-conversions.ts";
import { COMPACT, useMedia } from "./hooks/use-media.ts";
import { invalidateOriginalStore } from "./hooks/use-original.ts";
import { takeUpdated, useUpdate } from "./hooks/use-update.ts";
import { detectLocale, dicts, loadLocale, storeLocale, type Locale } from "./i18n/index.ts";
import { apiErrorText, isSiteRefusal, itemErrorText } from "./i18n/errors.ts";
import { LANG_TAGS } from "./i18n/locale.ts";
import { versionLine } from "./lib/build.ts";
import { isFailed, isJobKey, jobKey, submissions, type Filter, type LabelWords } from "./lib/conversions.ts";
import { docsHome } from "./lib/docs.ts";
import { download } from "./lib/download.ts";
import { addStaged, oversized, removeStaged, type StagedSubmission, type Walked } from "./lib/files.ts";
import { basename, displayName, fmtBytes } from "./lib/format.ts";
import { useConvertDefaults } from "./hooks/use-convert-defaults.ts";
import { initialComposer, publicOptions, readRemembered, reconvertComposer, remember, resolveOptions, type Composer } from "./lib/options.ts";
import { prepareRetryBatch, retryBatchAnnouncement, retryOptions, submitRetryBatch } from "./lib/retry-batch.ts";
import { ADMIN_SECTIONS, DIALOG_ENTRY, entryOnly, listEntry, listQuery, ONLY_ENTRY, OPEN_MODE, parseListState, parseRoute, routePath, settingsSections, SUMMARY_ENTRY, type PaneMode, type Route } from "./lib/route.ts";
import { canRetry, waitingJobs, type SessionItem } from "./lib/session.ts";
import { hasUnsaved } from "./lib/unsaved.ts";
import { checkText, checkTitle, notesFor } from "./lib/update.ts";
import { hasDesktopUpdateBridge, resolveDesktopUpdateEvent, triggerDesktopCheck, triggerDesktopInstall, triggerDesktopRestart } from "./lib/desktop-update.ts";
import { focusDesktopWindow, isDesktopRelayAvailable, openDesktopRelay, packageCapturedHtml, parseCapturePayload } from "./lib/page-capture.ts";
import { addRelayDomains, decideSilentCaptureAction, extractBaseDomain, loadDesktopPrefs, readOpenWebPageMode, readRelayAutoFallback, readRelayDomains, shouldUseBrowserRetry, silentRelayCapture, writeOpenWebPageMode, writeRelayAutoFallback, type OpenWebPageMode } from "./lib/relay-session.ts";
import { dispatchSourcePageOpen } from "./lib/source-navigation.ts";
import {
  classifyInPlaceTerminal,
  createRelayOperationCoordinator,
  planAuthorizedRetryBatch,
  rerunFailureSignature,
  type InPlaceRetryTracker,
  type RelayIntent,
  type RelayStateDetail,
} from "./lib/relay-protocol.ts";
import { createRelayRun, type RelayRunOutcome, type RelayRunSnapshot } from "./lib/relay-run.ts";
import { parseUrls } from "./lib/urls.ts";

const DEFAULT_DOCS = "https://markitai.dev";
const DEFAULT_SOURCE = "https://github.com/Ynewtime/markitai";

const ATTEMPT_CODES: ReadonlySet<BuiltinBrowserAttemptCode> = new Set([
  "verification_required",
  "navigation_failed",
  "timeout",
  "cancelled",
  "empty",
  "too_large",
  "probe_failed",
  "extract_failed",
]);

function toAttemptCode(reason: string | undefined): BuiltinBrowserAttemptCode {
  if (reason && ATTEMPT_CODES.has(reason as BuiltinBrowserAttemptCode)) {
    return reason as BuiltinBrowserAttemptCode;
  }
  return "extract_failed";
}

interface Upload {
  loaded: number;
  total: number;
  /** When the browser finished sending the body; the service's answer is still due. */
  sentAt?: number;
}

/** How long a sent upload waits for the service's answer before it fails (a proxy
 * that holds the request gives up at about 100 s). */
const ANSWER_TIMEOUT_MS = 120_000;
/** Gateway answers that carry no reason of the service's own. */
const GATEWAY = new Set([502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 527, 530]);
/** A failed submission worth sending again as it is. */
const resendable = (error: unknown) =>
  error instanceof NetworkError || error instanceof NoAnswerError || (error instanceof ApiError && (error.status >= 500 || error.status === 408 || error.status === 429));

let noteSequence = 0;

/** How long a menu-triggered update busy toast may wait before auto-clearing. */
const CHECK_TIMEOUT_MS = 15_000;

export function compareSemver(a: string, b: string): number {
  const clean = (v: string) => v.trim().replace(/^v(?=\d)/i, "").split("+", 1)[0] ?? "";
  const splitPre = (v: string): [string, string] => {
    const dash = v.indexOf("-");
    return dash < 0 ? [v, ""] : [v.slice(0, dash), v.slice(dash + 1)];
  };
  const [aMain, aPre] = splitPre(clean(a));
  const [bMain, bPre] = splitPre(clean(b));
  const aParts = aMain.split(".").map((n) => Number.parseInt(n, 10) || 0);
  const bParts = bMain.split(".").map((n) => Number.parseInt(n, 10) || 0);
  const len = Math.max(aParts.length, bParts.length);
  for (let i = 0; i < len; i++) {
    const diff = (aParts[i] ?? 0) - (bParts[i] ?? 0);
    if (diff !== 0) return diff < 0 ? -1 : 1;
  }
  if (!aPre && bPre) return 1;
  if (aPre && !bPre) return -1;
  if (aPre && bPre) {
    const aIds = aPre.split(".");
    const bIds = bPre.split(".");
    const shared = Math.min(aIds.length, bIds.length);
    for (let i = 0; i < shared; i++) {
      const ai = aIds[i]!;
      const bi = bIds[i]!;
      if (ai === bi) continue;
      const aNum = /^\d+$/.test(ai);
      const bNum = /^\d+$/.test(bi);
      if (aNum && bNum) {
        const ta = ai.replace(/^0+(?=\d)/, "");
        const tb = bi.replace(/^0+(?=\d)/, "");
        if (ta.length !== tb.length) return ta.length < tb.length ? -1 : 1;
        return ta < tb ? -1 : 1;
      }
      if (aNum !== bNum) return aNum ? -1 : 1;
      return ai < bi ? -1 : 1;
    }
    if (aIds.length !== bIds.length) return aIds.length < bIds.length ? -1 : 1;
  }
  return 0;
}

// The browser caches evaluated modules. Keep the resolved value too, so a
// direct visit can render its page without a frame of fallback content.
function routeChunk<T>(load: () => Promise<T>) {
  let cached: T | null = null;
  const fetchChunk = async () => (cached ??= await load());
  function useChunk(active: boolean) {
    const [value, setValue] = useState<T | null>(() => cached);
    useLayoutEffect(() => {
      if (!active || value !== null) return;
      let current = true;
      void fetchChunk().then(
        (result) => {
          if (current) setValue(() => result);
        },
        () => undefined,
      );
      return () => {
        current = false;
      };
    }, [active, value]);
    return value;
  }
  return { fetchChunk, useChunk };
}

const settings = routeChunk(() => import("./chunks/settings.ts"));
const viewers = routeChunk(() => import("./chunks/viewers.ts"));

/** Start the route module and its data together. Give a local service one
 * short round trip to avoid a loading flash. A slow module or server never
 * holds back the shell longer than that. */
export function loadInitialPage() {
  const route = parseRoute(location.pathname);
  const ready = primeBoot(route.view === "settings" ? route.section : null);
  if (route.view !== "settings" && route.view !== "jobs") return;
  const code = (route.view === "settings" ? settings : viewers).fetchChunk();
  const deadline = new Promise<void>((resolve) => setTimeout(resolve, 80));
  return Promise.race([Promise.allSettled([code, ready]), deadline]);
}

export function App() {
  const [locale, setLocale] = useState<Locale>(() => detectLocale());
  const t = dicts[locale];
  const localeRef = useRef(locale);
  localeRef.current = locale;
  useEffect(() => {
    document.documentElement.lang = LANG_TAGS[locale];
  }, [locale]);
  const chooseLocale = useCallback((next: Locale) => {
    storeLocale(next);
    // A pack that cannot load leaves the choice stored and the page in its current language.
    void loadLocale(next).then(
      () => setLocale(next),
      () => undefined,
    );
  }, []);

  // ---- live region: settled items, copies, retries
  const [live, setLive] = useState("");
  const announce = useCallback((message: string) => setLive((previous) => (previous === message ? `${message} ` : message)), []);
  useEffect(() => setLive(""), [locale]);

  // ---- transient notices: regular toasts cap at MAX_NOTES; progress lives in a singleton slot (NoticeStack).
  const [notes, setNotes] = useState<Note[]>([]);
  const note = useCallback((next: Omit<Note, "id"> & { id?: string }) => {
    const id = next.id ?? `note-${++noteSequence}`;
    const entry = { ...next, id } as Note;
    setNotes((previous) => [...previous.filter((item) => item.id !== id), entry]);
    return id;
  }, []);
  const dismiss = useCallback((id: string) => setNotes((previous) => previous.filter((entry) => entry.id !== id)), []);
  // Notices raised by any page (a model test, a saved file) join the same stack.
  useEffect(
    () =>
      onToast((next) => {
        if ((next as { dismiss?: boolean }).dismiss) {
          if (next.id) dismiss(next.id);
        } else note(next);
      }),
    [note, dismiss],
  );

  // ---- service capabilities
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const versionInfo = useMemo(() => versionLine(caps), [caps]);
  const [unauthorized, setUnauthorized] = useState(false);
  const [authThrottled, setAuthThrottled] = useState<number | null>(null);
  const refreshCaps = useCallback((): Promise<"ok" | "unauthorized" | "throttled" | "error"> => {
    return fetchCapabilities().then(
      (value) => {
        if (value.access?.auth_required !== false) confirmTokenPersistence();
        setItemAssets(value.features?.item_assets === true);
        setTicketDownloads(value.features?.download_tickets === true);
        setCaps(value);
        setUnauthorized(false);
        setAuthThrottled(null);
        return "ok" as const;
      },
      (error: unknown) => {
        if (error instanceof ApiError && error.status === 401) {
          setUnauthorized(true);
          setAuthThrottled(null);
          return "unauthorized" as const;
        }
        if (error instanceof ApiError && error.status === 429 && error.reason === "auth_rate_limited") {
          setUnauthorized(true);
          setAuthThrottled(error.retryAfter ?? 60);
          return "throttled" as const;
        }
        return "error" as const;
      },
    );
  }, []);
  useLayoutEffect(() => {
    const onUnauthorized = () => {
      setUnauthorized(true);
      setAuthThrottled(null);
    };
    const onRateLimited = (event: Event) => {
      const detail = (event as CustomEvent<{ retryAfter?: number | null }>).detail;
      setUnauthorized(true);
      setAuthThrottled(detail?.retryAfter ?? 60);
    };
    window.addEventListener("markitai:unauthorized", onUnauthorized);
    window.addEventListener("markitai:rate-limited", onRateLimited);
    const stopRotated = onTokenRotated(() => {
      invalidateOriginalStore();
      setUnauthorized(false);
      setAuthThrottled(null);
      void refreshCaps();
      void conversionsRef.current.refresh();
      void conversionsRef.current.retryRestore();
    });
    return () => {
      window.removeEventListener("markitai:unauthorized", onUnauthorized);
      window.removeEventListener("markitai:rate-limited", onRateLimited);
      stopRotated();
    };
  }, [refreshCaps]);
  const llmReady = caps?.llm.routable === true;
  const maxItems = caps?.limits.max_job_items ?? 1000;
  const presets = caps?.preset_options;
  const features = caps?.features ?? null;
  // v1.13: a user token converts and sees its own conversions; settings are the admin's.
  const role = caps?.access?.role ?? "admin";
  // v1.15: a user token also manages models of its own (and sees the ones the admin shares).
  const userModels = features?.user_models === true;
  const sections = settingsSections(caps, unauthorized);
  const docsUrl = docsHome(caps?.docs_url && /^https:\/\//.test(caps.docs_url) ? caps.docs_url : DEFAULT_DOCS, locale);
  const sourceUrl = caps?.source_url && /^https:\/\//.test(caps.source_url) ? caps.source_url : DEFAULT_SOURCE;

  // ---- composer options: v1.17 backends give their defaults (below); older ones, the last choice in this browser
  const [composer, setComposer] = useState<Composer>(() => initialComposer(readRemembered()));
  // Re-convert…'s sheet works on a copy of its own until that batch is sent (or its input is
  // emptied); the Convert page's choices stay as they were.
  const [batchComposer, setBatchComposer] = useState<Composer | null>(null);
  const serverDefaults = features?.convert_defaults === true;
  useEffect(() => {
    if (caps !== null && !serverDefaults) remember(composer);
  }, [composer, caps, serverDefaults]);
  useEffect(() => {
    // Also after the server's defaults arrive: a default that asks for a model waits for one.
    const clamp = (state: Composer) => (state.llm || state.preset !== "minimal" ? { ...state, preset: "minimal" as const, llm: false } : state);
    if (caps !== null && !caps.llm.routable) {
      setComposer(clamp);
      setBatchComposer((state) => state && clamp(state));
    }
  }, [caps, composer.llm, composer.preset, batchComposer?.llm, batchComposer?.preset]);
  const options = useMemo(() => resolveOptions(composer, presets), [composer, presets]);
  const optionsRef = useRef(options);
  optionsRef.current = options;
  const batchRef = useRef(batchComposer);
  batchRef.current = batchComposer;
  const shownComposer = batchComposer ?? composer;
  const setShownComposer = useCallback((next: Composer) => (batchRef.current !== null ? setBatchComposer(next) : setComposer(next)), []);
  const sendOptions = useMemo(() => (batchComposer !== null ? resolveOptions(batchComposer, presets) : options), [batchComposer, options, presets]);
  const sendOptionsRef = useRef(sendOptions);
  sendOptionsRef.current = sendOptions;

  /** Text for any failure, in the interface language; the service's wording stays as detail. */
  const describe = useCallback((error: unknown): { text: string; detail: string } => {
    const words = dicts[localeRef.current];
    if (error instanceof NetworkError) return { text: words.submitNetworkFailed, detail: "" };
    if (error instanceof NoAnswerError) return { text: words.submitNoAnswer(error.seconds), detail: "" };
    if (error instanceof ApiError) {
      const known = apiErrorText(localeRef.current, error.body);
      if (known) return known;
      if (GATEWAY.has(error.status)) return { text: words.submitGateway(error.status), detail: error.detail };
      if (error.status === 413) return { text: words.submitTooLarge, detail: error.detail };
      if (error.status === 422) return { text: words.submitInvalid, detail: error.detail };
      if (error.status >= 500) return { text: words.submitServerFailed, detail: error.detail };
      return { text: words.submitHttpFailed(error.status), detail: error.detail };
    }
    if (error instanceof RangeError) return { text: words.diffTooLarge, detail: "" };
    return { text: error instanceof Error ? error.message : String(error), detail: "" };
  }, []);
  const onDefaultsSaved = useCallback(
    (view: ConvertDefaultsView, removed: boolean) =>
      toast({ id: "defaults-saved", tone: "success", text: removed ? dicts[localeRef.current].defaultsFollowServer : view.scope === "user" ? dicts[localeRef.current].defaultsSavedOwn : dicts[localeRef.current].defaultsSavedServer }),
    [],
  );
  const defaults = useConvertDefaults({ enabled: serverDefaults, composer: shownComposer, setComposer: setShownComposer, presets, describe, onSaved: onDefaultsSaved });

  const conversions = useConversions(
    features,
    caps !== null,
    (done, failed, retained, skipped) => (retained > 0 ? dicts[localeRef.current].notifyRetained(retained) : dicts[localeRef.current].notifyBody(done, failed, skipped)),
    () => dicts[localeRef.current].connLost,
  );
  const conversionsRef = useRef(conversions);
  conversionsRef.current = conversions;

  const cloudflare = useCloudflareConsent(caps?.remote_services?.cloudflare);
  const authorize = cloudflare.authorize;

  // ---- connectivity
  const offline = useConnectivity(() => {
    refreshCaps();
    void conversionsRef.current.refresh();
    void conversionsRef.current.retryRestore();
    dismiss("offline");
    note({ tone: "success", text: dicts[localeRef.current].reconnected });
  });
  // Run after `useConnectivity` and `onUnauthorized` attach their synchronous
  // layout-phase listeners so an immediate boot-time failure cannot be missed.
  useLayoutEffect(() => {
    void refreshCaps();
  }, [refreshCaps]);
  // An unreachable server is a lasting condition, not a notice: the list's panel
  // says it when nothing could be loaded, and a failed action says it in its
  // conversion's inspector. The connectivity hook asks again every few seconds.

  // ---- routes
  const [route, setRoute] = useState<Route>(() => parseRoute(location.pathname));
  const [listState, setListState] = useState(() => parseListState(location.search));
  const settingsChunk = settings.useChunk(route.view === "settings");
  const viewersChunk = viewers.useChunk(route.view === "jobs");
  const navigate = useCallback((next: Route) => {
    clearPrimed();
    const path = routePath(next);
    const narrowed = next.view === "jobs" ? onlyRef.current : null;
    if (location.pathname !== path || location.search) history.pushState(narrowed ? { wb: ONLY_ENTRY, only: narrowed } : null, "", path);
    setRoute(next);
    if (next.view !== "jobs") setListState({ selected: null, mode: OPEN_MODE });
    requestAnimationFrame(() => document.getElementById("main")?.focus({ preventScroll: true }));
  }, []);
  useEffect(() => {
    const onPop = () => {
      clearPrimed();
      setRoute(parseRoute(location.pathname));
      setListState(parseListState(location.search));
      setOnly(location.pathname === "/jobs" ? entryOnly(listEntry()) : null);
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);
  /** Opening a conversion's window from the list adds a history entry (marked, so the page knows it is its own):
   * Back, the trackpad swipe and Esc then all close the window the same way. An item opened from the summary or
   * from a submission's window (a notice's name, Preview) adds one more level: Back returns to that window, while
   * ✕ and Esc go back over every level to the list. Moving between conversions and tabs replaces the address. */
  const updateList = useCallback((next: { selected: string | null; mode: PaneMode }, push = false) => {
    setListState(next);
    const url = `/jobs${listQuery(next)}`;
    if (location.pathname + location.search === url) return;
    const onList = location.pathname === "/jobs";
    const wasOpen = onList && parseListState(location.search).selected !== null;
    const entry = listEntry();
    const narrowed = onList ? entryOnly(entry) : null;
    if (next.selected === null) {
      if (wasOpen && entry?.wb === DIALOG_ENTRY) history.go(-Math.max(1, entry.depth ?? 1));
      else history.replaceState(narrowed ? { wb: ONLY_ENTRY, only: narrowed } : null, "", url);
      return;
    }
    if (onList && !wasOpen) history.pushState({ wb: DIALOG_ENTRY, depth: entry?.wb === SUMMARY_ENTRY ? 2 : 1, only: narrowed ?? undefined }, "", url);
    else if (onList && push && entry?.wb === DIALOG_ENTRY) history.pushState({ wb: DIALOG_ENTRY, depth: Math.max(1, entry.depth ?? 1) + 1, only: narrowed ?? undefined }, "", url);
    else if (push) history.pushState(narrowed ? { wb: ONLY_ENTRY, only: narrowed } : null, "", url);
    else history.replaceState(history.state, "", url);
  }, []);
  // Single compact shell tier (`<= 760px`): wide screens never show the phone's settings index.
  const compact = useMedia(COMPACT);
  useEffect(() => {
    if (route.view === "settings" && route.section === null && !compact) {
      history.replaceState(null, "", "/settings/appearance");
      setRoute({ view: "settings", section: "appearance" });
    }
  }, [route, compact]);

  const [collapsedSidebar, toggleSidebar] = useSidebar();
  const routeRef = useRef(route);
  routeRef.current = route;
  const [filter, setFilter] = useState<Filter>("all");
  const [query, setQuery] = useState("");
  // Exactly these items are listed (a notice's "Show items"): item keys, or none.
  const [only, setOnly] = useState<string[] | null>(() => (location.pathname === "/jobs" ? entryOnly(listEntry()) : null));
  const onlyRef = useRef(only);
  onlyRef.current = only;
  const [expandedGroups, setExpandedGroups] = useState<Set<string>>(() => new Set());
  const [busy, setBusy] = useState<Set<string>>(() => new Set());
  const mark = (key: string, on: boolean) =>
    setBusy((previous) => {
      const next = new Set(previous);
      if (on) next.add(key);
      else next.delete(key);
      return next;
    });

  const titles: Record<Route["view"], string> = { convert: t.titleHome, jobs: t.titleWorkspace, settings: t.titleSettings, missing: t.titleNotFound };
  useEffect(() => {
    const base = titles[route.view];
    document.title = conversions.activeCount > 0 ? `${conversions.activeCount} · ${base}` : base;
  }, [route.view, conversions.activeCount, t]);

  // ---- submissions
  const [urlText, setUrlText] = useState("");
  const urlTextRef = useRef(urlText);
  urlTextRef.current = urlText;
  const urls = useMemo(() => parseUrls(urlText).urls, [urlText]);
  const [staged, setStaged] = useState<StagedSubmission | null>(null);
  const [batchLabel, setBatchLabel] = useState("");
  const batchLabelDirty = useRef(false);
  // Re-convert…'s copy goes with its input: emptied, the Convert page's own choices show again.
  useEffect(() => {
    if (!staged?.files.length && !urlText.trim()) {
      setBatchComposer(null);
      setBatchLabel("");
      batchLabelDirty.current = false;
    }
  }, [staged, urlText]);
  useEffect(() => {
    if (!batchLabelDirty.current) setBatchLabel(staged?.label ?? "");
  }, [staged?.label]);
  const [pickedAt, setPickedAt] = useState(0);
  const controllers = useRef(new Set<AbortController>());
  const [upload, setUpload] = useState<Upload | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const cancelSubmit = useCallback(() => {
    for (const controller of controllers.current) controller.abort();
    controllers.current.clear();
    setSubmitting(false);
    setUpload(null);
    announce(t.submitCancelled);
  }, [announce, t.submitCancelled]);
  useEffect(() => () => controllers.current.forEach((controller) => controller.abort()), []);

  const [relayDomains, setRelayDomains] = useState<string[]>(readRelayDomains);
  const relayDomainsRef = useRef(relayDomains);
  relayDomainsRef.current = relayDomains;
  const [openWebPageMode, setOpenWebPageMode] = useState<OpenWebPageMode>(readOpenWebPageMode);
  const openWebPageModeRef = useRef(openWebPageMode);
  openWebPageModeRef.current = openWebPageMode;
  const updateOpenWebPageMode = useCallback((mode: OpenWebPageMode) => {
    setOpenWebPageMode(mode);
    writeOpenWebPageMode(mode);
  }, []);
  const [relayAutoFallback, setRelayAutoFallback] = useState<boolean>(readRelayAutoFallback);
  const relayAutoFallbackRef = useRef(relayAutoFallback);
  relayAutoFallbackRef.current = relayAutoFallback;
  const relayRunRef = useRef<ReturnType<typeof createRelayRun> | null>(null);
  const [relaySnap, setRelaySnap] = useState<RelayRunSnapshot>({
    runId: 0,
    active: null,
    index: 0,
    total: 0,
    queued: 0,
    hasAuto: false,
  });
  const updateRelayAutoFallback = useCallback((enabled: boolean) => {
    const next = writeRelayAutoFallback(enabled);
    relayAutoFallbackRef.current = next;
    setRelayAutoFallback(next);
    if (!next) {
      relayRunRef.current?.cancelAuto();
    }
  }, []);
  useEffect(() => {
    if (!isDesktopRelayAvailable()) return;
    let active = true;
    void loadDesktopPrefs().then((prefs) => {
      if (!active || !prefs.ok) return;
      setRelayDomains(prefs.relayDomains);
      setOpenWebPageMode(prefs.openWebPageMode);
      relayAutoFallbackRef.current = prefs.relayAutoFallback;
      setRelayAutoFallback(prefs.relayAutoFallback);
      if (!prefs.relayAutoFallback) {
        relayRunRef.current?.cancelAuto();
      }
    });
    return () => {
      active = false;
    };
  }, []);
  const [cookieImport, setCookieImport] = useState<{ domain?: string } | null>(null);
  const capsRef = useRef(caps);
  capsRef.current = caps;
  const relayCoord = useRef(createRelayOperationCoordinator());
  const capturedHtmlTriedKeys = useRef<Set<string>>(new Set());
  const pendingInPlaceToasts = useRef<Map<string, InPlaceRetryTracker>>(new Map());
  const seenAutoFallback = useRef<Set<string>>(new Set());
  const autoFallbackInitialized = useRef(false);
  const retryWithCapturedHtmlRef = useRef<
    (item: SessionItem, packed: NonNullable<ReturnType<typeof packageCapturedHtml>>, nextOptions?: JobOptions, alreadyAuthorized?: boolean) => Promise<boolean>
  >(async () => false);

  const sending = useRef(false);
  const send = useCallback(
    async (files: File[], list: string[], label: string | null = null) => {
      if (sending.current) return false;
      sending.current = true;
      try {
        // Always submit all files and URLs cleanly as a single atomic batch with real URL
        // item identity and immediate AbortController support. In macOS Desktop, any URL
        // that hits a site refusal or known relay-session domain recovers in-place via
        // `captured_html` right after failure without losing inputs or turning URLs into
        // orphan `.html` uploads.
        const authorized = await authorize(sendOptionsRef.current, [
          ...files.map((file) => ({ name: file.name, kind: "file" as const })),
          ...list.map((name) => ({ name, kind: "url" as const })),
        ]);
        if (authorized === null) return false;
        const controller = new AbortController();
        controllers.current.add(controller);
        setSubmitting(true);
        setUpload(files.length ? { loaded: 0, total: 0 } : null);
        let last = 0;
        const submitted = await conversionsRef.current.submit(
          files,
          list,
          authorized,
          {
            signal: controller.signal,
            answerTimeout: ANSWER_TIMEOUT_MS,
            onProgress: (loaded, total) => {
              const now = Date.now();
              if (now - last < 100 && !(total > 0 && loaded >= total)) return;
              last = now;
              setUpload((state) => ({ ...state, loaded, total }));
            },
            onSent: () => setUpload((state) => (state ? { ...state, sentAt: Date.now() } : state)),
          },
          label,
        );
        controllers.current.delete(controller);
        setSubmitting(controllers.current.size > 0);
        if (!controllers.current.size) setUpload(null);
        if (submitted !== null) {
          setBatchComposer(null);
          // The new submission is selected in the list: one item, or its group
          // using the server-expanded item count (e.g. `.urls` files).
          setRoute({ view: "jobs" });
          // One item opens on Preview once it is converted (Details while it runs or when it fails).
          updateList(
            {
              selected: submitted.itemCount > 1 ? jobKey(submitted.jobId) : `${submitted.jobId}/${submitted.firstItemId}`,
              mode: OPEN_MODE,
            },
            location.pathname !== "/jobs",
          );
          setFilter("all");
          setQuery("");
          setOnly(null);
        }
        return submitted !== null;
      } finally {
        sending.current = false;
      }
    },
    [authorize, updateList, note, dismiss],
  );

  // The model went away since the page last asked: show the real state.
  useEffect(() => {
    if (conversions.submitError instanceof ApiError && conversions.submitError.reason === "llm_unavailable") refreshCaps();
  }, [conversions.submitError, refreshCaps]);

  // Chosen, picked or dropped files wait for Convert, beside any URLs typed; the
  // staged list shows them, each with its own remove button.
  const stagedRef = useRef(staged);
  stagedRef.current = staged;
  const submitFiles = useCallback(
    (files: File[], folder?: { hidden: number; unreadable: number; truncated: boolean; folder?: boolean; name?: string }, stayOnPage = false): number => {
      dismiss("input");
      conversionsRef.current.clearSubmitError();
      const notes: string[] = [];
      if (folder && files.length === 0) {
        note({ id: "input", tone: "warning", text: t.dropEmptyFolder });
        return 0;
      }
      const large = oversized(files);
      if (large.length) {
        note({ id: "input", tone: "error", text: t.filesTooLarge(large.map((file) => `${file.name} (${fmtBytes(file.size)})`).join(", ")) });
        return 0;
      }
      const beforeCount = stagedRef.current?.files.length ?? 0;
      const { staged: next, dropped } = addStaged(stagedRef.current, files, folder?.folder === true, maxItems);
      const added = (next?.files.length ?? 0) - beforeCount;
      if (dropped) notes.push(t.dropTruncated(maxItems, (next?.files.length ?? 0) + dropped));
      else if (folder?.truncated) notes.push(t.dropLimit(files.length));
      if (folder?.hidden) notes.push(t.folderHidden(folder.hidden));
      if (folder?.unreadable) notes.push(t.folderUnreadable(folder.unreadable));
      if (notes.length) note({ id: "drop", tone: "warning", text: notes.join(" · ") });
      stagedRef.current = next;
      setStaged(next);
      if (added > 0) {
        setPickedAt(Date.now());
        // The staged list and its Convert button live on the Convert page,
        // unless the caller preserves unsaved edits on the current route.
        if (!stayOnPage && routeRef.current.view !== "convert") navigate({ view: "convert" });
      }
      return added;
    },
    [maxItems, t, note, dismiss, navigate],
  );
  const submitFilesRef = useRef(submitFiles);
  submitFilesRef.current = submitFiles;
  const submitFolder = useCallback((files: File[], hidden: number) => submitFiles(files, { hidden, unreadable: 0, truncated: false, folder: true }), [submitFiles]);
  const submitWalked = useCallback((walked: Walked) => submitFiles(walked.files, walked), [submitFiles]);

  // Shared staging helper for all page captures (Desktop relay, SSE clip inbox,
  // pending `?clip=<id>` claim, and legacy `/?relay=1` bookmarklet): never auto-submits,
  // only stages into Convert and preserves unsaved Settings/Config edits by offering a
  // toast button instead of navigating away and discarding the draft.
  const stageCapturedPage = useCallback((raw: unknown, requireType: boolean, focusWindow = false): boolean => {
    const captured = parseCapturePayload(raw, requireType);
    if (!captured) {
      toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
      return false;
    }
    const packed = packageCapturedHtml(captured.html, captured.url, captured.title);
    if (!packed) {
      toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
      return false;
    }
    const preserveUnsaved = routeRef.current.view === "settings" && hasUnsaved();
    if (submitFilesRef.current([packed.file], undefined, preserveUnsaved) > 0) {
      const words = dicts[localeRef.current];
      toast({
        id: "relay-staged",
        tone: "success",
        text: words.relayStagedToast,
        action: preserveUnsaved
          ? {
              label: words.navConvert,
              primary: true,
              run: () => {
                dismiss("relay-staged");
                navigate({ view: "convert" });
              },
            }
          : undefined,
      });
      if (focusWindow) focusDesktopWindow();
      return true;
    }
    return false;
  }, [dismiss, navigate]);

  // Desktop native relay pane:
  // - Matches captured pages strictly by explicit `operationId` (never by domain) so
  //   extracting article B can never overwrite article A on the same host.
  // - Rejects stale/deleted target items safely by staging into Convert instead.
  // - Uses structured `markitai:relay-state` lifecycle events instead of magic close timers.
  useEffect(() => {
    if (!isDesktopRelayAvailable()) return;
    const onDesktopCapture = (event: Event) => {
      const raw = (event as CustomEvent<unknown>).detail;
      const parsed = parseCapturePayload(raw, false);
      if (!parsed) {
        toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
        return;
      }
      const meta = (raw && typeof raw === "object" ? raw : {}) as { operationId?: unknown; intent?: unknown; navGen?: unknown };
      const operationId = typeof meta.operationId === "string" ? meta.operationId : undefined;
      const navGen = typeof meta.navGen === "number" ? meta.navGen : undefined;
      const intent =
        meta.intent === "browse" || meta.intent === "retry" || meta.intent === "stage"
          ? (meta.intent as RelayIntent)
          : undefined;
      const domain = extractBaseDomain(parsed.url);
      const resolution = relayCoord.current.resolveCapture(
        { operationId, intent, url: parsed.url, navGen },
        (key) => conversionsRef.current.items.find((candidate) => candidate.key === key),
      );
      if (resolution.action === "retry_item") {
        const packed = packageCapturedHtml(parsed.html, parsed.url, parsed.title);
        if (packed) {
          if (domain) setRelayDomains(addRelayDomains([domain]));
          if (resolution.nextOp) {
            openDesktopRelay(resolution.nextOp.requestedUrl, resolution.nextOp.operationId, "retry", "verification_required");
          }
          void retryWithCapturedHtmlRef.current(resolution.liveItem, packed, resolution.op.options);
          focusDesktopWindow();
          return;
        }
      }
      if (resolution.action === "rejected") {
        toast({ id: "relay-target-changed", tone: "warning", text: dicts[localeRef.current].relayTargetChangedToast });
        if (resolution.nextOp) {
          openDesktopRelay(resolution.nextOp.requestedUrl, resolution.nextOp.operationId, "retry", "verification_required");
        }
      }
      const ok = stageCapturedPage(raw, false, true);
      if (ok && domain) {
        setRelayDomains(addRelayDomains([domain]));
      }
    };
    const onOpenCookieImport = (event: Event) => {
      const detail = (event as CustomEvent<{ domain?: unknown } | null>).detail;
      const domain = typeof detail?.domain === "string" && detail.domain.trim() ? detail.domain.trim() : undefined;
      setCookieImport({ domain });
    };
    const onRelayState = (event: Event) => {
      const detail = (event as CustomEvent<RelayStateDetail | null>).detail;
      if (!detail || typeof detail.phase !== "string") return;
      if (detail.phase === "opened") {
        document.documentElement.toggleAttribute("data-relay-open", true);
      } else if (detail.phase === "closed") {
        document.documentElement.toggleAttribute("data-relay-open", false);
      } else if (detail.phase === "failed" && detail.operationId && detail.code) {
        const op = relayCoord.current.pendingOperations().find((entry) => entry.operationId === detail.operationId);
        const live = op ? conversionsRef.current.items.find((candidate) => candidate.key === op.itemKey) : undefined;
        if (live && live.status === "error" && capsRef.current?.features?.fetch_attempt_report === true) {
          void recordFetchAttempt(live.jobId, live.itemId, {
            strategy: "builtin_browser",
            outcome: "failed",
            code: toAttemptCode(String(detail.code)),
            expected_finished_at: live.finishedAt,
          })
            .then((updated) => conversionsRef.current.applyItemPayload(live.jobId, updated))
            .catch(() => undefined);
        }
      }
      relayCoord.current.handleStateEvent(detail);
    };
    window.addEventListener("markitai:desktop-capture", onDesktopCapture);
    window.addEventListener("markitai:open-cookie-import", onOpenCookieImport);
    window.addEventListener("markitai:relay-state", onRelayState);
    return () => {
      window.removeEventListener("markitai:desktop-capture", onDesktopCapture);
      window.removeEventListener("markitai:open-cookie-import", onOpenCookieImport);
      window.removeEventListener("markitai:relay-state", onRelayState);
      document.documentElement.removeAttribute("data-relay-open");
    };
  }, [stageCapturedPage]);

  // Scoped Clip Inbox (v1.34): subscribe to lightweight `{ id }` notifications over SSE,
  // atomically claim the single stored capture (so multiple open admin tabs never stage
  // duplicates), and reconnect with backoff if the stream is temporarily refused.
  const clipInboxEnabled = caps !== null && role === "admin" && caps.features?.clip_inbox === true;
  useEffect(() => {
    if (!clipInboxEnabled) return;
    let active = true;
    let stream: EventStream | null = null;
    const backoff = new ReconnectBackoff();
    const connect = () => {
      if (!active) return;
      stream?.close();
      const next = openClipStream();
      stream = next;
      next.addEventListener("open", () => {
        backoff.reset("clips");
      });
      next.addEventListener("clip", (event) => {
        try {
          const parsed = JSON.parse(event.data) as { id?: unknown; html?: unknown };
          if (typeof parsed.id === "string" && parsed.id && typeof parsed.html !== "string") {
            void claimClip(parsed.id).then(
              (clip) => {
                if (active) stageCapturedPage(clip, false, true);
              },
              (error: unknown) => {
                // A sibling admin tab already claimed this capture first.
                if (error instanceof ApiError && (error.status === 404 || error.reason === "clip_not_found")) return;
                toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
              },
            );
            return;
          }
          stageCapturedPage(parsed, false, true);
        } catch {
          toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
        }
      });
      next.addEventListener("error", () => {
        if (!active || next !== stream) return;
        if (next.readyState === EventStream.CLOSED) {
          backoff.schedule("clips", connect);
        }
      });
    };
    connect();
    return () => {
      active = false;
      backoff.clear();
      stream?.close();
      stream = null;
    };
  }, [clipInboxEnabled, stageCapturedPage]);

  // Pending bookmarklet clip claim (`/?clip=<id>`): once authenticated on a backend with `clip_inbox`,
  // claim the queued capture and stage it into Convert.
  useEffect(() => {
    if (!clipInboxEnabled || typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const clipId = (params.get("clip") ?? "").trim();
    if (!clipId) return;
    try {
      params.delete("clip");
      const query = params.toString();
      window.history.replaceState(null, "", `${window.location.pathname}${query ? `?${query}` : ""}${window.location.hash}`);
    } catch {
      // ignore history errors
    }
    claimClip(clipId).then(
      (clip) => {
        stageCapturedPage(clip, false, true);
      },
      () => {
        toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
      },
    );
  }, [clipInboxEnabled, stageCapturedPage]);

  // Legacy Bookmarklet relay (`/?relay=1&nonce=...`, used on backends without `clip_inbox`):
  // verify opener + nonce + origin binding and stage the captured HTML into the Convert dropzone.
  useEffect(() => {
    if (typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    const nonce = (params.get("nonce") ?? "").trim();
    if (params.get("relay") !== "1" || !window.opener || !nonce) return;
    try {
      params.delete("relay");
      params.delete("nonce");
      const query = params.toString();
      window.history.replaceState(null, "", `${window.location.pathname}${query ? `?${query}` : ""}${window.location.hash}`);
    } catch {
      // ignore history errors
    }
    const opener = window.opener as Window;
    const onMessage = (event: MessageEvent) => {
      if (event.source !== opener) return;
      if (!event.data || typeof event.data !== "object" || (event.data as { nonce?: unknown }).nonce !== nonce) return;
      const captured = parseCapturePayload(event.data, true);
      if (!captured) {
        if ((event.data as { type?: unknown }).type === "markitai:capture") {
          window.removeEventListener("message", onMessage);
          toast({ id: "relay-failed", tone: "error", text: dicts[localeRef.current].relayFailedToast });
        }
        return;
      }
      try {
        if (new URL(captured.url).origin !== event.origin) return;
      } catch {
        return;
      }
      window.removeEventListener("message", onMessage);
      stageCapturedPage(captured, false, false);
    };
    window.addEventListener("message", onMessage);
    try {
      opener.postMessage({ type: "markitai:relay-ready", nonce }, "*");
    } catch {
      // opener may have been closed
    }
    const timer = window.setTimeout(() => window.removeEventListener("message", onMessage), 15_000);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("message", onMessage);
    };
  }, [stageCapturedPage]);

  const submitUrls = useCallback(
    async (text: string) => {
      dismiss("input");
      dismiss("relay-staged");
      conversionsRef.current.clearSubmitError();
      const parsed = parseUrls(text);
      if (parsed.invalid) {
        note({ id: "input", tone: "error", text: parsed.invalid.reason === "badScheme" ? t.badScheme(parsed.invalid.value) : t.badUrl(parsed.invalid.value) });
        return false;
      }
      let list = parsed.urls;
      if (list.length > maxItems) {
        note({ id: "drop", tone: "warning", text: t.dropTruncated(maxItems, list.length) });
        list = list.slice(0, maxItems);
      }
      const files = staged?.files ?? [];
      const customLabel = batchLabel.trim();
      const label = batchLabelDirty.current
        ? customLabel || null
        : customLabel || (staged?.label.trim() ? staged.label.trim() : null);
      if (!list.length && !files.length) return false;
      const ok = await send(files, list, label);
      if (ok) {
        setStaged(null);
        setBatchLabel("");
        batchLabelDirty.current = false;
      }
      return ok;
    },
    [batchLabel, maxItems, send, staged, t, note, dismiss],
  );

  // ---- a failed action on one conversion: an error toast (it stays until closed),
  // replaced when the action is tried again
  const failAction = useCallback(
    (key: string, failure: string, error?: unknown) => {
      const words = error === undefined ? { text: "", detail: "" } : describe(error);
      const [first = "", ...rest] = words.text.split(/(?<=[.!?。！？])\s*/);
      const text = withLead(failure, first, dicts[localeRef.current].toastLead);
      const detail = [rest.join(" ").trim(), words.detail].filter(Boolean).join("\n");
      note({ id: `action:${key}`, tone: "error", text, ...(detail ? { detail } : {}) });
    },
    [describe, note],
  );
  const clearFailure = useCallback((key: string) => dismiss(`action:${key}`), [dismiss]);

  // ---- item actions
  const requestItem = useCallback(
    async (item: SessionItem, request: () => Promise<unknown>, failure: string) => {
      clearFailure(item.key);
      mark(item.key, true);
      let error: unknown = null;
      try {
        error = await request();
      } catch (reason) {
        error = reason;
      }
      mark(item.key, false);
      if (error !== null && error !== undefined) failAction(item.key, failure, error);
      return error;
    },
    [clearFailure, failAction],
  );
  const savedOptions = (item: SessionItem): JobOptions => publicOptions(item.options ?? conversionsRef.current.jobs[item.jobId]?.options ?? optionsRef.current);

  const retryWithCapturedHtml = useCallback(
    async (
      item: SessionItem,
      packed: NonNullable<ReturnType<typeof packageCapturedHtml>>,
      nextOptions?: JobOptions,
      alreadyAuthorized = false,
    ): Promise<boolean> => {
      const effective = retryOptions(item, nextOptions ?? savedOptions(item));
      const domain = extractBaseDomain(item.name) ?? item.name;
      if (capsRef.current?.features?.captured_html_retry === true) {
        const authorized = alreadyAuthorized
          ? effective
          : await authorize(effective, [{ name: item.name, kind: item.kind }], true);
        if (authorized === null) return false;
        const toastId = "relay-inplace";
        capturedHtmlTriedKeys.current.add(item.key);
        pendingInPlaceToasts.current.set(item.key, {
          itemKey: item.key,
          domain,
          prevFinishedAt: item.finishedAt,
          prevRerunSig: rerunFailureSignature(item),
          sawActive: false,
        });
        note({
          id: toastId,
          tone: "progress",
          busy: true,
          line: true,
          text: dicts[localeRef.current].relayInPlaceUpdatedToast(domain),
        });
        const error = await requestItem(
          item,
          () => conversionsRef.current.retry(item, authorized, packed.content),
          dicts[localeRef.current].retryFailed,
        );
        if (error !== null) {
          pendingInPlaceToasts.current.delete(item.key);
          if (pendingInPlaceToasts.current.size === 0) dismiss(toastId);
        } else {
          announce(dicts[localeRef.current].retryAria(item.name));
        }
        return error === null;
      }
      // Graceful fallback for older or Python backends without in-place captured_html retry:
      // strictly preserve the original item's own effective options (never silently inherit
      // the Convert page's current `llm` / remote settings!).
      const authorized = alreadyAuthorized
        ? effective
        : await authorize(effective, [{ name: packed.filename, kind: "file" }], false);
      if (authorized === null) return false;
      const submitted = await conversionsRef.current.submit([packed.file], [], authorized);
      if (submitted !== null) {
        note({ id: `relay-fallback:${item.key}`, tone: "warning", text: dicts[localeRef.current].relayFallbackNewJobToast(domain) });
        return true;
      }
      return false;
    },
    [authorize, requestItem, announce, note, dismiss],
  );
  retryWithCapturedHtmlRef.current = retryWithCapturedHtml;

  // Report terminal success or failure for in-place built-in browser retries so the
  // busy progress toast never vanishes silently — and never announces success when a
  // retry failed while preserving a prior successful result (`rerunFailure`).
  useEffect(() => {
    if (pendingInPlaceToasts.current.size === 0) return;
    const words = dicts[localeRef.current];
    for (const [key, entry] of [...pendingInPlaceToasts.current.entries()]) {
      const live = conversions.items.find((candidate) => candidate.key === key);
      if (!live) {
        pendingInPlaceToasts.current.delete(key);
        if (pendingInPlaceToasts.current.size === 0) dismiss("relay-inplace");
        continue;
      }
      const outcome = classifyInPlaceTerminal(live, entry);
      if (outcome.kind === "active" || outcome.kind === "pending") continue;
      pendingInPlaceToasts.current.delete(key);
      if (pendingInPlaceToasts.current.size === 0) dismiss("relay-inplace");
      const resultToastId = `relay-done:${key}`;
      if (outcome.kind === "done") {
        note({
          id: resultToastId,
          tone: "success",
          text: words.relayInPlaceDoneToast(entry.domain),
          action:
            live.output && !live.skipped
              ? {
                  label: words.preview,
                  run: () => {
                    setRoute({ view: "jobs" });
                    updateList({ selected: live.key, mode: "preview" }, true);
                  },
                }
              : undefined,
        });
      } else {
        const why = itemErrorText(localeRef.current, { error: outcome.error, error_code: outcome.errorCode, kind: live.kind });
        note({
          id: resultToastId,
          tone: "error",
          text: words.relayInPlaceFailedToast(entry.domain, why.text),
          ...(why.detail ? { detail: why.detail } : {}),
        });
      }
    }
  }, [conversions.items, dismiss, note, updateList]);

  const persistBrowserAttempt = useCallback(
    async (item: SessionItem, code: BuiltinBrowserAttemptCode) => {
      if (capsRef.current?.features?.fetch_attempt_report !== true) return;
      if (item.kind !== "url" || item.status !== "error") return;
      try {
        const updated = await recordFetchAttempt(item.jobId, item.itemId, {
          strategy: "builtin_browser",
          outcome: "failed",
          code,
          expected_finished_at: item.finishedAt,
        });
        conversionsRef.current.applyItemPayload(item.jobId, updated);
      } catch {
        // Non-fatal: older servers or moved revisions are safely ignored.
      }
    },
    [],
  );

  const queuePendingRelay = useCallback(
    (item: SessionItem, nextOptions: JobOptions, openImmediately: boolean, reason?: "verification_required") => {
      if (openImmediately) {
        const op = relayCoord.current.openForItem(item, nextOptions);
        openDesktopRelay(op.requestedUrl, op.operationId, "retry", reason);
        return;
      }
      const { op, openNow } = relayCoord.current.enqueueForItem(item, nextOptions);
      if (openNow) openDesktopRelay(op.requestedUrl, op.operationId, "retry", reason);
    },
    [],
  );

  const executeRelayCapture = useCallback(
    async (
      req: { item: SessionItem; options: JobOptions; source: "auto" | "manual"; alreadyAuthorized?: boolean },
      signal: AbortSignal,
      meta: { openedVerifyInRun: boolean },
    ): Promise<RelayRunOutcome> => {
      const isAuto = req.source === "auto";
      if (isAuto && !relayAutoFallbackRef.current) return "cancelled";
      const live = conversionsRef.current.items.find((candidate) => candidate.key === req.item.key) ?? req.item;
      if (isAuto && (live.status !== "error" || live.skipReason === "user_stopped" || capturedHtmlTriedKeys.current.has(live.key))) {
        return "cancelled";
      }
      const domain = extractBaseDomain(live.name) ?? live.name;
      const res = await silentRelayCapture(live.name, signal);
      const action = decideSilentCaptureAction(res, { isAuto, autoFallbackEnabled: relayAutoFallbackRef.current });
      if (action === "cancelled") {
        await persistBrowserAttempt(live, "cancelled");
        return "cancelled";
      }
      if (action === "retry_html" && res.html) {
        const packed = packageCapturedHtml(res.html, res.url, res.title);
        if (packed) {
          setRelayDomains(addRelayDomains([domain]));
          const accepted = await retryWithCapturedHtml(live, packed, req.options, req.alreadyAuthorized);
          return accepted ? "captured" : "failed";
        }
      }
      if (action === "open_verify") {
        await persistBrowserAttempt(live, "verification_required");
        const paneAlreadyOpen = document.documentElement.hasAttribute("data-relay-open") || meta.openedVerifyInRun;
        queuePendingRelay(live, req.options, !paneAlreadyOpen, "verification_required");
        return "verify";
      }
      if (action === "capture_failed") {
        await persistBrowserAttempt(live, toAttemptCode(res.reason));
        if (!isAuto) {
          note({ id: "relay-failed", tone: "warning", text: dicts[localeRef.current].relayCaptureFailedToast(domain) });
        }
        return "failed";
      }
      return "fallback";
    },
    [persistBrowserAttempt, retryWithCapturedHtml, queuePendingRelay, note],
  );
  const executeRelayCaptureRef = useRef(executeRelayCapture);
  executeRelayCaptureRef.current = executeRelayCapture;

  useEffect(() => {
    const run = createRelayRun((req, signal, meta) => executeRelayCaptureRef.current(req, signal, meta));
    relayRunRef.current = run;
    const stop = run.subscribe(setRelaySnap);
    return () => {
      stop();
      run.cancelAll();
      relayRunRef.current = null;
    };
  }, []);

  const captureAndRetryItem = useCallback(
    (
      item: SessionItem,
      nextOptions: JobOptions,
      { isAuto, alreadyAuthorized }: { openOnVerify?: boolean; isAuto: boolean; alreadyAuthorized?: boolean },
    ): Promise<RelayRunOutcome> => {
      const run = relayRunRef.current;
      if (!run) return Promise.resolve("fallback");
      return run.enqueue({ item, options: nextOptions, source: isAuto ? "auto" : "manual", alreadyAuthorized });
    },
    [],
  );

  // Automatic built-in browser fallback when a newly converted URL fails due to site
  // anti-bot / Cloudflare / captcha refusal in macOS Desktop (skips pre-existing startup
  // failures and never loops on items that already attempted captured_html).
  useEffect(() => {
    if (!isDesktopRelayAvailable() || !conversions.loaded) return;
    if (!autoFallbackInitialized.current) {
      autoFallbackInitialized.current = true;
      for (const item of conversions.items) {
        if (item.status === "error") {
          seenAutoFallback.current.add(`${item.key}@${item.finishedAt ?? ""}`);
        }
      }
      return;
    }
    if (!relayAutoFallback) {
      relayRunRef.current?.cancelAuto();
      for (const item of conversions.items) {
        if (item.status === "error") {
          seenAutoFallback.current.add(`${item.key}@${item.finishedAt ?? ""}`);
        }
      }
      return;
    }
    for (const item of conversions.items) {
      if (item.status !== "error" || item.skipReason === "user_stopped") continue;
      const sig = `${item.key}@${item.finishedAt ?? ""}`;
      if (seenAutoFallback.current.has(sig)) continue;
      seenAutoFallback.current.add(sig);
      if (capturedHtmlTriedKeys.current.has(item.key)) continue;
      const siteRefusal = isSiteRefusal({ error: item.error, error_code: item.errorCode, kind: item.kind });
      if (!siteRefusal) continue;
      if (!shouldUseBrowserRetry(item, relayDomainsRef.current, true, relayAutoFallbackRef.current)) continue;
      void captureAndRetryItem(item, retryOptions(item, savedOptions(item)), { isAuto: true });
    }
  }, [conversions.loaded, conversions.items, relayAutoFallback, captureAndRetryItem]);

  const retry = useCallback(
    async (item: SessionItem, override?: JobOptions) => {
      capturedHtmlTriedKeys.current.delete(item.key);
      const next = retryOptions(item, override ?? savedOptions(item));
      if (
        !override &&
        isDesktopRelayAvailable() &&
        shouldUseBrowserRetry(item, relayDomainsRef.current, isSiteRefusal({ error: item.error, error_code: item.errorCode, kind: item.kind }), relayAutoFallbackRef.current)
      ) {
        const outcome = await captureAndRetryItem(item, next, { isAuto: false });
        if (outcome === "captured" || outcome === "verify" || outcome === "failed" || outcome === "cancelled") return;
      }
      const authorized = await authorize(next, [{ name: item.name, kind: item.kind }], true);
      if (authorized === null) return;
      const error = await requestItem(item, () => conversionsRef.current.retry(item, authorized), dicts[localeRef.current].retryFailed);
      if (error === null) announce(dicts[localeRef.current].retryAria(item.name));
    },
    [authorize, requestItem, announce, captureAndRetryItem],
  );
  const itemArchive = (item: SessionItem): (() => void) | null => {
    const name = `${basename(item.output ?? item.name).replace(/\.llm\.md$/i, "").replace(/\.md$/i, "") || "markitai"}.zip`;
    if (features?.item_archive === true) return () => downloadArchive(itemArchivePath(item.jobId, item.itemId), name, item.key);
    // Without the item route, a submission of this one item zips the same files (not the original).
    if (conversions.items.filter((other) => other.jobId === item.jobId).length === 1)
      return () => downloadArchive(`/api/jobs/${encodeURIComponent(item.jobId)}/archive`, name, item.key);
    return null;
  };
  const openSourcePage = useCallback((url: string, event?: MouseEvent) => {
    dispatchSourcePageOpen(
      url,
      openWebPageModeRef.current,
      {
        openInApp: (safeUrl) => {
          const browse = relayCoord.current.openBrowse(safeUrl);
          openDesktopRelay(browse.url, browse.operationId, "browse");
        },
      },
      event,
    );
  }, []);
  const itemActions: ItemActionsApi = {
    preview: (item) => {
      setRoute({ view: "jobs" });
      updateList({ selected: item.key, mode: "preview" }, true);
    },
    compare: (item) => {
      setRoute({ view: "jobs" });
      updateList({ selected: item.key, mode: "compare" }, true);
    },
    download: (item, path) => {
      clearFailure(item.key);
      void download(filePath(item.jobId, path), basename(path)).catch((error: unknown) => failAction(item.key, dicts[localeRef.current].downloadFailedFile, error));
    },
    downloadJson: (item) => {
      clearFailure(item.key);
      const stem = basename(item.output ?? item.name).replace(/\.[^.]*$/, "").replace(/\.(llm|v\d+)$/, "");
      void download(documentPath(item.jobId, item.itemId), `${stem}.json`).catch((error: unknown) => failAction(item.key, dicts[localeRef.current].downloadFailedFile, error));
    },
    archive: (item) => itemArchive(item),
    copyFailed: (item) => failAction(item.key, dicts[localeRef.current].copyFailed),
    retry: (item) => void retry(item),
    retryPlain: (item) => void retry(item, { ...savedOptions(item), llm: false, alt: null, desc: null }),
    retryWithOcr: (item) => {
      setComposer((state) => ({ ...state, ocr: true }));
      void retry(item);
    },
    reconvert: (item) => void reconvert([item]),
    remove: async (item) => {
      const error = await requestItem(item, () => conversionsRef.current.removeItem(item), dicts[localeRef.current].deleteFailed);
      if (error !== null) return false;
      announce(dicts[localeRef.current].histDeleted(item.name));
      updateList({ selected: null, mode: OPEN_MODE });
      return true;
    },
    openModels: () => navigate({ view: "settings", section: "models" }),
    openConfig: () => navigate({ view: "settings", section: "config" }),
    openRelay: (url: string, item?: SessionItem) => {
      if (item && item.kind === "url") {
        capturedHtmlTriedKeys.current.delete(item.key);
        queuePendingRelay(item, retryOptions(item, savedOptions(item)), true);
        return;
      }
      const browse = relayCoord.current.openBrowse(url);
      openDesktopRelay(browse.url, browse.operationId, "browse");
    },
    openSourcePage,
    openCookieImport: (domain?: string) => {
      setCookieImport({ domain });
    },
  };

  const retryItems = useCallback(
    async (items: SessionItem[], key: string) => {
      const batch = prepareRetryBatch(items, conversionsRef.current.jobs, optionsRef.current);
      if (!batch.length) return;
      mark(key, true);
      try {
        if (key.startsWith("job:")) clearFailure(key);
        // Authorize the ENTIRE retry batch BEFORE dispatching any browser capture or
        // server request so cancelling sends strictly zero requests.
        const planned = await planAuthorizedRetryBatch(
          batch,
          cloudflare.authorizeBatch,
          (item) =>
            isDesktopRelayAvailable() &&
            shouldUseBrowserRetry(item, relayDomainsRef.current, isSiteRefusal({ error: item.error, error_code: item.errorCode, kind: item.kind }), relayAutoFallbackRef.current),
        );
        if (planned.cancelled) return;

        const serverEntries = [...planned.serverEntries];
        const browserPromises = planned.browserEntries.map((entry) => {
          capturedHtmlTriedKeys.current.delete(entry.item.key);
          return captureAndRetryItem(entry.item, entry.options, {
            isAuto: false,
            alreadyAuthorized: true,
          }).then((outcome) => ({ entry, outcome }));
        });
        const browserOutcomes = await Promise.all(browserPromises);
        for (const { entry, outcome } of browserOutcomes) {
          if (outcome === "fallback") serverEntries.push(entry);
        }

        if (!serverEntries.length) return;
        const result = await submitRetryBatch(
          serverEntries,
          serverEntries.map((entry) => entry.options),
          (item, options) => conversionsRef.current.retry(item, options),
        );
        if (result) announce(retryBatchAnnouncement(serverEntries, result, dicts[localeRef.current]));
        // One submission's retries fail in its inspector; all of them, in the page.
        if (result?.failed && key.startsWith("job:")) failAction(key, dicts[localeRef.current].announceRetryAllFailed(result.attempted, result.failed));
        else if (result?.failed)
          note({
            tone: "error",
            text: dicts[localeRef.current].announceRetryAllFailed(result.attempted, result.failed),
            action: { label: dicts[localeRef.current].noteView, run: () => (setRoute({ view: "jobs" }), setFilter("failed")) },
          });
      } finally {
        mark(key, false);
      }
    },
    [cloudflare.authorizeBatch, announce, note, clearFailure, failAction, captureAndRetryItem],
  );
  // ---- Re-convert: the originals of finished items go back to the Convert page, options open
  const [optionsRequest, setOptionsRequest] = useState(0);
  const reconverting = useRef(false);
  const reconvert = useCallback(
    async (items: SessionItem[]) => {
      if (reconverting.current || !items.length) return;
      reconverting.current = true;
      const words = dicts[localeRef.current];
      try {
        // Kept uploads are read back from the server (a few at a time); a page is converted again from its address.
        const found: ({ file: File } | { url: string } | null)[] = new Array(items.length).fill(null);
        let next = 0;
        const worker = async () => {
          for (let at = next++; at < items.length; at = next++) {
            const item = items[at];
            if (!item) continue;
            if (item.kind === "url") {
              if (/^https?:\/\//i.test(item.name)) found[at] = { url: item.name };
              continue;
            }
            try {
              const original = await fetchOriginal(item.jobId, item.itemId);
              if (!original.download) continue;
              const { blob } = await fetchBlob(original.download);
              found[at] = { file: new File([blob], item.name, { type: blob.type }) };
            } catch {
              // Not kept any more (or not readable): reported with the others below.
            }
          }
        };
        await Promise.all([worker(), worker(), worker(), worker()]);
        const files = found.flatMap((entry) => (entry && "file" in entry ? [entry.file] : []));
        const addresses = found.flatMap((entry) => (entry && "url" in entry ? [entry.url] : []));
        const gone = items.filter((_, at) => found[at] === null).map((item) => displayName(item.name));
        if (!files.length && !addresses.length) {
          note({ id: "reconvert", tone: "error", text: words.reconvertNone, ...(gone.length ? { detail: gone.join("\n") } : {}) });
          return;
        }
        // They join whatever already waits on the Convert page.
        const { staged: joined } = addStaged(stagedRef.current, files, false, maxItems);
        stagedRef.current = joined;
        setStaged(joined);
        setUrlText((text) => {
          const lines = text.split(/\r?\n/).filter((line) => line.trim());
          return [...lines, ...addresses.filter((address) => !lines.includes(address))].join("\n");
        });
        // The sheet starts from these items' own options (when they share them), on a copy for this batch.
        setBatchComposer(reconvertComposer(items.map((item) => savedOptions(item)), composer, presets));
        navigate({ view: "convert" });
        setOptionsRequest((value) => value + 1);
        const count = files.length + addresses.length;
        announce(words.reconvertReady(count));
        if (gone.length) note({ id: "reconvert", tone: "warning", text: words.reconvertGone(gone.length), detail: gone.join("\n") });
        // LLM enhancement is one of the options the run may change: say at once when no model can serve it.
        if (!llmReady)
          note({
            id: "reconvert-model",
            tone: "warning",
            text: words.reconvertNoModel,
            ...(role === "admin" || userModels ? { action: { label: words.addModelAction, run: () => navigate({ view: "settings", section: "models" }) } } : {}),
          });
      } finally {
        reconverting.current = false;
      }
    },
    [maxItems, navigate, announce, note, llmReady, role, userModels, presets, composer],
  );
  const downloadArchive = useCallback(
    (path: string, name: string, key?: string) => {
      if (key) clearFailure(key);
      void download(path, name, features?.download_tickets === true).catch((error: unknown) => {
        if (key) return failAction(key, dicts[localeRef.current].downloadFailed, error);
        const [first = ""] = describe(error).text.split(/(?<=[.!?。！？])\s*/);
        note({ tone: "error", text: withLead(dicts[localeRef.current].downloadFailed, first, dicts[localeRef.current].toastLead) });
      });
    },
    [features, describe, note, clearFailure, failAction],
  );
  const stopJobs = useCallback(
    async (jobIds: string[], key: string) => {
      if (key.startsWith("job:")) clearFailure(key);
      mark(key, true);
      const result = await conversionsRef.current.stop(jobIds);
      mark(key, false);
      if (result.error && key.startsWith("job:")) failAction(key, dicts[localeRef.current].stopRemaining, result.error);
      else if (result.error) {
        const [first = ""] = describe(result.error).text.split(/(?<=[.!?。！？])\s*/);
        note({ tone: "error", text: withLead(dicts[localeRef.current].stopFailed, first, dicts[localeRef.current].toastLead) });
      } else if (result.stopping > 0) announce(dicts[localeRef.current].stopRequested(result.stopping));
    },
    [describe, note, announce, clearFailure, failAction],
  );
  const renameGroup = useCallback(
    async (jobId: string, label: string | null) => {
      clearFailure(`job:${jobId}`);
      const error = await conversionsRef.current.renameJob(jobId, label);
      if (error !== null) {
        failAction(`job:${jobId}`, dicts[localeRef.current].renameBatchFailed, error);
        return false;
      }
      return true;
    },
    [clearFailure, failAction],
  );
  const jobActions: JobActionsApi = {
    zip: (jobId) => downloadArchive(`/api/jobs/${encodeURIComponent(jobId)}/archive`, `markitai-${jobId}.zip`, `job:${jobId}`),
    retryFailed: (jobId) => void retryItems(conversionsRef.current.items.filter((item) => item.jobId === jobId), `job:${jobId}`),
    reconvert: (jobId) => void reconvert(conversionsRef.current.items.filter((item) => item.jobId === jobId)),
    stop: (jobId) => void stopJobs([jobId], `job:${jobId}`),
    remove: async (jobId) => {
      clearFailure(`job:${jobId}`);
      const error = await conversionsRef.current.removeJob(jobId);
      if (error !== null) {
        failAction(`job:${jobId}`, dicts[localeRef.current].deleteFailed, error);
        return false;
      }
      updateList({ selected: null, mode: OPEN_MODE });
      return true;
    },
    select: (key) => updateList({ selected: key, mode: OPEN_MODE }),
  };

  // Announce a newly settled item once (not on reloads or restored jobs).
  const settledBefore = useRef(new Map<string, string>());
  useEffect(() => {
    const next = new Map<string, string>();
    for (const item of conversions.items) {
      const state = `${item.status}/${item.finishedAt ?? ""}`;
      next.set(item.key, state);
      const before = settledBefore.current.get(item.key);
      if (before !== undefined && before !== state && (item.status === "done" || item.status === "error") && !conversions.restoredQuiet.has(item.jobId)) {
        announce(t.announceSettled(item.name, isFailed(item) ? t.statusFailed : t.statusDone));
      }
    }
    settledBefore.current = next;
  }, [conversions.items, t, announce]);

  // ---- notices from the store
  const submitError = conversions.submitError;
  const [tokenOpen, setTokenOpen] = useState(false);
  // A refused submission says why, in the interface language (the service's wording
  // under Details); the composer keeps its input, so Retry sends it again.
  const submitUrlsRef = useRef(submitUrls);
  submitUrlsRef.current = submitUrls;
  useEffect(() => {
    if (!submitError) return;
    const words = dicts[localeRef.current];
    if (submitError instanceof ApiError && submitError.status === 401) {
      note({ id: "submit", tone: "error", text: words.submitNeedsToken, action: { label: words.enterToken, run: () => setTokenOpen(true) } });
    } else {
      const why = describe(submitError);
      const [first = "", ...rest] = why.text.split(/(?<=[.!?。！？])\s*/);
      const detail = [rest.join(" ").trim(), why.detail].filter(Boolean).join("\n");
      note({
        id: "submit",
        tone: "error",
        text: withLead(words.submitFailedLead, first, words.toastLead),
        ...(detail ? { detail } : {}),
        ...(resendable(submitError)
          ? {
              action: {
                label: words.retryPlainVerb,
                run: () => {
                  dismiss("submit");
                  void submitUrlsRef.current(urlTextRef.current).then((sent) => sent && setUrlText(""));
                },
              },
            }
          : {}),
      });
    }
    conversions.clearSubmitError();
  }, [submitError]);
  const restoreFailed = conversions.restoreFailed.size > 0;
  useEffect(() => {
    if (restoreFailed) note({ id: "restore", tone: "warning", text: dicts[localeRef.current].restoreFailed, action: { label: dicts[localeRef.current].restoreRetry, run: () => void conversionsRef.current.retryRestore() } });
  }, [restoreFailed]);
  // Once sent, the toast counts the seconds the service has not answered yet.
  const [, setTick] = useState(0);
  const sentAt = upload?.sentAt;
  useEffect(() => {
    if (sentAt === undefined) return;
    const timer = setInterval(() => setTick((tick) => tick + 1), 1000);
    return () => clearInterval(timer);
  }, [sentAt]);
  const uploadText = (() => {
    if (!upload) return t.submitting;
    const waited = upload.sentAt === undefined ? 0 : Math.floor((Date.now() - upload.sentAt) / 1000);
    if (waited >= 3) return t.uploadWaiting(waited);
    if (upload.sentAt !== undefined) return t.uploadDone;
    if (!(upload.total > 0)) return upload.loaded > 0 ? t.uploadUnknown(fmtBytes(upload.loaded)) : t.submitting;
    if (upload.loaded >= upload.total) return t.uploadDone;
    return t.uploadProgress(Math.min(99, Math.floor((upload.loaded / upload.total) * 100)), fmtBytes(upload.loaded), fmtBytes(upload.total));
  })();
  // ---- updating a loopback server (v1.24): the entry, its card, the held Convert and the restart
  const typedRef = useRef(false);
  typedRef.current = urlText.trim() !== "" || staged !== null;
  const update = useUpdate({
    caps,
    hasUnsaved: () => typedRef.current || hasUnsaved(),
    onFailure: (error) => {
      const [first = ""] = describe(error).text.split(/(?<=[.!?。！？])\s*/);
      note({ id: "update", tone: "error", text: first });
    },
    onReloadOffer: (version) =>
      note({ id: "update-done", tone: "success", line: true, text: dicts[localeRef.current].updDone(version), action: { label: dicts[localeRef.current].updReload, run: () => location.reload() } }),
    onBack: () => {
      refreshCaps();
      void conversionsRef.current.refresh();
    },
  });
  // The tab reloaded into the new version: say so once, with the release notes.
  useEffect(() => {
    const version = takeUpdated();
    if (version === null) return;
    note({
      id: "update-done",
      tone: "success",
      line: true,
      text: dicts[localeRef.current].updDone(version),
      action: { label: dicts[localeRef.current].updNotes, href: notesFor(sourceUrl, version) },
    });
  }, []);
  // Desktop menu bar "Check for Updates…" (or programmatic trigger) dispatches `markitai:check-updates`.
  // When `/api/update` is enabled, preventDefault() claims the check and runs the workbench flow;
  // in Desktop `--supervised` mode (no `caps.update`), the host runs the release check and pushes
  // `{ phase: "checking" | "result" | "limited" | "error" | "cancel", ... }` back on the same event.
  const menuUpdateCheck = useRef<"idle" | "pending" | "checking">("idle");
  const menuUpdateTimer = useRef<number | null>(null);
  const desktopRestartWarned = useRef(false);
  const [desktopChecking, setDesktopChecking] = useState(false);
  const clearMenuUpdateTimer = useCallback(() => {
    if (menuUpdateTimer.current !== null) {
      window.clearTimeout(menuUpdateTimer.current);
      menuUpdateTimer.current = null;
    }
  }, []);
  const armMenuUpdateTimer = useCallback(() => {
    clearMenuUpdateTimer();
    menuUpdateTimer.current = window.setTimeout(() => {
      menuUpdateTimer.current = null;
      menuUpdateCheck.current = "idle";
      setDesktopChecking(false);
      dismiss("update-check");
    }, CHECK_TIMEOUT_MS);
  }, [clearMenuUpdateTimer, dismiss]);
  const updateRef = useRef(update);
  updateRef.current = update;
  const sourceUrlRef = useRef(sourceUrl);
  sourceUrlRef.current = sourceUrl;
  useEffect(() => {
    const onCheckUpdates = (event: Event) => {
      const detail = (event as CustomEvent<Record<string, unknown> | null>).detail;
      const words = dicts[localeRef.current];
      if (!detail || typeof detail !== "object") {
        const cur = updateRef.current;
        if (cur.manual === null) return;
        event.preventDefault();
        if (cur.look === "busy") {
          cur.setOpen(true);
          return;
        }
        if (cur.manual.disabled) {
          const text = checkText(words, cur.manual.view);
          if (text) {
            if (cur.manual.view.phase === "checking") {
              note({ id: "update-check", tone: "progress", busy: true, line: true, text });
            } else {
              note({ id: "update-check", tone: cur.manual.view.phase === "limited" ? "warning" : "success", line: true, text });
            }
          }
          return;
        }
        menuUpdateCheck.current = "pending";
        note({ id: "update-check", tone: "progress", busy: true, line: true, text: words.updChecking });
        armMenuUpdateTimer();
        try {
          cur.manual.run();
        } catch {
          clearMenuUpdateTimer();
          menuUpdateCheck.current = "idle";
          dismiss("update-check");
        }
        return;
      }
      const running = capsRef.current?.build?.version ?? capsRef.current?.version ?? "";
      const confirmDesktopRestart = (version: string) => {
        clearMenuUpdateTimer();
        if ((typedRef.current || hasUnsaved()) && !desktopRestartWarned.current) {
          desktopRestartWarned.current = true;
          const curWords = dicts[localeRef.current];
          note({
            id: "update-check",
            tone: "warning",
            sticky: true,
            text: curWords.updDesktopUnsavedRestart,
            action: { label: curWords.updDesktopRestartNow, primary: true, run: () => confirmDesktopRestart(version) },
          });
          return;
        }
        desktopRestartWarned.current = false;
        menuUpdateCheck.current = "idle";
        note({
          id: "update-check",
          tone: "progress",
          busy: true,
          line: true,
          text: dicts[localeRef.current].updDesktopRestarting,
        });
        triggerDesktopRestart(version);
      };
      if (detail.phase === "checking") {
        setDesktopChecking(true);
      } else if (
        detail.phase === "result" ||
        detail.phase === "ready" ||
        detail.phase === "downloaded" ||
        detail.phase === "limited" ||
        detail.phase === "error" ||
        detail.phase === "cancel"
      ) {
        setDesktopChecking(false);
      }
      if (detail.phase === "ready" || detail.phase === "cancel") {
        desktopRestartWarned.current = false;
      }
      const outcome = resolveDesktopUpdateEvent(detail, {
        words,
        running,
        sourceUrl: sourceUrlRef.current,
        compareSemver,
        onInstall: (version) => {
          clearMenuUpdateTimer();
          desktopRestartWarned.current = false;
          note({
            id: "update-check",
            tone: "progress",
            busy: true,
            line: true,
            text: dicts[localeRef.current].updDesktopDownloading(version),
          });
          triggerDesktopInstall(version);
        },
        onRestart: confirmDesktopRestart,
      });
      if (outcome.kind === "note") {
        event.preventDefault();
        if (outcome.armTimer) armMenuUpdateTimer();
        else clearMenuUpdateTimer();
        note(outcome.note);
      } else if (outcome.kind === "cancel") {
        event.preventDefault();
        clearMenuUpdateTimer();
        menuUpdateCheck.current = "idle";
        dismiss("update-check");
      }
    };
    window.addEventListener("markitai:check-updates", onCheckUpdates);
    return () => {
      window.removeEventListener("markitai:check-updates", onCheckUpdates);
      clearMenuUpdateTimer();
    };
  }, [note, dismiss, armMenuUpdateTimer, clearMenuUpdateTimer]);
  useEffect(() => {
    if (menuUpdateCheck.current === "idle") return;
    const view = update.manual?.view;
    if (view?.phase === "checking") {
      menuUpdateCheck.current = "checking";
      return;
    }
    const words = dicts[localeRef.current];
    if (update.open) {
      clearMenuUpdateTimer();
      menuUpdateCheck.current = "idle";
      dismiss("update-check");
    } else if (view?.phase === "current") {
      clearMenuUpdateTimer();
      menuUpdateCheck.current = "idle";
      note({ id: "update-check", tone: "success", line: true, text: words.updLatest(view.version) });
    } else if (view?.phase === "offline") {
      clearMenuUpdateTimer();
      menuUpdateCheck.current = "idle";
      note({ id: "update-check", tone: "error", line: true, text: words.updErrOffline(view.host) });
    } else if (view?.phase === "limited") {
      clearMenuUpdateTimer();
      menuUpdateCheck.current = "idle";
      note({ id: "update-check", tone: "warning", line: true, text: words.updRetryAt(view.time, view.tomorrow) });
    } else if (menuUpdateCheck.current === "checking") {
      clearMenuUpdateTimer();
      menuUpdateCheck.current = "idle";
      dismiss("update-check");
    }
  }, [update.manual?.view, update.open, note, dismiss, clearMenuUpdateTimer]);
  const updateTarget = update.status?.target ?? update.status?.latest ?? "";
  // Another tab (or `markitai update`) is updating, or this card is closed: a neutral progress note while conversions are held.
  const updateNote: Note | null =
    update.holding && !update.open
      ? { id: "update-busy", tone: "progress", text: update.reconnecting || update.status?.state === "restarting" ? t.updRestartNote : t.updBusyNote(updateTarget), busy: true, line: true }
      : null;

  const relayNote: Note | null = relaySnap.active
    ? {
        id: "relay-capture",
        tone: "progress",
        busy: true,
        line: true,
        announceKey: `relay-run:${relaySnap.runId}`,
        text:
          relaySnap.total > 1
            ? t.relayRunProgress(relaySnap.index, relaySnap.total, relaySnap.active.domain)
            : relaySnap.active.source === "auto"
              ? t.relayAutoFallbackToast(relaySnap.active.domain)
              : t.relaySessionCapturingToast(relaySnap.active.domain),
        action: {
          label: relaySnap.total > 1 ? t.relayCancelAll : t.cancel,
          run: () => {
            const wasAuto = relaySnap.hasAuto;
            relayRunRef.current?.cancelAll();
            if (wasAuto && relayAutoFallbackRef.current) {
              const words = dicts[localeRef.current];
              note({
                id: "relay-cancelled",
                tone: "warning",
                text: words.relayAutoCancelledToast,
                action: {
                  label: words.relayTurnOffAutoFallback,
                  run: () => updateRelayAutoFallback(false),
                },
              });
            }
          },
        },
        secondaryAction:
          role === "admin" && features?.config_edit === true
            ? { label: t.settingsTitle, run: () => navigate({ view: "settings", section: "config" }) }
            : undefined,
      }
    : null;

  // Regular notices + singleton progress slot (`NoticeStack` keeps the progress slot immune to MAX_NOTES eviction).
  const stack: Note[] = [
    ...notes,
    ...(updateNote ? [updateNote] : []),
    ...(relayNote ? [relayNote] : []),
    ...(submitting ? [{ id: "upload", tone: "progress" as const, text: uploadText, busy: true as const, action: { label: t.cancelSubmit, run: cancelSubmit } }] : []),
  ];

  const composerPanel = (
    <OptionsPanel
      t={t}
      state={shownComposer}
      presets={presets}
      llmReady={llmReady}
      needsModel={role === "user" && !userModels ? t.advNeedsModelAdmin : t.advNeedsModel}
      onAddModel={role === "admin" || userModels ? () => navigate({ view: "settings", section: "models" }) : undefined}
      cloudflare={caps?.remote_services?.cloudflare}
      urls={urls}
      staged={staged?.files ?? []}
      announce={announce}
      busy={submitting || cloudflare.pending !== null}
      openRequest={optionsRequest}
      onOpenRequestHandled={() => setOptionsRequest(0)}
      textOnly={features?.text_only === true}
      documentJson={features?.document_json === true}
      ocrLanguages={features?.ocr_lang === true ? (caps?.ocr_languages ?? null) : null}
      serverOcrLang={caps?.ocr_lang ?? "en"}
      ocrAllPages={features?.ocr_all_pages === true}
      pageMarkers={features?.page_markers === true}
      localOnly={role === "user"}
      defaults={defaults.control}
      onChange={(next) => {
        if (batchRef.current === null) defaults.touch();
        setShownComposer(next);
      }}
      onFiles={(files) => submitFiles(files)}
      onFolder={submitFolder}
      source={(tools) => {
        const urlLines = urlText
          .split(/\r?\n/)
          .map((line) => line.trim())
          .filter(Boolean).length;
        const stagedCount = staged?.files.length ?? 0;
        const isBatchDraft =
          urlLines > 1 ||
          stagedCount > 1 ||
          (stagedCount >= 1 && urlLines >= 1) ||
          Boolean(staged?.label) ||
          batchLabel.trim() !== "";
        return (
          <UrlInput
            t={t}
            text={urlText}
            onText={setUrlText}
            onConvert={submitUrls}
            busy={submitting || cloudflare.pending !== null}
            staged={staged}
            onClearStaged={() => setStaged(null)}
            onRemoveStaged={(file) => setStaged((current) => (current ? removeStaged(current, file) : null))}
            batchLabel={batchLabel}
            onBatchLabel={(value) => {
              batchLabelDirty.current = true;
              setBatchLabel(value);
            }}
            showBatchLabel={features?.job_labels === true && isBatchDraft}
            tools={tools}
            held={update.holding}
            pickedAt={pickedAt}
          />
        );
      }}
    />
  );

  const labelWords: LabelWords = { files: t.nFiles, pages: t.nPages, filesAndPages: t.filesAndPages };
  const ctx: InspectorContext = {
    t,
    locale,
    llmReady,
    excerpts: features?.result_excerpt === true,
    documentJson: features?.document_json === true,
    itemArchive: features?.item_archive === true,
    compare: features?.original === true,
    cancel: features?.cancel === true,
    retentionDays: caps?.limits.history_retention_days ?? null,
    // v1.15: a user token opens a Models page of its own.
    admin: role === "admin" || userModels,
    browserSettings: role === "admin" && features?.browser_settings === true,
    clipInbox: role === "admin" && features?.clip_inbox === true,
    docsUrl,
    busy,
    labelWords,
    describe,
    failure: null,
    presets,
  };
  const waiting = waitingJobs(conversions.items, conversions.jobs);
  const retryable = conversions.items.filter((item) => (isFailed(item) || item.skipReason === "user_stopped") && canRetry(item));

  // A selection that no longer exists (deleted, expired) falls back to the
  // overview; when it came with the address (a bookmark, a shared link), a
  // notice says why the page shows something else.
  const selected = listState.selected;
  const linked = useRef(listState.selected);
  const [gone, setGone] = useState(false);
  useEffect(() => {
    if (selected !== null) setGone(false);
    if (selected === null || !conversions.loaded) return;
    const exists = selected.startsWith("job:") ? selected.slice(4) in conversions.jobs : conversions.items.some((item) => item.key === selected);
    if (exists || conversions.restoreFailed.size > 0) return;
    updateList({ selected: null, mode: OPEN_MODE });
    if (selected === linked.current) setGone(true);
    linked.current = null;
  }, [selected, conversions.items, conversions.jobs, conversions.loaded]);
  const retentionDays = caps?.limits.history_retention_days;
  const gonePanel: PanelState | null = gone
    ? { icon: "LinkBreak", title: t.goneTitle, text: retentionDays ? t.goneTextDays(retentionDays) : t.goneText, secondary: { label: t.showAllConversions, run: () => setGone(false) } }
    : null;
  // The saved conversions cannot be listed: why, and the way on.
  const rateLimitMessage =
    authThrottled !== null
      ? `${apiErrorText(locale, { reason: "auth_rate_limited" })?.text ?? t.accessRefused}${authThrottled > 0 ? ` (${authThrottled}s)` : ""}`
      : null;
  const blocked: PanelState | null = unauthorized
    ? rateLimitMessage !== null
      ? {
          icon: "Key",
          title: t.tokenNeededTitle,
          text: rateLimitMessage,
          primary: { label: t.tryNow, run: () => void refreshCaps() },
        }
      : { icon: "Key", title: t.tokenNeededTitle, text: t.listNeedsToken, primary: { label: t.enterToken, run: () => setTokenOpen(true) } }
    : offline
      ? { icon: "Plugs", title: t.serverDownTitle, text: t.serverDownText, secondary: { label: t.tryNow, run: () => void refreshCaps() } }
      : conversions.loadError
        ? { icon: "WarningCircle", title: t.listBlockedTitle, text: t.listLoadFailed, secondary: { label: t.retryLoad, run: () => void conversions.refresh() }, tone: "error" }
        : null;

  const recent = useMemo(() => submissions(conversions.jobs, conversions.items).slice(0, 3), [conversions.jobs, conversions.items]);

  let page;
  if (route.view === "jobs") {
    const ConversionsPage = viewersChunk?.ConversionsPage;
    page = ConversionsPage ? (
      <ConversionsPage
        t={t}
        locale={locale}
        phone={compact}
        jobs={conversions.jobs}
        items={conversions.items}
        loaded={conversions.loaded}
        blocked={blocked}
        gone={gonePanel}
        selected={selected}
        mode={listState.mode}
        filter={filter}
        query={query}
        expanded={expandedGroups}
        ctx={ctx}
        itemActions={itemActions}
        jobActions={jobActions}
        labelWords={labelWords}
        compareAvailable={features?.original === true}
        originalCapture={features?.original_capture === true}
        supervised={caps?.supervised === true}
        head={{
          stopping: busy.has("all:stop"),
          retrying: busy.has("all:retry"),
          waiting: waiting.length > 0,
          retryable: retryable.length,
          canZip: conversions.items.some((item) => item.status === "done") && conversions.activeCount === 0,
          onStop: () => void stopJobs(waiting, "all:stop"),
          onRetry: () => void retryItems(conversions.items, "all:retry"),
          onZip: () => downloadArchive("/api/history/archive", "markitai-all.zip"),
        }}
        onSelect={(key, _from, nextMode) => updateList({ selected: key, mode: key === null ? OPEN_MODE : (nextMode ?? listState.mode) })}
        onMode={(mode) => updateList({ selected, mode })}
        onNewConversion={() => navigate({ view: "convert" })}
        onCopied={() => note({ tone: "success", text: dicts[localeRef.current].copied })}
        onFilter={setFilter}
        onQuery={setQuery}
        onToggleGroup={(jobId, open) =>
          setExpandedGroups((previous) => {
            const next = new Set(previous);
            const shouldOpen = open ?? !next.has(jobId);
            if (shouldOpen) next.add(jobId);
            else next.delete(jobId);
            return next;
          })
        }
        onToggleAllGroups={(jobIds, open) =>
          setExpandedGroups((previous) => {
            const next = new Set(previous);
            for (const id of jobIds) {
              if (open) next.add(id);
              else next.delete(id);
            }
            return next;
          })
        }
        onRenameGroup={features?.job_rename === true ? renameGroup : undefined}
        only={only}
        onOnly={(keys) => {
          setOnly(keys);
          // Showing everything again keeps the entry: Back still returns to the window "Show items" came from.
          const entry = listEntry();
          if (keys === null && entryOnly(entry)) history.replaceState(entry?.wb === ONLY_ENTRY ? null : { ...entry, only: undefined }, "");
        }}
        // Explicit filterOnly intent (e.g. clicking a cause group or status pill) narrows the list
        // even for a single item; plain single-item notice clicks open that item directly.
        onShowItems={(keys: string[], opts?: ShowItemsOptions) => {
          const first = keys[0];
          if (!opts?.filterOnly && keys.length === 1 && first) updateList({ selected: first, mode: "inspector" }, true);
          else if (keys.length > 0) {
            const keySet = new Set(keys);
            const ownerJobs = new Set<string>();
            for (const item of conversionsRef.current.items) {
              if (keySet.has(item.key)) ownerJobs.add(item.jobId);
            }
            if (ownerJobs.size > 0) {
              setExpandedGroups((prev) => {
                const next = new Set(prev);
                for (const id of ownerJobs) next.add(id);
                return next;
              });
            }
            history.pushState({ wb: ONLY_ENTRY, only: keys }, "", "/jobs");
            setListState({ selected: null, mode: OPEN_MODE });
            setOnly(keys);
            setFilter("all");
            setQuery("");
          }
        }}
        downloadAll={itemArchive}
        announce={announce}
        describe={describe}
        onReconvert={(chosen) => void reconvert(chosen)}
        onDeleteMany={async (jobIds, chosen) => {
          const words = dicts[localeRef.current];
          const result = await conversionsRef.current.removeMany(jobIds, chosen);
          const { removed, failed } = result;
          if (selected !== null && !isJobKey(selected) && !conversionsRef.current.items.some((item) => item.key === selected)) updateList({ selected: null, mode: OPEN_MODE });
          if (!failed.length) {
            note({ tone: "success", text: words.deletedMany(removed) });
            return result;
          }
          const [first] = failed;
          const why = first ? describe(first.error).text.split(/(?<=[.!?。！？])\s*/)[0] ?? "" : "";
          note({ tone: "error", text: words.deletedSome(removed, failed.length, first ? displayName(first.item.name) : "", why) });
          return result;
        }}
      />
    ) : (
      <div class="page">
        <p class="pane-note">{t.loading}</p>
      </div>
    );
  } else if (route.view === "missing") {
    page = (
      <div class="page page-missing">
        <StateBlock
          heading="h1"
          icon="Compass"
          title={t.notFoundTitle}
          text={t.notFoundText(route.path)}
          primary={{ label: t.navConvert, run: () => navigate({ view: "convert" }) }}
          secondary={{ label: t.conversions, run: () => navigate({ view: "jobs" }) }}
        />
      </div>
    );
  } else if (route.view === "settings") {
    const section = route.section ?? (compact ? null : "appearance");
    if (settingsChunk === null) {
      page = (
        <div class="page">
          <p class="pane-note">{t.loading}</p>
        </div>
      );
    } else {
      const { SettingsIndex, ConfigSettings, ModelsSettings, AppearanceSettings, AccessSettings } = settingsChunk;
      const authDisabled = caps?.access?.auth_required === false && !unauthorized;
      page =
        section === null ? (
          <div class="page">
            <SettingsIndex
              t={t}
              unauthorized={unauthorized}
              offline={offline}
              version={versionInfo}
              sourceUrl={sourceUrl}
              sections={sections}
              user={role === "user"}
              updateCheck={caps?.update ? <UpdateCheck t={t} update={update} place="phone" /> : undefined}
              onNavigate={navigate}
            />
          </div>
        ) : caps === null && !unauthorized && ADMIN_SECTIONS.has(section) ? (
          // Who is asking is not known yet: an admin page waits rather than ask as the wrong one.
          <div class="page">
            <p class="pane-note">{t.loading}</p>
          </div>
        ) : section === "access" && authDisabled ? (
          <div class="page">
            <AccessSettings
              t={t}
              locale={locale}
              unauthorized={false}
              authDisabled
              canRegenerate={false}
              userTokens={false}
              describe={describe}
              onToken={() => undefined}
            />
          </div>
        ) : !sections.includes(section) ? (
          <div class="page">
            <StateBlock
              heading="h1"
              icon="Key"
              title={role === "user" ? t.adminOnlyTitle : t.notFoundTitle}
              text={role === "user" ? t.adminOnlyText : t.notFoundText(routePath(route))}
              primary={{ label: t.navAppearance, run: () => navigate({ view: "settings", section: "appearance" }) }}
            />
          </div>
        ) : section === "config" ? (
          <div class="page">
            <ConfigSettings
              key={role}
              t={t}
              scope={role === "user" ? "user" : "admin"}
              retentionEditable={caps?.implementation === "rust"}
              browserEditable={role === "admin" && features?.browser_settings === true}
              clipInbox={role === "admin" && features?.clip_inbox === true}
              relayDomains={relayDomains}
              onRelayDomainsChange={setRelayDomains}
              openWebPageMode={openWebPageMode}
              onOpenWebPageModeChange={updateOpenWebPageMode}
              relayAutoFallback={relayAutoFallback}
              onRelayAutoFallbackChange={updateRelayAutoFallback}
              onOpenCookieImport={(domain) => setCookieImport({ domain })}
              updateCheck={
                role !== "admin"
                  ? null
                  : update.manual !== null
                    ? {
                        checking: update.manual.view.phase === "checking",
                        disabled: update.manual.disabled,
                        title: checkTitle(t, update.manual.checkedAt, update.manual.now),
                        run: () => {
                          if (update.look === "busy") {
                            update.setOpen(true);
                            return;
                          }
                          if (!update.manual || update.manual.disabled) return;
                          menuUpdateCheck.current = "pending";
                          note({ id: "update-check", tone: "progress", busy: true, line: true, text: t.updChecking });
                          armMenuUpdateTimer();
                          try {
                            update.manual.run();
                          } catch {
                            clearMenuUpdateTimer();
                            menuUpdateCheck.current = "idle";
                            dismiss("update-check");
                          }
                        },
                      }
                    : hasDesktopUpdateBridge()
                      ? {
                          checking: desktopChecking,
                          disabled: desktopChecking,
                          title: t.configUpdateCheckNow,
                          run: () => {
                            if (desktopChecking) return;
                            setDesktopChecking(true);
                            note({ id: "update-check", tone: "progress", busy: true, line: true, text: t.updChecking });
                            armMenuUpdateTimer();
                            triggerDesktopCheck();
                          },
                        }
                      : null
              }
              describe={describe}
              onSaved={refreshCaps}
            />
          </div>
        ) : section === "models" ? (
          <div class="page">
            <ModelsSettings
              key={role}
              t={t}
              locale={locale}
              scope={role === "user" ? "user" : "admin"}
              canShare={role === "admin" && userModels}
              onSaved={refreshCaps}
              announce={announce}
              describe={describe}
            />
          </div>
        ) : section === "appearance" ? (
          <div class="page">
            <AppearanceSettings
              t={t}
              locale={locale}
              onLocale={chooseLocale}
              userAccess={role === "user" ? { label: caps?.access?.label ?? null } : null}
            />
          </div>
        ) : (
          <div class="page">
            <AccessSettings
              t={t}
              locale={locale}
              unauthorized={unauthorized}
              authThrottled={authThrottled}
              canRegenerate={features?.token_regenerate === true}
              userTokens={features?.user_tokens === true && role === "admin" && !unauthorized}
              describe={describe}
              onToken={async () => {
                invalidateOriginalStore();
                conversions.clearSubmitError();
                const status = await refreshCaps();
                if (status === "ok") {
                  void conversions.refresh();
                  void conversions.retryRestore();
                }
                return status;
              }}
            />
          </div>
        );
    }
  } else {
    page = (
      <ConvertPage
        t={t}
        composer={composerPanel}
        recent={recent}
        blocked={conversions.loaded ? null : blocked}
        labelWords={labelWords}
        onOpen={(key) => {
          setRoute({ view: "jobs" });
          updateList({ selected: key, mode: OPEN_MODE }, true);
        }}
      />
    );
  }

  return (
    <>
      <Shell
        t={t}
        route={route}
        version={versionInfo}
        docsUrl={docsUrl}
        sourceUrl={sourceUrl}
        active={conversions.activeCount}
        total={conversions.items.length}
        collapsed={collapsedSidebar}
        onToggle={toggleSidebar}
        onNavigate={navigate}
        sections={sections}
        updateLook={update.look}
        updateOpen={update.open}
        onToggleUpdate={() => update.setOpen(!update.open)}
        updateEntry={(place) => <UpdateEntry t={t} update={update} place={place} />}
        updateCheck={caps?.update ? <UpdateCheck t={t} update={update} place="sidebar" /> : undefined}
        onOpenLink={openSourcePage}
      >
        {page}
      </Shell>
      {update.open && update.look !== null && (
        <UpdatePanel t={t} update={update} phone={compact} onCopied={(ok) => note({ tone: ok ? "success" : "error", text: ok ? t.copied : t.copyFailed })} />
      )}
      {cloudflare.pending && cloudflare.scope && (
        <CloudflareDialog
          t={t}
          scope={cloudflare.scope}
          reason={cloudflare.reason}
          retry={cloudflare.pending.retry}
          requestCount={cloudflare.pending.requests.length}
          onClose={() => cloudflare.finish(false)}
          onConfirm={() => cloudflare.finish(true)}
        />
      )}
      {tokenOpen && (
        <TokenDialog
          t={t}
          onClose={() => setTokenOpen(false)}
          onSubmit={(value) => {
            setToken(value);
            invalidateOriginalStore();
            setTokenOpen(false);
            setUnauthorized(false);
            setAuthThrottled(null);
            conversions.clearSubmitError();
            void refreshCaps().then((status) => {
              if (status === "ok") {
                void conversions.refresh();
                void conversions.retryRestore();
              }
            });
          }}
        />
      )}
      {cookieImport !== null && (
        <CookieImportDialog
          t={t}
          initialDomain={cookieImport.domain}
          canOpenFullDiskAccess={role === "admin" && features?.browser_settings === true}
          onClose={() => setCookieImport(null)}
          onImported={({ domains, importedCount, autoReuseEnabled }) => {
            if (autoReuseEnabled && domains.length > 0) {
              setRelayDomains(readRelayDomains());
            }
            const words = dicts[localeRef.current];
            if (importedCount > 0) {
              note({
                id: "cookie-import-done",
                tone: "success",
                text: words.cookieImportSuccessToast(domains.length, importedCount),
              });
            } else {
              note({ id: "cookie-import-done", tone: "warning", text: words.cookieImportEmptyToast });
            }
          }}
        />
      )}
      <NoticeStack label={t.notificationsLabel} closeLabel={t.dismiss} detailsLabel={t.toastDetails} lead={t.toastLead} notes={stack} onDismiss={dismiss} />
      <DropOverlay
        label={t.dropToConvert}
        suspended={tokenOpen || cookieImport !== null || cloudflare.pending !== null || route.view === "settings" || (route.view === "jobs" && listState.selected !== null)}
        limit={maxItems}
        onFiles={(files) => submitFiles(files)}
        onFolder={submitWalked}
      />
      <div class="sr-only" role="status" aria-live="polite">
        {live}
      </div>
    </>
  );
}


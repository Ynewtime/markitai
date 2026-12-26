// The frame of every view: a left sidebar with the two work views, the
// settings sections (nav label strictly matches page H1), external links, and
// one quiet version/build button in `.sidebar-foot` (P6, P7, P8). Collapses to
// a 60px icon rail (`Ctrl+B`/`⌘B`, suppressed whenever `LayerStack` has an open
// layer); on compact screens (`<= 760px`) switches to top bar + bottom tab bar.
import type { ComponentChildren } from "preact";
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";
import { commitLabel, type VersionLine } from "../lib/build.ts";
import type { Dict } from "../i18n/index.ts";
import { browserPlatform, isMacPlatform, isSidebarShortcut, isTypingTarget, sidebarShortcut } from "../lib/keys.ts";
import { ownClick, routePath, type Route, type Section } from "../lib/route.ts";
import { hasOpenLayer } from "../ui/layer-stack.ts";
import { useLayer } from "../ui/use-layer.ts";
import { Icon, Logo } from "./icons.tsx";
import type { IconName } from "./icon-paths.ts";

export const SIDEBAR_KEY = "markitai.sidebar";

function storedCollapsed(): boolean {
  try {
    return localStorage.getItem(SIDEBAR_KEY) === "collapsed";
  } catch {
    return false;
  }
}

export function useSidebar(): [boolean, () => void] {
  const [collapsed, setCollapsed] = useState(storedCollapsed);
  useEffect(() => {
    document.documentElement.toggleAttribute("data-rail", collapsed);
    try {
      if (collapsed) localStorage.setItem(SIDEBAR_KEY, "collapsed");
      else localStorage.removeItem(SIDEBAR_KEY);
    } catch {
      /* The choice lasts for this page only. */
    }
  }, [collapsed]);
  return [collapsed, useCallback(() => setCollapsed((value) => !value), [])];
}

function NavLink({
  to,
  icon,
  label,
  current,
  onNavigate,
  children,
}: {
  to: Route;
  icon: IconName;
  label: string;
  current: boolean;
  onNavigate: (route: Route) => void;
  children?: ComponentChildren;
}) {
  return (
    <a
      href={routePath(to)}
      class={current ? "nav-link is-on" : "nav-link"}
      aria-current={current ? "page" : undefined}
      data-tip={label}
      onClick={(event) => {
        const desktop = document.documentElement.hasAttribute("data-shell");
        if (!desktop && !ownClick(event)) return;
        event.preventDefault();
        onNavigate(to);
      }}
    >
      <Icon name={icon} size={17} />
      <span class="nav-text">{label}</span>
      {children}
    </a>
  );
}

function External({
  href,
  label,
  icon,
  note,
  onOpen,
}: {
  href: string;
  label: string;
  icon: IconName;
  note: string;
  onOpen?: (url: string, event?: MouseEvent) => void;
}) {
  return (
    <a
      class="nav-link is-external"
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      data-tip={label}
      onClick={onOpen ? (event) => onOpen(href, event) : undefined}
    >
      <Icon name={icon} size={17} />
      <span class="nav-text">{label}</span>
      <span class="sr-only"> {note}</span>
    </a>
  );
}

export interface ShellProps {
  t: Dict;
  route: Route;
  version: VersionLine | null;
  docsUrl: string;
  sourceUrl: string;
  /** Items converting or waiting, for the live mark. */
  active: number;
  total: number;
  collapsed: boolean;
  onToggle: () => void;
  onNavigate: (route: Route) => void;
  /** The settings pages this token may open, in sidebar order. */
  sections: Section[];
  /** Update state badge/popover opener for the consolidated version button (`P7`). */
  updateLook?: "available" | "busy" | "failed" | null;
  updateOpen?: boolean;
  onToggleUpdate?: () => void;
  /** Phone top bar update entry (`components/update.tsx`). */
  updateEntry?: (place: "sidebar" | "phone") => ComponentChildren;
  updateCheck?: ComponentChildren;
  /** Optional click router for Docs / GitHub links (respects the desktop open-web-page preference). */
  onOpenLink?: (url: string, event?: MouseEvent) => void;
  children: ComponentChildren;
}

const SECTION_ICONS: Record<Section, IconName> = { appearance: "Palette", models: "Cpu", access: "Key", config: "FileCode" };

/** How long the green "all done" dot stays before it fades, and the fade. */
const DONE_MS = 6000;
const FADE_MS = 160;

/** After the last conversion ends: "shown", then "leaving" (fading), then "none". */
function useFinished(active: number): "none" | "shown" | "leaving" {
  const [state, setState] = useState<"none" | "shown" | "leaving">("none");
  const before = useRef(active);
  useEffect(() => {
    const was = before.current;
    before.current = active;
    if (active > 0) {
      setState("none");
      return;
    }
    if (was === 0) return;
    setState("shown");
    const fade = setTimeout(() => setState("leaving"), DONE_MS);
    const clear = setTimeout(() => setState("none"), DONE_MS + FADE_MS);
    return () => {
      clearTimeout(fade);
      clearTimeout(clear);
    };
  }, [active]);
  return state;
}

function BuildInfoPopover({
  t,
  version,
  sourceUrl,
  updateCheck,
  anchor,
  onClose,
}: {
  t: Dict;
  version: VersionLine;
  sourceUrl: string;
  updateCheck?: ComponentChildren;
  anchor: { current: HTMLButtonElement | null };
  onClose: () => void;
}) {
  const card = useRef<HTMLDivElement>(null);
  const [place, setPlace] = useState<{ left: number; top: number } | null>(null);
  const commit = commitLabel(version);
  const displayVersion = `v${version.parts.version.replace(/^v/i, "")}`;

  useLayoutEffect(() => {
    const reposition = () => {
      const rect = anchor.current?.getBoundingClientRect();
      const sidebar = document.getElementById("sidebar")?.getBoundingClientRect();
      if (!rect) return;
      const boxHeight = card.current?.offsetHeight || 120;
      const top = Math.max(12, Math.min(rect.bottom - boxHeight, window.innerHeight - boxHeight - 12));
      setPlace({ left: (sidebar?.right ?? rect.right) + 8, top });
    };
    reposition();
    const frame = requestAnimationFrame(reposition);
    window.addEventListener("resize", reposition);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", reposition);
    };
  }, [anchor]);

  useLayer({
    open: true,
    kind: "popover",
    modal: false,
    getHost: () => card.current,
    onDismiss: () => {
      onClose();
      requestAnimationFrame(() => anchor.current?.focus({ preventScroll: true }));
    },
    onOutside: (target) => Boolean(card.current?.contains(target) || anchor.current?.contains(target)),
    onOutsideDismiss: onClose,
  });

  return (
    <div
      ref={card}
      class="menu build-pop"
      role="dialog"
      aria-label={`Markitai ${displayVersion}`}
      style={place ? { left: `${place.left}px`, top: `${place.top}px` } : { visibility: "hidden" }}
    >
      <div class="build-pop-head">
        <strong>Markitai {displayVersion}</strong>
        {updateCheck}
      </div>
      <div class="build-pop-meta">
        {version.parts.compactDate && <span>Build {version.parts.compactDate}</span>}
        {commit && (
          <a class="build-commit" href={sourceUrl} target="_blank" rel="noopener noreferrer">
            {commit}
            <span class="sr-only"> GitHub {t.opensNewTab}</span>
          </a>
        )}
      </div>
    </div>
  );
}

export function Shell({
  t,
  route,
  version,
  docsUrl,
  sourceUrl,
  active,
  total,
  collapsed,
  onToggle,
  onNavigate,
  sections,
  updateLook = null,
  updateOpen = false,
  onToggleUpdate,
  updateEntry,
  updateCheck,
  onOpenLink,
  children,
}: ShellProps) {
  const [mac] = useState(() => isMacPlatform(browserPlatform()));
  const shortcut = sidebarShortcut(mac);
  const [buildPopOpen, setBuildPopOpen] = useState(false);
  const versionBtn = useRef<HTMLButtonElement>(null);

  // In native desktop shells, dim the active sidebar tint while the window is unfocused.
  useEffect(() => {
    const root = document.documentElement;
    if (!root.hasAttribute("data-shell")) return;
    const onActive = () => root.removeAttribute("data-window");
    const onInactive = () => root.setAttribute("data-window", "inactive");
    if (typeof document.hasFocus === "function" && !document.hasFocus()) onInactive();
    window.addEventListener("focus", onActive);
    window.addEventListener("blur", onInactive);
    return () => {
      window.removeEventListener("focus", onActive);
      window.removeEventListener("blur", onInactive);
      root.removeAttribute("data-window");
    };
  }, []);
  // Ctrl+B / ⌘B folds or unfolds the sidebar: never while typing, never over an open LayerStack overlay,
  // and never on compact screens without a sidebar.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || !isSidebarShortcut(event, mac)) return;
      if (isTypingTarget(event.target as Element | null) || isTypingTarget(document.activeElement)) return;
      if (hasOpenLayer()) return;
      if (!document.getElementById("sidebar")?.getClientRects().length) return;
      event.preventDefault();
      onToggle();
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [mac, onToggle]);

  useEffect(() => {
    if (updateLook !== null) setBuildPopOpen(false);
  }, [updateLook]);

  const section = route.view === "settings" ? route.section ?? sections[0] ?? "appearance" : null;
  // Nav label matches page H1 across all sections (P6).
  const sectionLabels: Record<Section, string> = {
    appearance: t.navAppearance,
    models: t.navModels,
    access: t.accessTitle,
    config: t.navConfig,
  };
  const settingsLink = (to: Section, icon: IconName, label: string) => (
    <NavLink to={{ view: "settings", section: to }} icon={icon} label={label} current={section === to} onNavigate={onNavigate} />
  );
  const finished = useFinished(active);
  const live =
    active > 0 ? (
      <span class="live-dot" role="img" aria-label={t.navLive(active)}>
        <span />
      </span>
    ) : (
      finished !== "none" && (
        <span class={finished === "leaving" ? "live-dot is-done is-leaving" : "live-dot is-done"} role="img" aria-label={t.navAllDone}>
          <span />
        </span>
      )
    );
  const count = total > 0 && <span class="nav-count">{total}</span>;
  const displayVersion = version ? `v${version.parts.version.replace(/^v/i, "")}` : null;
  const versionExpanded = updateLook !== null ? updateOpen : buildPopOpen;

  return (
    <div class="shell">
      <a class="skip-link" href="#main">
        {t.skipToContent}
      </a>
      <aside id="sidebar" class="sidebar" aria-label={t.sidebarAria}>
        <div class="sidebar-head">
          <button
            type="button"
            class="rail-toggle"
            aria-controls="sidebar"
            aria-expanded={!collapsed}
            aria-label={collapsed ? t.expandSidebar : t.collapseSidebar}
            aria-keyshortcuts={shortcut.aria}
            data-tip={`${collapsed ? t.expandSidebar : t.collapseSidebar} ${shortcut.label}`}
            title={collapsed ? undefined : `${t.collapseSidebar} ${shortcut.label}`}
            onClick={onToggle}
          >
            <Icon name="SidebarSimple" size={17} />
          </button>
          <a
            class="brand"
            href="/"
            aria-label={t.homeAria}
            data-tip="Markitai"
            onClick={(event) => {
              const desktop = document.documentElement.hasAttribute("data-shell");
              if (!desktop && !ownClick(event)) return;
              event.preventDefault();
              onNavigate({ view: "convert" });
            }}
          >
            <Logo size={22} />
            <span class="brand-name">Markitai</span>
          </a>
        </div>
        <nav class="nav-group" aria-label={t.workNavAria}>
          <NavLink to={{ view: "convert" }} icon="Plus" label={t.navConvert} current={route.view === "convert"} onNavigate={onNavigate} />
          <NavLink to={{ view: "jobs" }} icon="Files" label={t.conversions} current={route.view === "jobs"} onNavigate={onNavigate}>
            {live}
            {count}
          </NavLink>
        </nav>
        <nav class="nav-group" aria-labelledby="nav-settings-title">
          <p id="nav-settings-title" class="nav-title">
            {t.settingsTitle}
          </p>
          {sections.map((entry) => settingsLink(entry, SECTION_ICONS[entry], sectionLabels[entry]))}
        </nav>
        <div class="sidebar-foot">
          <External href={docsUrl} label={t.docsLabel} icon="BookOpen" note={t.opensNewTab} onOpen={onOpenLink} />
          <External href={sourceUrl} label="GitHub" icon="GithubLogo" note={t.opensNewTab} onOpen={onOpenLink} />
          {version && displayVersion && (
            <button
              ref={versionBtn}
              type="button"
              class={`sidebar-version${updateLook ? ` is-${updateLook}` : ""}${versionExpanded ? " is-on" : ""}`}
              aria-haspopup="dialog"
              aria-expanded={versionExpanded}
              data-upd-entry={updateLook !== null ? "" : undefined}
              data-tip={`Markitai ${displayVersion}`}
              title={t.buildTitle(version.parts)}
              onClick={() => {
                if (updateLook !== null && onToggleUpdate) onToggleUpdate();
                else setBuildPopOpen((open) => !open);
              }}
            >
              <span class="sidebar-version-icon" aria-hidden="true">
                {updateLook === "busy" ? (
                  <span class="spinner" />
                ) : updateLook === "failed" ? (
                  <Icon name="WarningCircle" size={14} />
                ) : updateLook === "available" ? (
                  <Icon name="ArrowCircleUp" size={14} />
                ) : (
                  <Icon name="Info" size={14} />
                )}
              </span>
              <span class="nav-text sidebar-version-text">Markitai {displayVersion}</span>
              {updateLook === "available" && <span class="upd-dot" aria-hidden="true" />}
            </button>
          )}
        </div>
      </aside>
      {buildPopOpen && version && updateLook === null && (
        <BuildInfoPopover
          t={t}
          version={version}
          sourceUrl={sourceUrl}
          updateCheck={updateCheck}
          anchor={versionBtn}
          onClose={() => setBuildPopOpen(false)}
        />
      )}
      <div class="main-col">
        <header class="phone-top">
          <a
            class="brand"
            href="/"
            aria-label={t.homeAria}
            onClick={(event) => {
              const desktop = document.documentElement.hasAttribute("data-shell");
              if (!desktop && !ownClick(event)) return;
              event.preventDefault();
              onNavigate({ view: "convert" });
            }}
          >
            <Logo size={22} />
            <span class="brand-name">Markitai</span>
          </a>
          <span class="phone-links">
            {updateEntry?.("phone")}
            <a class="icon-btn" href={docsUrl} target="_blank" rel="noopener noreferrer" aria-label={t.docsLabel} aria-describedby="phone-links-note" onClick={onOpenLink ? (event) => onOpenLink(docsUrl, event) : undefined}>
              <Icon name="BookOpen" size={19} />
            </a>
            <a class="icon-btn" href={sourceUrl} target="_blank" rel="noopener noreferrer" aria-label="GitHub" aria-describedby="phone-links-note" onClick={onOpenLink ? (event) => onOpenLink(sourceUrl, event) : undefined}>
              <Icon name="GithubLogo" size={19} />
            </a>
            <span id="phone-links-note" hidden>
              {t.opensNewTab}
            </span>
          </span>
        </header>
        <main id="main" tabIndex={-1}>
          {children}
        </main>
      </div>
      <nav class="tabbar" aria-label={t.workNavAria}>
        <NavLink to={{ view: "convert" }} icon="Plus" label={t.navConvert} current={route.view === "convert"} onNavigate={onNavigate} />
        <NavLink to={{ view: "jobs" }} icon="Files" label={t.conversions} current={route.view === "jobs"} onNavigate={onNavigate}>
          {live}
        </NavLink>
        <NavLink to={{ view: "settings", section: null }} icon="Gear" label={t.settingsTitle} current={route.view === "settings"} onNavigate={onNavigate} />
      </nav>
    </div>
  );
}

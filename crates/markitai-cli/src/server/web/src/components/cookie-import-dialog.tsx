// Codex/Claude-inspired 3-step local Chrome Profile -> Site -> Cookie import dialog.
// Decrypts selected site cookies natively in macOS directly into Markitai's isolated
// persistent WKWebsiteDataStore without ever exposing cookie values to JS or HTTP.
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import { openFullDiskAccessSettings } from "../api/client.ts";
import { useModal } from "../hooks/use-modal.ts";
import type { Dict } from "../i18n/index.ts";
import {
  addRelayDomains,
  extractBaseDomain,
  importChromeCookies,
  listChromeProfiles,
  listChromeProfileSites,
  type ChromeProfileInfo,
  type ChromeSiteEntry,
} from "../lib/relay-session.ts";
import { Icon } from "./icons.tsx";

export interface CookieImportDialogProps {
  t: Dict;
  /** Optional site domain (e.g. "bilibili.com") to pin to the top and pre-select. */
  initialDomain?: string;
  /** Whether backend exposes macOS Full Disk Access settings shortcut. */
  canOpenFullDiskAccess?: boolean;
  onClose: () => void;
  onImported: (result: { domains: string[]; importedCount: number; autoReuseEnabled: boolean }) => void;
}

export function CookieImportDialog({
  t,
  initialDomain,
  canOpenFullDiskAccess = true,
  onClose,
  onImported,
}: CookieImportDialogProps) {
  const dialog = useRef<HTMLDivElement>(null);

  const preferredDomain = useMemo(() => (initialDomain ? extractBaseDomain(initialDomain) : null), [initialDomain]);

  const [loadingProfiles, setLoadingProfiles] = useState(true);
  const [profiles, setProfiles] = useState<ChromeProfileInfo[]>([]);
  const [permissionBlocked, setPermissionBlocked] = useState<string[]>([]);
  const [selectedProfileId, setSelectedProfileId] = useState<string | null>(null);

  const [loadingSites, setLoadingSites] = useState(false);
  const [sites, setSites] = useState<ChromeSiteEntry[]>([]);
  const [maxDomains, setMaxDomains] = useState(64);
  const [siteQuery, setSiteQuery] = useState("");
  const [selectedDomains, setSelectedDomains] = useState<Set<string>>(() => new Set());
  const [autoReuse, setAutoReuse] = useState(true);

  const [importing, setImporting] = useState(false);
  const [errorText, setErrorText] = useState<string | null>(null);
  const [openingDiskAuth, setOpeningDiskAuth] = useState(false);
  const importingRef = useRef(false);
  importingRef.current = importing;

  useModal(dialog, onClose, { isBusy: () => importingRef.current });

  const siteLoadEpoch = useRef(0);

  const errorForCode = (code?: string, limit?: number): string => {
    if (code === "keychain_denied") return t.cookieImportErrKeychainDenied;
    if (code === "keychain_not_found") return t.cookieImportErrKeychainMissing;
    if (code === "permission_denied") return t.cookieImportErrPermission;
    if (code === "too_many_domains") return t.cookieImportErrTooMany(limit ?? maxDomains);
    return t.cookieImportErrGeneric;
  };

  const loadProfiles = async () => {
    setLoadingProfiles(true);
    setErrorText(null);
    const res = await listChromeProfiles();
    setProfiles(res.profiles);
    setPermissionBlocked(res.permissionBlocked);
    setLoadingProfiles(false);
    setSelectedProfileId((prev) => {
      if (prev && res.profiles.some((p) => p.id === prev)) return prev;
      return res.profiles[0]?.id ?? null;
    });
  };

  useEffect(() => {
    void loadProfiles();
  }, []);

  useEffect(() => {
    if (!selectedProfileId) {
      setSites([]);
      setSelectedDomains(new Set());
      setLoadingSites(false);
      return;
    }
    const epoch = ++siteLoadEpoch.current;
    // Clear previous profile's sites and selections synchronously so switching profiles
    // can never submit profile A's selected sites against profile B while loading.
    setSites([]);
    setSelectedDomains(new Set());
    setLoadingSites(true);
    setErrorText(null);
    void listChromeProfileSites(selectedProfileId).then((res) => {
      if (siteLoadEpoch.current !== epoch) return;
      setLoadingSites(false);
      if (!res.ok) {
        setSites([]);
        setSelectedDomains(new Set());
        setErrorText(errorForCode(res.errorCode));
        return;
      }
      setSites(res.sites);
      if (typeof res.maxDomains === "number" && res.maxDomains > 0) setMaxDomains(res.maxDomains);
      if (preferredDomain && res.sites.some((s) => s.domain === preferredDomain)) {
        setSelectedDomains(new Set([preferredDomain]));
      } else {
        setSelectedDomains(new Set());
      }
    });
  }, [selectedProfileId, preferredDomain]);

  const orderedSites = useMemo(() => {
    const q = siteQuery.trim().toLowerCase();
    const filtered = q
      ? sites.filter((s) => s.domain.includes(q) || s.hosts.some((h) => h.toLowerCase().includes(q)))
      : sites;
    if (!preferredDomain) return filtered;
    const pinned: ChromeSiteEntry[] = [];
    const rest: ChromeSiteEntry[] = [];
    for (const s of filtered) {
      if (s.domain === preferredDomain) pinned.push(s);
      else rest.push(s);
    }
    return [...pinned, ...rest];
  }, [sites, siteQuery, preferredDomain]);

  const selectedCookieTotal = useMemo(() => {
    let total = 0;
    for (const s of sites) {
      if (selectedDomains.has(s.domain)) total += s.cookieCount;
    }
    return total;
  }, [sites, selectedDomains]);

  const atLimit = selectedDomains.size >= maxDomains;

  const toggleDomain = (domain: string) => {
    setSelectedDomains((prev) => {
      const next = new Set(prev);
      if (next.has(domain)) next.delete(domain);
      else if (next.size < maxDomains) next.add(domain);
      return next;
    });
  };

  const visibleDomains = useMemo(() => orderedSites.map((s) => s.domain), [orderedSites]);
  const visibleSelectedCount = useMemo(
    () => visibleDomains.filter((d) => selectedDomains.has(d)).length,
    [visibleDomains, selectedDomains],
  );
  const selectableCap = Math.min(visibleDomains.length, maxDomains);
  const allVisibleSelected = visibleDomains.length > 0 && visibleSelectedCount >= selectableCap && (visibleDomains.length <= maxDomains || selectedDomains.size >= maxDomains);
  const someVisibleSelected = visibleSelectedCount > 0 && !allVisibleSelected;
  const selectAllLabel = visibleDomains.length > maxDomains ? t.cookieImportSelectFirstN(maxDomains) : t.cookieImportSelectAllN(visibleDomains.length);

  const toggleAllVisible = () => {
    setSelectedDomains((prev) => {
      const next = new Set(prev);
      if (allVisibleSelected) {
        for (const d of visibleDomains) next.delete(d);
      } else {
        for (const d of visibleDomains) {
          if (next.size >= maxDomains) break;
          next.add(d);
        }
      }
      return next;
    });
  };

  const clearSelected = () => setSelectedDomains(new Set());

  const handleOpenDiskAccess = async () => {
    setOpeningDiskAuth(true);
    try {
      await openFullDiskAccessSettings();
    } catch {
      /* Ignore when backend does not support the macOS shortcut. */
    } finally {
      setOpeningDiskAuth(false);
    }
  };

  const runImport = async () => {
    if (!selectedProfileId || loadingSites || selectedDomains.size === 0 || importing) return;
    if (selectedDomains.size > maxDomains) {
      setErrorText(t.cookieImportErrTooMany(maxDomains));
      return;
    }
    setImporting(true);
    setErrorText(null);
    const chosen = [...selectedDomains];
    const res = await importChromeCookies(selectedProfileId, chosen);
    setImporting(false);
    if (!res.ok) {
      if (typeof res.maxDomains === "number" && res.maxDomains > 0) setMaxDomains(res.maxDomains);
      setErrorText(errorForCode(res.errorCode, res.maxDomains));
      return;
    }
    // Only authorize domains that actually had >= 1 verified cookie committed into WebKit.
    const verifiedDomains = res.importedCount > 0 ? res.domains : [];
    if (autoReuse && verifiedDomains.length > 0) {
      addRelayDomains(verifiedDomains);
    }
    onImported({ domains: verifiedDomains, importedCount: res.importedCount, autoReuseEnabled: autoReuse && verifiedDomains.length > 0 });
    onClose();
  };

  return (
    <div class="veil" onMouseDown={(event) => { if (event.target === event.currentTarget && !importing) onClose(); }}>
      <div ref={dialog} class="dialog cookie-dialog" role="dialog" aria-modal="true" aria-labelledby="cookie-import-title" tabIndex={-1}>
        <div class="dialog-head">
          <div class="cookie-dialog-head-copy">
            <h2 id="cookie-import-title" class="dialog-title">{t.cookieImportTitle}</h2>
            <p class="cookie-dialog-sub">{t.cookieImportDesc}</p>
          </div>
          <button type="button" class="icon-btn" aria-label={t.close} disabled={importing} onClick={onClose}>
            <Icon name="X" size={16} />
          </button>
        </div>

        <div class="dialog-body cookie-dialog-body">
          {/* Step 1: Select browser profile */}
          <section class="cookie-step" aria-labelledby="cookie-step-profile">
            <div class="cookie-step-head">
              <h3 id="cookie-step-profile">{t.cookieImportStepProfile}</h3>
              <button type="button" class="text-link" disabled={loadingProfiles || importing} onClick={() => void loadProfiles()}>
                {t.cookieImportRefresh}
              </button>
            </div>
            {loadingProfiles ? (
              <p class="cookie-muted">{t.cookieImportLoadingProfiles}</p>
            ) : profiles.length === 0 && permissionBlocked.length > 0 ? (
              <div class="config-browser-auth is-warn">
                <div class="config-browser-auth-copy">
                  <p class="config-browser-auth-title">
                    <Icon name="Warning" size={14} />
                    {t.cookieImportPermTitle}
                  </p>
                  <p class="config-browser-auth-desc">{t.cookieImportPermDesc(permissionBlocked.join(" / "))}</p>
                </div>
                {canOpenFullDiskAccess && (
                  <div class="config-browser-auth-actions">
                    <button type="button" class="btn btn-sm" disabled={openingDiskAuth} onClick={() => void handleOpenDiskAccess()}>
                      {t.cookieImportOpenSettings}
                    </button>
                  </div>
                )}
              </div>
            ) : profiles.length === 0 ? (
              <p class="cookie-muted">{t.cookieImportNoProfiles}</p>
            ) : (
              <div class="cookie-profile-grid" role="radiogroup" aria-label={t.cookieImportStepProfile}>
                {profiles.map((prof) => {
                  const active = prof.id === selectedProfileId;
                  return (
                    <button
                      key={prof.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      class={active ? "cookie-profile-card is-on" : "cookie-profile-card"}
                      disabled={importing}
                      onClick={() => setSelectedProfileId(prof.id)}
                    >
                      <span class="cookie-profile-main">
                        <span class="cookie-profile-browser">{prof.browserName}</span>
                        <span class="cookie-profile-name">{prof.profileName}</span>
                      </span>
                      {prof.account && <span class="cookie-profile-account">{prof.account}</span>}
                    </button>
                  );
                })}
              </div>
            )}
          </section>

          {/* Step 2: Select sites */}
          {selectedProfileId && (
            <section class="cookie-step" aria-labelledby="cookie-step-sites">
              <div class="cookie-step-head">
                <h3 id="cookie-step-sites">{t.cookieImportStepSites}</h3>
                {selectedDomains.size > 0 && (
                  <button type="button" class="text-link" disabled={importing} onClick={clearSelected}>
                    {t.cookieImportClearSelected}
                  </button>
                )}
              </div>
              <div class="cookie-site-toolbar">
                <button
                  type="button"
                  role="checkbox"
                  class={`row-check cookie-select-all is-${allVisibleSelected ? "on" : someVisibleSelected ? "mixed" : "off"}`}
                  aria-checked={someVisibleSelected ? "mixed" : allVisibleSelected}
                  aria-label={selectAllLabel}
                  title={selectAllLabel}
                  disabled={loadingSites || importing || visibleDomains.length === 0}
                  onClick={toggleAllVisible}
                >
                  {allVisibleSelected && <Icon name="Check" size={11} />}
                  {someVisibleSelected && <span class="check-dash" />}
                </button>
                <label class="search cookie-site-search">
                  <input
                    type="search"
                    value={siteQuery}
                    placeholder={t.cookieImportSearchPlaceholder}
                    disabled={loadingSites || importing}
                    onInput={(event) => setSiteQuery(event.currentTarget.value)}
                  />
                  <Icon name="MagnifyingGlass" size={14} />
                </label>
              </div>
              {(orderedSites.length > maxDomains || atLimit) && (
                <p class="cookie-limit-note" role="status">
                  {t.cookieImportLimitHint(maxDomains)}
                </p>
              )}
              {loadingSites ? (
                <p class="cookie-muted">{t.cookieImportLoadingSites}</p>
              ) : orderedSites.length === 0 ? (
                <p class="cookie-muted">{t.cookieImportNoSites}</p>
              ) : (
                <fieldset class="cookie-site-fieldset">
                  <legend class="sr-only">{t.cookieImportStepSites}</legend>
                  <ul class="cookie-site-list">
                    {orderedSites.map((site) => {
                      const checked = selectedDomains.has(site.domain);
                      const capBlocked = !checked && atLimit;
                      return (
                        <li key={site.domain}>
                          <label class={checked ? "cookie-site-row is-on" : capBlocked ? "cookie-site-row is-disabled" : "cookie-site-row"}>
                            <input
                              type="checkbox"
                              checked={checked}
                              disabled={importing || capBlocked}
                              onChange={() => toggleDomain(site.domain)}
                            />
                            <span class="cookie-site-domain">{site.domain}</span>
                            <span class="cookie-site-count">{t.cookieImportCookieCount(site.cookieCount)}</span>
                          </label>
                        </li>
                      );
                    })}
                  </ul>
                </fieldset>
              )}
            </section>
          )}

          {selectedProfileId && (
            <label class="cookie-reuse-toggle">
              <input
                type="checkbox"
                checked={autoReuse}
                disabled={importing}
                onChange={(event) => setAutoReuse(event.currentTarget.checked)}
              />
              <span>{t.cookieImportAutoReuseLabel}</span>
            </label>
          )}

          {errorText && (
            <p class="cookie-error" role="alert">
              <Icon name="Warning" size={14} />
              <span>{errorText}</span>
            </p>
          )}

          <div class="cookie-footer">
            <span class="cookie-summary">
              {selectedDomains.size > 0 ? t.cookieImportSummary(selectedDomains.size, selectedCookieTotal) : ""}
            </span>
            <div class="form-actions">
              <button type="button" class="btn btn-ghost" disabled={importing} onClick={onClose}>
                {t.cancel}
              </button>
              <button
                type="button"
                class="btn btn-primary"
                disabled={!selectedProfileId || loadingSites || selectedDomains.size === 0 || importing}
                aria-busy={importing || undefined}
                onClick={() => void runImport()}
              >
                {importing ? t.cookieImportWorking : t.cookieImportSubmit}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

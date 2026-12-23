// The service access token. It arrives in the URL fragment of the launch link
// (`#token=`; `?token=` is still accepted) and is removed from the address bar
// at once. Each tab keeps its own session token and signed-out state in
// `sessionStorage` so separate tabs stay isolated across accounts and signing
// out never falls back into another tab's account. Once the server confirms a
// credential (in non-supervised browser sessions), it is also persisted in
// same-origin `localStorage` for new tabs and restarts.

export const TOKEN_KEY = "markitai.service-token";
export const SIGNED_OUT_KEY = "markitai.signed-out";
const ROTATION_CHANNEL = "markitai.auth";

let current = "";
// Invalidate pending reads on sign-in even if both accounts have the same role.
export let tokenRevision = 0;

export interface TokenStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem?(key: string): void;
}

export interface LayeredTokenStore extends TokenStore {
  /** Promote a verified token to persistent same-origin storage (no-op in
   * supervised desktop shells or when this tab is signed out). */
  confirmPersistence(value: string): void;
}

function sessionStore(): TokenStore | null {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null;
  }
}

function persistentStore(): TokenStore | null {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

function isSupervisedShell(): boolean {
  try {
    return typeof document !== "undefined" && document.documentElement.hasAttribute("data-shell");
  } catch {
    return false;
  }
}

function clearKey(store: TokenStore | null, key: string): void {
  if (!store) return;
  try {
    if (store.removeItem) store.removeItem(key);
    else store.setItem(key, "");
  } catch {
    // Ignore storage errors.
  }
}

/** Combined store with strict per-tab account isolation:
 * - `sessionStorage` holds this tab's active token and explicit signed-out marker.
 * - `localStorage` is read only by fresh tabs that have neither a tab token nor
 *   a signed-out marker, and any restored token is immediately pinned into
 *   `sessionStorage` so other tabs cannot hijack this tab on reload.
 * - `setItem` writes only to `sessionStorage`; persistent storage is updated
 *   only after the server confirms the credential via `confirmPersistence`. */
export function createTokenStore(
  session: TokenStore | null,
  persist: TokenStore | null,
  allowPersist: () => boolean = () => !isSupervisedShell(),
): LayeredTokenStore | null {
  if (!session && !persist) return null;
  return {
    getItem(key) {
      if (key === TOKEN_KEY && session?.getItem(SIGNED_OUT_KEY) === "1") {
        return null;
      }
      const tab = session?.getItem(key);
      if (tab) return tab;
      const saved = persist?.getItem(key);
      if (saved) {
        if (key === TOKEN_KEY) {
          // Pin the restored token to this tab so a later sign-in in another
          // tab cannot silently change this tab's account on reload.
          try {
            session?.setItem(key, saved);
          } catch {
            // Ignore quota/private-mode errors.
          }
        }
        return saved;
      }
      return null;
    },
    setItem(key, value) {
      const prev = session?.getItem(key) ?? current;
      if (value) {
        if (key === TOKEN_KEY) clearKey(session, SIGNED_OUT_KEY);
        try {
          session?.setItem(key, value);
        } catch {
          // Ignore quota/private-mode errors.
        }
      } else {
        clearKey(session, key);
        if (key === TOKEN_KEY) {
          try {
            session?.setItem(SIGNED_OUT_KEY, "1");
          } catch {
            // Ignore quota/private-mode errors.
          }
        }
        try {
          const saved = persist?.getItem(key);
          if (saved && saved === prev) {
            clearKey(persist, key);
          }
        } catch {
          // Ignore storage errors.
        }
      }
    },
    confirmPersistence(value) {
      const trimmed = value.trim();
      if (!trimmed || !allowPersist()) return;
      if (session?.getItem(SIGNED_OUT_KEY) === "1") return;
      try {
        persist?.setItem(TOKEN_KEY, trimmed);
      } catch {
        // Ignore quota/private-mode errors.
      }
    },
  };
}

function defaultTokenStore(): LayeredTokenStore | null {
  return createTokenStore(sessionStore(), persistentStore());
}

/** Read the launch token from `href`, return the address without it. */
export function takeToken(href: string): { token: string | null; cleaned: string } {
  const url = new URL(href);
  const fragment = new URLSearchParams(url.hash.slice(1));
  const supplied = fragment.get("token") ?? url.searchParams.get("token");
  if (supplied === null) return { token: null, cleaned: href };
  fragment.delete("token");
  url.searchParams.delete("token");
  const hash = fragment.toString();
  return { token: supplied, cleaned: url.pathname + url.search + (hash ? `#${hash}` : "") };
}

/** Capture the token before anything is fetched. */
export function initToken(
  href: string = globalThis.location?.href ?? "",
  replace: (path: string) => void = (path) => globalThis.history?.replaceState(null, "", path),
  store: TokenStore | null = defaultTokenStore(),
): void {
  tokenRevision++;
  const { token, cleaned } = href ? takeToken(href) : { token: null, cleaned: href };
  if (token !== null) {
    current = token.trim();
    replace(cleaned);
    try {
      store?.setItem(TOKEN_KEY, current);
    } catch {
      /* The in-memory copy carries this tab. */
    }
    return;
  }
  try {
    current = store?.getItem(TOKEN_KEY) ?? "";
  } catch {
    current = "";
  }
}

export function setToken(value: string, store: TokenStore | null = defaultTokenStore()): void {
  tokenRevision++;
  const next = value.trim();
  try {
    store?.setItem(TOKEN_KEY, next);
  } catch {
    /* Memory only. */
  }
  current = next;
}

/** Persist the current token to `localStorage` after the server confirms it. */
export function confirmTokenPersistence(store: LayeredTokenStore | null = defaultTokenStore()): void {
  if (!current) return;
  try {
    store?.confirmPersistence(current);
  } catch {
    /* Memory/session only. */
  }
}

/** Replace this tab's token after an admin rotation, persist it, and notify
 * same-origin sibling tabs that hold the exact previous token so they adopt
 * the rotated credential without triggering stale-token 401s. */
export function rotateToken(next: string, store: LayeredTokenStore | null = defaultTokenStore()): void {
  const previous = current;
  const trimmed = next.trim();
  setToken(trimmed, store);
  confirmTokenPersistence(store);
  if (!previous || !trimmed || previous === trimmed || typeof BroadcastChannel !== "function") return;
  try {
    const channel = new BroadcastChannel(ROTATION_CHANNEL);
    channel.postMessage({ type: "rotated", previous, next: trimmed });
    channel.close();
  } catch {
    // BroadcastChannel unavailable in restricted contexts.
  }
}

/** Adopt a rotated token ONLY when this tab currently holds the exact previous
 * credential, preventing cross-account token switching. */
export function applyRotatedToken(
  previous: string,
  next: string,
  store: TokenStore | null = defaultTokenStore(),
): boolean {
  const trimmedNext = next.trim();
  if (!current || !previous || !trimmedNext || current !== previous || current === trimmedNext) {
    return false;
  }
  setToken(trimmedNext, store);
  return true;
}

/** Subscribe to admin token rotations from sibling tabs holding the same credential. */
export function onTokenRotated(
  handler: () => void,
  store: TokenStore | null = defaultTokenStore(),
): () => void {
  if (typeof BroadcastChannel !== "function") return () => {};
  try {
    const channel = new BroadcastChannel(ROTATION_CHANNEL);
    channel.onmessage = (event: MessageEvent) => {
      const data = event.data as { type?: unknown; previous?: unknown; next?: unknown } | null;
      if (
        data?.type === "rotated" &&
        typeof data.previous === "string" &&
        typeof data.next === "string" &&
        applyRotatedToken(data.previous, data.next, store)
      ) {
        handler();
      }
    };
    return () => channel.close();
  } catch {
    return () => {};
  }
}

export function hasToken(): boolean {
  return current !== "";
}

export function bearer(): Record<string, string> {
  return current ? { Authorization: `Bearer ${current}` } : {};
}

/** A URL of this service only: no other origin, scheme or embedded credentials.
 * The token never goes into a URL: requests send it as a header, event streams
 * are read with fetch, images are fetched as Blobs, and a download the browser
 * must open itself uses a single-use ticket (`/api/download-tickets`). */
export function serviceURL(path: string, origin: string = globalThis.location?.origin ?? "http://localhost"): URL {
  const url = new URL(path, origin);
  if (url.origin !== origin || !["http:", "https:"].includes(url.protocol) || url.username || url.password) {
    throw new Error("External service URL rejected");
  }
  return url;
}

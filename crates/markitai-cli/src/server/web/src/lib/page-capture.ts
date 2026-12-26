// Page capture packaging, Desktop native relay bridge, and zero-install Bookmarklet.
//
// Captured HTML is packaged with Chrome/Safari's standard Mark of the Web comment
// (`<!-- saved from url=(NNNN)https://... -->`) and a `<base href="...">` element so
// markitai's existing site readers (Bilibili, Medium, Zhihu, WeChat, X, etc.) and
// relative URL resolver work identically across both the Rust and Python backends
// via the standard `POST /api/jobs` file upload contract.

const MAX_CAPTURE_BYTES = 50 * 1024 * 1024;
const MAX_FILENAME_STEM = 88;
// Mirrors `crates/markitai-core/src/fetch/policy.rs::secret_parameter`:
// preserves non-secret names like `zip_code` or `country-code` while stripping
// `sid`, `jwt`, `code`, `token`, `key`, `secret`, `password`, `signature`, etc.
const SECRET_SUBSTRINGS = ["token", "key", "secret", "password", "signature", "credential"];
const SECRET_WHOLE = new Set(["apikey", "auth", "code", "key", "pass", "pw", "pwd", "sid", "sig", "ticket"]);
const SECRET_PARTS = new Set([
  "assertion",
  "authorization",
  "auth",
  "bearer",
  "credential",
  "credentials",
  "jwt",
  "otp",
  "passcode",
  "passphrase",
  "passwd",
  "password",
  "pwd",
  "saml",
  "session",
  "secret",
  "signature",
  "ticket",
  "token",
]);

function normalizeParamIdentifier(key: string): string {
  return key
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

export function isSecretParam(key: string): boolean {
  const lower = key.toLowerCase();
  if (SECRET_SUBSTRINGS.some((word) => lower.includes(word))) return true;
  const normalized = normalizeParamIdentifier(key);
  if (SECRET_WHOLE.has(normalized)) return true;
  const parts = new Set(normalized.split("_").filter(Boolean));
  if (parts.has("api") && parts.has("key")) return true;
  if (parts.has("key") && (parts.has("auth") || parts.has("access"))) return true;
  if (parts.has("pass") && parts.has("phrase")) return true;
  for (const part of parts) {
    if (SECRET_PARTS.has(part)) return true;
  }
  return false;
}

export interface CapturedPage {
  html: string;
  url: string;
  title: string;
}

export interface PackagedCapture {
  filename: string;
  content: string;
  url: string;
  file: File;
}

/** Whether the native Desktop shell exposes an interactive browser relay window. */
export function isDesktopRelayAvailable(): boolean {
  try {
    return typeof document !== "undefined" && document.documentElement?.dataset?.relay === "1";
  } catch {
    return false;
  }
}

/** Strip secret query parameters from a query string (stopping before any secondary `#`). */
function sanitizeQueryString(rawQuery: string): string {
  const queryPart = rawQuery.split("#")[0] ?? "";
  const params = new URLSearchParams(queryPart);
  for (const key of [...params.keys()]) {
    if (isSecretParam(key)) {
      params.delete(key);
    }
  }
  return params.toString();
}

/** Validate and normalize an HTTP(S) URL, stripping embedded credentials, sensitive
 * query parameters (including SPA hash-route queries), and non-route fragments so
 * secrets are never written into saved HTML. */
export function sanitizeCaptureUrl(raw: string): string | null {
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (!parsed.hostname) return null;
    parsed.username = "";
    parsed.password = "";
    const keys = [...parsed.searchParams.keys()];
    for (const key of keys) {
      if (isSecretParam(key)) {
        parsed.searchParams.delete(key);
      }
    }
    // Keep SPA hash routes (#/..., #!...) with their query parameters sanitized,
    // and strip ordinary anchor/token fragments.
    if (parsed.hash) {
      if (!/^#[!/]/.test(parsed.hash)) {
        parsed.hash = "";
      } else {
        const hashBody = parsed.hash.slice(1);
        const qIdx = hashBody.indexOf("?");
        if (qIdx >= 0) {
          const routePath = hashBody.slice(0, qIdx);
          const cleaned = sanitizeQueryString(hashBody.slice(qIdx + 1));
          parsed.hash = cleaned ? `#${routePath}?${cleaned}` : `#${routePath}`;
        } else if (/^![^/]*=/.test(hashBody)) {
          const cleaned = sanitizeQueryString(hashBody.slice(1));
          parsed.hash = cleaned ? `#!${cleaned}` : "";
        } else {
          const subHash = hashBody.indexOf("#");
          if (subHash >= 0) parsed.hash = `#${hashBody.slice(0, subHash)}`;
        }
      }
    }
    return parsed.href;
  } catch {
    return null;
  }
}

/** Send a structured message to the native Desktop shell across macOS, Linux and Windows.
 * Prefers the platform preload bridge (`window.__mwPost`), which handles each WebView's
 * wire format (object on macOS WKWebView, JSON string on WebKitGTK Linux and WebView2 Windows). */
export function postDesktopMessage(method: string, args: unknown[]): boolean {
  try {
    const win = window as unknown as {
      __mwPost?: (method: string, args: unknown[]) => void;
      webkit?: { messageHandlers?: { markitaiWeb?: { postMessage: (msg: unknown) => void } } };
      chrome?: { webview?: { postMessage: (msg: string) => void } };
    };
    if (typeof win.__mwPost === "function") {
      win.__mwPost(method, args);
      return true;
    }
    const shell = typeof document !== "undefined" ? document.documentElement?.dataset?.shell : undefined;
    if (win.webkit?.messageHandlers?.markitaiWeb) {
      const payload = { method, args };
      win.webkit.messageHandlers.markitaiWeb.postMessage(shell === "linux" ? JSON.stringify(payload) : payload);
      return true;
    }
    if (win.chrome?.webview?.postMessage) {
      win.chrome.webview.postMessage(JSON.stringify({ method, args }));
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

/** Ask the native Desktop shell to open the embedded right-side browser pane (optionally at `rawUrl`
 * bound to an explicit `operationId`, `intent`, and optional `reason` such as `"verification_required"`). */
export function openDesktopRelay(
  rawUrl?: string,
  operationId = "",
  intent: "browse" | "retry" | "stage" = "browse",
  reason?: "verification_required",
): boolean {
  if (!isDesktopRelayAvailable()) return false;
  const args = (target: string): unknown[] => (reason ? [target, operationId, intent, reason] : [target, operationId, intent]);
  if (!rawUrl || !rawUrl.trim()) {
    return postDesktopMessage("OpenRelay", args(""));
  }
  if (rawUrl.includes("REDACTED")) return false;
  const url = sanitizeCaptureUrl(rawUrl);
  if (!url) return false;
  return postDesktopMessage("OpenRelay", args(url));
}

/** Close the embedded right-side browser pane in the native Desktop shell. */
export function closeDesktopRelay(operationId = ""): boolean {
  if (!isDesktopRelayAvailable()) return false;
  return postDesktopMessage("CloseRelay", operationId ? [operationId] : []);
}

/** Bring the native Desktop shell window to the foreground (no-op in ordinary browsers). */
export function focusDesktopWindow(): boolean {
  if (typeof document === "undefined" || !document.documentElement?.dataset?.shell) return false;
  return postDesktopMessage("FocusWindow", []);
}

function escapeAttr(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function utf8ByteLength(text: string): number {
  return new TextEncoder().encode(text).length;
}

/** Derive a readable, safe `.html` filename from the captured URL and optional title. */
export function captureFilename(url: string, title?: string): string {
  let stem = "";
  const cleanTitle = (title ?? "")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (cleanTitle) {
    stem = cleanTitle;
  } else {
    try {
      const parsed = new URL(url);
      const segs = parsed.pathname.split("/").filter(Boolean);
      const last = segs[segs.length - 1] ?? "";
      stem = [parsed.hostname.replace(/^www\./i, ""), decodeURIComponent(last)].filter(Boolean).join("-");
    } catch {
      stem = "captured-page";
    }
  }
  stem = stem
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, "_")
    .replace(/\.+$/g, "")
    .trim()
    .slice(0, MAX_FILENAME_STEM)
    .trim();
  if (!stem) stem = "captured-page";
  return /\.html?$/i.test(stem) ? stem : `${stem}.html`;
}

/** Match an HTML start tag respecting quoted attribute values (so `>` inside quotes never terminates early). */
function findStartTag(html: string, tagName: string): { start: number; end: number; raw: string } | null {
  const re = new RegExp(`<!--([\\s\\S]*?)-->|<${tagName}(?:\\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?>`, "gi");
  let match: RegExpExecArray | null;
  while ((match = re.exec(html)) !== null) {
    if (match[0].startsWith("<!--")) continue;
    return { start: match.index, end: match.index + match[0].length, raw: match[0] };
  }
  return null;
}

/** Ensure the HTML carries an absolute, sanitized `<base href="...">` outside comments,
 * resolving and sanitizing any existing absolute or relative `<base href>` against `url`. */
function ensureAbsoluteBaseHref(html: string, url: string): string {
  const existing = findStartTag(html, "base");
  if (existing) {
    const hrefMatch = /\bhref\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))/i.exec(existing.raw);
    if (hrefMatch) {
      const rawHref = (hrefMatch[1] ?? hrefMatch[2] ?? hrefMatch[3] ?? "")
        .trim()
        .replace(/&amp;/gi, "&")
        .replace(/&quot;/gi, '"')
        .replace(/&#39;/g, "'");
      let cleanBase: string | null = null;
      try {
        cleanBase = sanitizeCaptureUrl(new URL(rawHref, url).href);
      } catch {
        cleanBase = null;
      }
      const resolved = cleanBase ?? url;
      const replacedTag = existing.raw.replace(
        /\bhref\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/i,
        `href="${escapeAttr(resolved)}"`,
      );
      return `${html.slice(0, existing.start)}${replacedTag}${html.slice(existing.end)}`;
    }
  }
  const baseTag = `<base href="${escapeAttr(url)}">`;
  const head = findStartTag(html, "head");
  if (head) {
    return `${html.slice(0, head.end)}${baseTag}${html.slice(head.end)}`;
  }
  const htmlTag = findStartTag(html, "html");
  if (htmlTag) {
    return `${html.slice(0, htmlTag.end)}<head>${baseTag}</head>${html.slice(htmlTag.end)}`;
  }
  return `<head>${baseTag}</head>${html}`;
}

/** Package rendered HTML + source URL with authoritative leading `saved from url` comment and absolute `<base href>`. */
export function packageCapturedHtml(rawHtml: string, rawUrl: string, title?: string): PackagedCapture | null {
  const url = sanitizeCaptureUrl(rawUrl);
  if (!url) return null;
  const html = rawHtml.trim();
  if (!html || utf8ByteLength(html) > MAX_CAPTURE_BYTES) return null;

  // Strip any leading saved-from-url comment (ignore comments inside the body) and prepend the authoritative one.
  const withoutLeadingSaved = html.replace(/^(?:\uFEFF)?\s*(?:<!--\s*saved from url=[\s\S]*?-->\s*)+/i, "");
  const withBase = ensureAbsoluteBaseHref(withoutLeadingSaved, url);
  const len = String(utf8ByteLength(url)).padStart(4, "0");
  const enriched = `<!-- saved from url=(${len})${url} -->\n${withBase}`;
  if (utf8ByteLength(enriched) > MAX_CAPTURE_BYTES) return null;

  const filename = captureFilename(url, title);
  const file = new File([enriched], filename, { type: "text/html;charset=utf-8" });
  return { filename, content: enriched, url, file };
}

/** Validate an incoming capture payload from Desktop native relay or Bookmarklet postMessage. */
export function parseCapturePayload(raw: unknown, requireType: boolean): CapturedPage | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  if (requireType && obj.type !== "markitai:capture") return null;
  if (typeof obj.html !== "string" || typeof obj.url !== "string") return null;
  const url = sanitizeCaptureUrl(obj.url);
  if (!url) return null;
  const html = obj.html.trim();
  if (!html || utf8ByteLength(html) > MAX_CAPTURE_BYTES) return null;
  const title = typeof obj.title === "string" ? obj.title.trim().slice(0, 240) : "";
  return { html, url, title };
}

/** Shared non-mutating DOM serializer source used by Bookmarklet (and verified by unit tests).
 * Maps original->clone elements BEFORE inserting adoptedStyleSheets so indices never drift,
 * and recursively flattens open Shadow DOMs up to depth 8 without mutating the live page. */
export const READONLY_SERIALIZE_EXPR = `(() => {
  const css = (s) => { try { return Array.from(s.cssRules, (r) => r.cssText).join("\\n"); } catch { return null; } };
  const root = document.documentElement;
  if (!root) return "";
  const clone = root.cloneNode(true);
  let seen = 0;
  const collect = (oRoot, cRoot) => {
    const ow = document.createTreeWalker(oRoot, 1);
    const cw = document.createTreeWalker(cRoot, 1);
    const shadows = [], styles = [];
    let on = oRoot, cn = cRoot;
    while (on && cn) {
      if (++seen > 200000) throw new Error("DOM limit");
      if (on.shadowRoot) shadows.push([on.shadowRoot, cn]);
      if (on.tagName === "STYLE" && on.sheet) styles.push([on.sheet, cn]);
      on = ow.nextNode(); cn = cw.nextNode();
    }
    return { shadows, styles };
  };
  const copyShadow = (shadow, target, depth) => {
    if (depth > 8) return;
    const frag = document.createDocumentFragment();
    for (const s of shadow.adoptedStyleSheets || []) {
      const t = css(s);
      if (t) { const el = document.createElement("style"); el.textContent = t; frag.appendChild(el); }
    }
    const nested = [];
    for (const ch of Array.from(shadow.childNodes)) {
      const cl = ch.cloneNode(true);
      if (ch.nodeType === 1) {
        const sub = collect(ch, cl);
        for (const [sh, st] of sub.styles) {
          const t = css(sh);
          if (t !== null) st.textContent = t;
        }
        nested.push(...sub.shadows);
      }
      frag.appendChild(cl);
    }
    for (const [subSh, subTg] of nested) copyShadow(subSh, subTg, depth + 1);
    target.appendChild(frag);
  };
  const top = collect(root, clone);
  for (const [sh, st] of top.styles) {
    const t = css(sh);
    if (t !== null) st.textContent = t;
  }
  const head = clone.querySelector("head") || clone;
  for (const s of document.adoptedStyleSheets || []) {
    const t = css(s);
    if (t) { const el = document.createElement("style"); el.textContent = t; head.appendChild(el); }
  }
  for (const [sh, tg] of top.shadows) copyShadow(sh, tg, 0);
  return (document.doctype ? new XMLSerializer().serializeToString(document.doctype) : "") + clone.outerHTML;
})()`;

/** Encode a bookmarklet script minimally so `%`, whitespace, quotes, `<`, `>`, and `#`
 * are URL-safe while keeping JS punctuation readable inside browser bookmark editors. */
function encodeBookmarklet(script: string): string {
  return `javascript:${script
    .replace(/%/g, "%25")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/[\s"<>#]/g, (ch) => encodeURIComponent(ch))}`;
}

/** Build a zero-install Bookmarklet (`javascript:...`) that works in Safari, Firefox, Chrome, and Edge.
 *
 * 1. Immediately verifies the active tab is an `http(s)` page (alerting instead of silently doing nothing on `chrome://newtab`).
 * 2. Opens the relay window synchronously inside the click gesture BEFORE serializing large DOMs so popup blockers
 *    and user-activation timeouts never drop the first click:
 *    - With `clipKey` (loopback `features.clip_inbox`): opens `/clip` and sends `{ type: "markitai:clip", nonce, key, url, title, html }`
 *      containing the persistent least-privilege clip key (can only stage unexecuted HTML drafts over loopback).
 *    - Without `clipKey` (legacy / non-loopback fallback): opens `/?relay=1&nonce=<nonce>` and transfers `{ type: "markitai:capture", ... }`.
 * 3. Serializes the current page non-destructively (lockstep mapping first, recursive open Shadow DOM + CSSOM).
 * 4. Reports explicit acknowledgement from `/clip` (`markitai:clip-done`), or an honest unconfirmed notice if the
 *    acknowledgement times out; falls back to downloading an offline `.html` file with a `script-src 'none'` CSP meta tag
 *    when the popup or `postMessage` channel is blocked.
 */
export function buildBookmarkletHref(workbenchOrigin: string, clipKey?: string | null): string {
  const origin = sanitizeCaptureUrl(workbenchOrigin);
  if (!origin) return "javascript:void(0)";
  const cleanOrigin = new URL(origin).origin;
  const cleanKey = typeof clipKey === "string" ? clipKey.trim() : "";
  const compactSerializer = READONLY_SERIALIZE_EXPR.replace(/\s+/g, " ");
  const script = `(()=>{try{const O=${JSON.stringify(cleanOrigin)};const K=${JSON.stringify(cleanKey)};const L=((typeof navigator!=="undefined"&&navigator.language)||"").toLowerCase();const ZH=L.startsWith("zh"),JA=L.startsWith("ja");const M=ZH?{open:"\\u8bf7\\u5148\\u6253\\u5f00\\u8981\\u526a\\u85cf\\u7684\\u7f51\\u9875\\uff0c\\u518d\\u70b9\\u51fb\\u6b64\\u4e66\\u7b7e\\u3002",sending:"Markitai\\uff1a\\u6b63\\u5728\\u53d1\\u9001\\u5230\\u5de5\\u4f5c\\u53f0\\u2026",ok:"\\u2713 \\u5df2\\u53d1\\u9001\\u5230 Markitai \\u5de5\\u4f5c\\u53f0",unconfirmed:"\\u5df2\\u53d1\\u51fa\\uff0c\\u8bf7\\u5728 Markitai \\u4e2d\\u786e\\u8ba4\\u662f\\u5426\\u6536\\u5230",saved:"\\u2713 \\u5df2\\u4fdd\\u5b58\\u4e3a HTML \\u6587\\u4ef6\\uff0c\\u62d6\\u5165 Markitai \\u5373\\u53ef\\u8f6c\\u6362",badKey:"Markitai \\u4e66\\u7b7e\\u5bc6\\u94a5\\u5df2\\u5931\\u6548\\uff0c\\u8bf7\\u91cd\\u65b0\\u62d6\\u5165\\u4e66\\u7b7e",fail:"Markitai \\u53d1\\u9001\\u5931\\u8d25"}:JA?{open:"\\u30af\\u30ea\\u30c3\\u30d7\\u3059\\u308b Web \\u30da\\u30fc\\u30b8\\u3092\\u958b\\u3044\\u3066\\u304b\\u3089\\u30af\\u30ea\\u30c3\\u30af\\u3057\\u3066\\u304f\\u3060\\u3055\\u3044\\u3002",sending:"Markitai\\uff1a\\u30ef\\u30fc\\u30af\\u30d9\\u30f3\\u30c1\\u3078\\u9001\\u4fe1\\u4e2d\\u2026",ok:"\\u2713 Markitai \\u306b\\u9001\\u4fe1\\u3057\\u307e\\u3057\\u305f",unconfirmed:"\\u9001\\u4fe1\\u3092\\u8a66\\u884c\\u3057\\u307e\\u3057\\u305f\\u3002Markitai \\u3067\\u53d7\\u4fe1\\u3092\\u78ba\\u8a8d\\u3057\\u3066\\u304f\\u3060\\u3055\\u3044",saved:"\\u2713 HTML \\u3068\\u3057\\u3066\\u4fdd\\u5b58\\u3057\\u307e\\u3057\\u305f\\uff08Markitai \\u306b\\u30c9\\u30ed\\u30c3\\u30d7\\uff09",badKey:"Markitai \\u30ad\\u30fc\\u304c\\u7121\\u52b9\\u3067\\u3059\\u3002\\u30d6\\u30c3\\u30af\\u30de\\u30fc\\u30af\\u30ec\\u30c3\\u30c8\\u3092\\u518d\\u53d6\\u5f97\\u3057\\u3066\\u304f\\u3060\\u3055\\u3044",fail:"Markitai \\u3078\\u306e\\u9001\\u4fe1\\u306b\\u5931\\u6557\\u3057\\u307e\\u3057\\u305f"}:{open:"Open a web page before clicking this Markitai bookmarklet.",sending:"Markitai: Sending to workbench\\u2026",ok:"\\u2713 Sent to Markitai",unconfirmed:"Sent; check Markitai to confirm receipt",saved:"\\u2713 Saved as HTML file (drop into Markitai)",badKey:"Markitai bookmarklet key outdated; re-drag from Settings",fail:"Markitai send failed"};const T0=(m,k,ms)=>{try{const b=document.body;if(!b||!document.createElement)return;let e=document.getElementById&&document.getElementById("markitai-clip-toast");if(!e){e=document.createElement("div");e.id="markitai-clip-toast";if(e.style)e.style.cssText="position:fixed;top:16px;right:16px;z-index:2147483647;padding:10px 14px;border-radius:10px;font:500 13px/1.4 -apple-system,BlinkMacSystemFont,sans-serif;color:#fff;background:rgba(24,24,27,.92);box-shadow:0 8px 24px rgba(0,0,0,.24);backdrop-filter:blur(8px);transition:opacity .2s ease;pointer-events:none";b.appendChild(e)}e.textContent=m;if(e.style){e.style.opacity="1";e.style.borderLeft=k==="ok"?"3px solid #22c55e":k==="err"?"3px solid #ef4444":"3px solid #a1a1aa"}if(typeof clearTimeout==="function")clearTimeout(e._t);if(ms)e._t=setTimeout(()=>{if(e.style)e.style.opacity="0";setTimeout(()=>{try{e.remove()}catch{}},220)},ms)}catch{}};const SS=["token","key","secret","password","signature","credential"],SW=new Set(["apikey","auth","code","key","pass","pw","pwd","sid","sig","ticket"]),SP=new Set(["assertion","authorization","auth","bearer","credential","credentials","jwt","otp","passcode","passphrase","passwd","password","pwd","saml","session","secret","signature","ticket","token"]);const R=k=>{const lo=k.toLowerCase();if(SS.some(w=>lo.includes(w)))return true;const n=k.replace(/([a-z0-9])([A-Z])/g,"$1_$2").toLowerCase().replace(/[^a-z0-9]+/g,"_").replace(/^_+|_+$/g,"");if(SW.has(n))return true;const ps=new Set(n.split("_").filter(Boolean));return(ps.has("api")&&ps.has("key"))||(ps.has("key")&&(ps.has("auth")||ps.has("access")))||(ps.has("pass")&&ps.has("phrase"))||[...ps].some(p=>SP.has(p))};const Q=s=>{const p=new URLSearchParams(s.split("#")[0]);for(const k of[...p.keys()])if(R(k))p.delete(k);return p.toString()};const S=(raw,base)=>{try{const u=base?new URL(raw,base):new URL(raw);if(u.protocol!=="http:"&&u.protocol!=="https:")return null;u.username="";u.password="";for(const k of[...u.searchParams.keys()])if(R(k))u.searchParams.delete(k);if(u.hash){if(!/^#[!/]/.test(u.hash))u.hash="";else{const hb=u.hash.slice(1),qi=hb.indexOf("?");if(qi>=0){const qs=Q(hb.slice(qi+1));u.hash="#"+hb.slice(0,qi)+(qs?"?"+qs:"")}else if(/^![^/]*=/.test(hb)){const qs=Q(hb.slice(1));u.hash=qs?"#!"+qs:""}else{const si=hb.indexOf("#");if(si>=0)u.hash="#"+hb.slice(0,si)}}}return u.href}catch{return null}};const U=S(location.href);if(!U){alert(M.open);return}const T=document.title||"";const E=v=>v.replace(/&/g,"&amp;").replace(/"/g,"&quot;").replace(/</g,"&lt;").replace(/>/g,"&gt;");let H=null;const dl=()=>{if(!H)return;const csp='<meta http-equiv="Content-Security-Policy" content="script-src \\'none\\'">';let h=H,hadBase=false;h=h.replace(/<!--[\\s\\S]*?-->|<base(?:\\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?>/gi,m=>{if(m.startsWith("<!--"))return m;const hm=/\\bhref\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))/i.exec(m);if(!hm)return m;hadBase=true;const raw=(hm[1]??hm[2]??hm[3]??"").trim().replace(/&amp;/gi,"&").replace(/&quot;/gi,'"').replace(/&#39;/g,"'");const safe=S(raw,U)||U;return m.replace(/\\bhref\\s*=\\s*(?:"[^"]*"|'[^']*'|[^\\s>]+)/i,'href="'+E(safe)+'"')});const ins=csp+(hadBase?"":'<base href="'+E(U)+'">');const hm=/<head(?:\\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?>/i.exec(h);h=hm?h.slice(0,hm.index+hm[0].length)+ins+h.slice(hm.index+hm[0].length):"<head>"+ins+"</head>"+h;const l=String(new TextEncoder().encode(U).length).padStart(4,"0");h="<!-- saved from url=("+l+")"+U+" -->\\n"+h;const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([h],{type:"text/html;charset=utf-8"}));a.download=((T||location.hostname).replace(/[<>:"/\\\\|?*]/g,"_").slice(0,80)||"page")+".html";document.body.appendChild(a);a.click();T0(M.saved,"ok",4500);setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},3e3)};const N=Math.random().toString(36).slice(2)+Date.now().toString(36);let done=false,ack=false,ready=false,w=null;const stop=()=>{removeEventListener("message",onMsg)};const send=()=>{if(done||!ready||H===null||!w)return;done=true;if(!K)stop();try{w.postMessage(K?{type:"markitai:clip",nonce:N,key:K,url:U,title:T,html:H}:{type:"markitai:capture",nonce:N,url:U,title:T,html:H},O);if(!K){w.focus();T0(M.ok,"ok",3200)}}catch{stop();dl()}};const onMsg=e=>{if(e.source!==w||e.origin!==O||!e.data||e.data.nonce!==N)return;if(K&&e.data.type==="markitai:clip-done"){ack=true;stop();T0(e.data.ok?M.ok:(e.data.reason==="clip_key_invalid"?M.badKey:M.fail),e.data.ok?"ok":"err",e.data.ok?3200:5e3);return}if(e.data.type===(K?"markitai:clip-ready":"markitai:relay-ready")){ready=true;send()}};addEventListener("message",onMsg);w=K?window.open(O+"/clip?nonce="+encodeURIComponent(N),"markitai_clip","popup,width=420,height=220"):window.open(O+"/?relay=1&nonce="+encodeURIComponent(N),"markitai_relay");H=${compactSerializer};T0(M.sending,"info",0);if(!w){stop();dl();return}send();setTimeout(()=>{if(!done){stop();dl()}else if(K&&!ack){stop();T0(M.unconfirmed,"info",4500)}},8e3)}catch(e){alert("Markitai capture failed: "+e)}})();`;
  return encodeBookmarklet(script);
}

/** 32x32 Markitai brand mark PNG data URL for Netscape Bookmark HTML `ICON` import. */
export const MARKITAI_BOOKMARK_ICON_DATA_URL =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAAAXNSR0IArs4c6QAAAERlWElmTU0AKgAAAAgAAYdpAAQAAAABAAAAGgAAAAAAA6ABAAMAAAABAAEAAKACAAQAAAABAAAAIKADAAQAAAABAAAAIAAAAACshmLzAAADbUlEQVRYCe1Xz0sUURz/zrjr7sq4HTq0Qt0kDwolrUlFRpCQ5SUkIQTplCR56A8QYesodUglw6sEBpKp0VGyH+gWFnYx2PWy6ATtxR3XVWGn93nj250Zd8fZFL34hce8ed/P9/P9vO98980s0bEdcQWk4vkveEOhP1ckic4R6ZXFcU4eKaXr9FNVT30m+r5dCFlQQCh0+qIk6c9Z8GWJKdiP6YyEUXzRdemxqibm7Vy72KuqqsJE8gci6SSCD8KMTehJouzN1dXVb2ZO2XxTXV3t03V54CCTg9/YCDYkDyCHOadFgKZlLrHkjQe1c3OiHRGNRo68xyKAPfd6+yNH4MZGhra3C/ZQnsk0AxYx9o2AGzlMULIIYLkUsxMEXq+XOjruUV1drSsRSA4sYhBrF2HP4TEnZAotXQey+vrzNDj4gpaWflNLyy1aX0+TLMucWJCjyTCy2SwFg5U0PPySamrOUjwep/n5KJWXl+fS2HNYKpBD7UyYWvL5/PwOhD09jyiTMUoLEUNDg3wIQfABAywMseBwMkcBCBS7xLyr6wGFw2FaW1uj5uYb1NZ2hw/MsQYfMMLMsWLNft1TgDmgoqKC+vp6WZmD1N39MOfCHGvwAVOKWXrAKXBh4Qcnb2q6SiMjr6ihIUzLy8s8BHOswYdeSafTvHec+ITPdQVUVaVI5Al/JK2tt3kj9vc/Iwz0ANZQcmCAdWuuBQQCAZqcnKKJiXecOxaL09TUNB+Yw+ADBli35voRgBA7jUSe8t/32NgbSqVSPA923d5+l/uAKcVKEuDxeCiRSFBn533+u/f5jGN9evo9r0RZWRkBU4qVhmbMSIJhNpx4wnAYlWJ71kt8D4irG3KBFVenGEcB7Nikzc0Mj9/a2mJH7R7HGkMCAywMseBwMkstFSV4jam+LgLQUMlkkmKxGI2Pv2Xzv7wRhb/QFQlxFkSjUZqd/cQhohK4sl/qjKalPopYSw8wvyYcuCIAL6TR0de8ubxeC9wMzc3RH4uLvwgHl9/v4xw5J+e05rAwsu+2BTMYc4gIBIwXkt1X7B5CC4k1XkzWHJYeUBT/V/b6mRMlK5bgf9YNTn3OyJFn2NUih/1RamlC6NI0bUVRTsywT6dadnsGyvczwMko8FneqaorUdybbVcF8s7D+WOSz3c8O6IK/AMcgmM6q20/FwAAAABJRU5ErkJggg==";

/** Build a single-bookmark Netscape Bookmark HTML file containing the bookmarklet
 * (including the scoped persistent clip key when available) and Markitai's PNG
 * `ICON` attribute for browsers that preserve custom bookmark icons on import. */
export function buildBookmarkletHtml(workbenchOrigin: string, clipKey: string | null | undefined, label: string): string {
  const href = buildBookmarkletHref(workbenchOrigin, clipKey);
  const safeLabel = escapeAttr(label.trim() || "Clip to Markitai");
  const nowSec = Math.floor(Date.now() / 1000);
  return [
    "<!DOCTYPE NETSCAPE-Bookmark-file-1>",
    "<!-- This is an automatically generated file. -->",
    '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
    "<TITLE>Markitai Bookmarklet</TITLE>",
    "<H1>Markitai Bookmarklet</H1>",
    "<DL><p>",
    `    <DT><A HREF="${escapeAttr(href)}" ADD_DATE="${nowSec}" ICON="${MARKITAI_BOOKMARK_ICON_DATA_URL}">${safeLabel}</A>`,
    "</DL><p>",
    "",
  ].join("\n");
}

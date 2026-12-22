// Page capture packaging, Desktop native relay bridge, and zero-install Bookmarklet.
//
// Captured HTML is packaged with Chrome/Safari's standard Mark of the Web comment
// (`<!-- saved from url=(NNNN)https://... -->`) and a `<base href="...">` element so
// markitai's existing site readers (Bilibili, Medium, Zhihu, WeChat, X, etc.) and
// relative URL resolver work identically across both the Rust and Python backends
// via the standard `POST /api/jobs` file upload contract.

const MAX_CAPTURE_BYTES = 50 * 1024 * 1024;
const MAX_FILENAME_STEM = 88;
const SECRET_PARAM_RE = /(?:^|[_-])(?:token|key|password|pass|pw|passphrase|sig|signature|code|session|apikey|auth|secret)(?:$|[_-])/i;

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
    if (SECRET_PARAM_RE.test(key)) {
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
      if (SECRET_PARAM_RE.test(key)) {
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

/** Ask the native Desktop shell to open the interactive browser relay window at `url`. */
export function openDesktopRelay(rawUrl: string): boolean {
  if (!rawUrl || rawUrl.includes("REDACTED")) return false;
  const url = sanitizeCaptureUrl(rawUrl);
  if (!url || !isDesktopRelayAvailable()) return false;
  try {
    const win = window as unknown as {
      webkit?: { messageHandlers?: { markitaiWeb?: { postMessage: (msg: unknown) => void } } };
      chrome?: { webview?: { postMessage: (msg: string) => void } };
    };
    if (win.webkit?.messageHandlers?.markitaiWeb) {
      win.webkit.messageHandlers.markitaiWeb.postMessage({ method: "OpenRelay", args: [url] });
      return true;
    }
    if (win.chrome?.webview?.postMessage) {
      win.chrome.webview.postMessage(JSON.stringify({ method: "OpenRelay", args: [url] }));
      return true;
    }
  } catch {
    return false;
  }
  return false;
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

/** Build a zero-install Bookmarklet (`javascript:...`) that works in Safari, Firefox, Chrome, and Edge.
 *
 * 1. Serializes the current page non-destructively (lockstep mapping first, recursive open Shadow DOM + CSSOM).
 * 2. Opens `<origin>/?relay=1&nonce=<nonce>` and transfers `{ type: "markitai:capture", nonce, url, title, html }`
 *    only after the Workbench replies `{ type: "markitai:relay-ready", nonce }` from `e.source === w && e.origin === O`.
 * 3. If the site's COOP policy or popup blocker severs the window link, falls back to downloading an offline
 *    `.html` file with sanitized URL metadata (`saved from url`, `<base href>`) and a `script-src 'none'` CSP meta tag.
 */
export function buildBookmarkletHref(workbenchOrigin: string): string {
  const origin = sanitizeCaptureUrl(workbenchOrigin);
  if (!origin) return "javascript:void(0)";
  const cleanOrigin = new URL(origin).origin;
  const compactSerializer = READONLY_SERIALIZE_EXPR.replace(/\s+/g, " ");
  const script = `(()=>{try{const O=${JSON.stringify(cleanOrigin)};const R=/(?:^|[_-])(?:token|key|password|pass|pw|passphrase|sig|signature|code|session|apikey|auth|secret)(?:$|[_-])/i;const Q=s=>{const p=new URLSearchParams(s.split("#")[0]);for(const k of[...p.keys()])if(R.test(k))p.delete(k);return p.toString()};const S=(raw,base)=>{try{const u=base?new URL(raw,base):new URL(raw);if(u.protocol!=="http:"&&u.protocol!=="https:")return null;u.username="";u.password="";for(const k of[...u.searchParams.keys()])if(R.test(k))u.searchParams.delete(k);if(u.hash){if(!/^#[!/]/.test(u.hash))u.hash="";else{const hb=u.hash.slice(1),qi=hb.indexOf("?");if(qi>=0){const qs=Q(hb.slice(qi+1));u.hash="#"+hb.slice(0,qi)+(qs?"?"+qs:"")}else if(/^![^/]*=/.test(hb)){const qs=Q(hb.slice(1));u.hash=qs?"#!"+qs:""}else{const si=hb.indexOf("#");if(si>=0)u.hash="#"+hb.slice(0,si)}}}return u.href}catch{return null}};const U=S(location.href);if(!U)return;const T=document.title||"";const H=${compactSerializer};const E=v=>v.replace(/&/g,"&amp;").replace(/"/g,"&quot;").replace(/</g,"&lt;").replace(/>/g,"&gt;");const dl=()=>{const csp='<meta http-equiv="Content-Security-Policy" content="script-src \\'none\\'">';let h=H,hadBase=false;h=h.replace(/<!--[\\s\\S]*?-->|<base(?:\\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?>/gi,m=>{if(m.startsWith("<!--"))return m;const hm=/\\bhref\\s*=\\s*(?:"([^"]*)"|'([^']*)'|([^\\s>]+))/i.exec(m);if(!hm)return m;hadBase=true;const raw=(hm[1]??hm[2]??hm[3]??"").trim().replace(/&amp;/gi,"&").replace(/&quot;/gi,'"').replace(/&#39;/g,"'");const safe=S(raw,U)||U;return m.replace(/\\bhref\\s*=\\s*(?:"[^"]*"|'[^']*'|[^\\s>]+)/i,'href="'+E(safe)+'"')});const ins=csp+(hadBase?"":'<base href="'+E(U)+'">');const hm=/<head(?:\\s+(?:"[^"]*"|'[^']*'|[^>"'])*)?>/i.exec(h);h=hm?h.slice(0,hm.index+hm[0].length)+ins+h.slice(hm.index+hm[0].length):"<head>"+ins+"</head>"+h;const l=String(new TextEncoder().encode(U).length).padStart(4,"0");h="<!-- saved from url=("+l+")"+U+" -->\\n"+h;const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([h],{type:"text/html;charset=utf-8"}));a.download=((T||location.hostname).replace(/[<>:"/\\\\|?*]/g,"_").slice(0,80)||"page")+".html";document.body.appendChild(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove()},3e3)};const N=Math.random().toString(36).slice(2)+Date.now().toString(36);const w=window.open(O+"/?relay=1&nonce="+encodeURIComponent(N),"markitai_relay");if(!w){dl();return}let done=false;const onMsg=e=>{if(e.source!==w||e.origin!==O||!e.data||e.data.type!=="markitai:relay-ready"||e.data.nonce!==N)return;done=true;removeEventListener("message",onMsg);try{w.postMessage({type:"markitai:capture",nonce:N,url:U,title:T,html:H},O);w.focus()}catch{dl()}};addEventListener("message",onMsg);setTimeout(()=>{if(!done){removeEventListener("message",onMsg);dl()}},1800)}catch(e){alert("Markitai capture failed: "+e)}})();`;
  return `javascript:${encodeURIComponent(script)}`;
}

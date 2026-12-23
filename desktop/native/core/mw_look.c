#include "mw_core.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

mw_theme_t mw_theme_parse(const char *s) {
    if (!s) return MW_THEME_SYSTEM;
    if (strcmp(s, "light") == 0) return MW_THEME_LIGHT;
    if (strcmp(s, "dark") == 0) return MW_THEME_DARK;
    return MW_THEME_SYSTEM;
}

const char *mw_theme_name(mw_theme_t theme) {
    switch (theme) {
        case MW_THEME_LIGHT: return "light";
        case MW_THEME_DARK:  return "dark";
        default:             return "";
    }
}

mw_look_t mw_look_of(const char *lang, const char *theme) {
    mw_look_t l;
    memset(&l, 0, sizeof(l));
    mw_lang_t parsed = MW_LANG_EN;
    if (mw_parse_lang_exact(lang, &parsed)) {
        l.has_lang = true;
        l.lang = parsed;
    }
    l.theme = mw_theme_parse(theme);
    return l;
}

void mw_reports_init(mw_reports_t *r) {
    memset(r, 0, sizeof(*r));
}

bool mw_reports_newer(mw_reports_t *r, const char *doc, int n) {
    if (!doc) doc = "";
    for (size_t i = 0; i < r->retired_count; i++) {
        if (strcmp(r->retired[i], doc) == 0) {
            return false;
        }
    }
    if (strcmp(r->doc, doc) == 0) {
        if (n <= r->n) {
            return false;
        }
    } else {
        if (r->doc[0] != '\0') {
            if (r->retired_count < 32) {
                memcpy(r->retired[r->retired_count], r->doc, sizeof(r->doc));
                r->retired_count++;
            } else {
                memmove(r->retired[0], r->retired[1], 31 * sizeof(r->retired[0]));
                memcpy(r->retired[31], r->doc, sizeof(r->doc));
            }
        }
        snprintf(r->doc, sizeof(r->doc), "%s", doc);
    }
    r->n = n;
    return true;
}

static const double ZOOM_STEPS[] = {
    0.25, 0.33, 0.5, 0.67, 0.75, 0.8, 0.9, 1.0,
    1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0
};

double mw_next_zoom(double f, bool up) {
    const size_t count = sizeof(ZOOM_STEPS) / sizeof(ZOOM_STEPS[0]);
    if (up) {
        for (size_t i = 0; i < count; i++) {
            if (ZOOM_STEPS[i] > f + 0.001) {
                return ZOOM_STEPS[i];
            }
        }
        return ZOOM_STEPS[count - 1];
    }
    for (size_t i = count; i > 0; i--) {
        if (ZOOM_STEPS[i - 1] < f - 0.001) {
            return ZOOM_STEPS[i - 1];
        }
    }
    return ZOOM_STEPS[0];
}

int mw_wheel_add_linux(mw_wheel_t *w, double delta) {
    if (!w) return 0;
    double n = delta / 120.0;
    if (n * w->n < 0.0) {
        w->n = 0.0;
    }
    w->n += n;
    if (fabs(w->n) >= 1.0 - 0.05) {
        int step = (w->n < 0.0) ? -1 : 1;
        w->n = 0.0;
        return step;
    }
    return 0;
}

static bool is_traditional_zh(const char *tag) {
    if (!tag || !tag[0]) return false;
    char norm[64];
    size_t i = 0;
    for (; tag[i] && i + 1 < sizeof(norm); i++) {
        char c = (char)tolower((unsigned char)tag[i]);
        norm[i] = (c == '_') ? '-' : c;
    }
    norm[i] = '\0';
    if (strstr(norm, "-hans") != NULL) return false;
    if (strstr(norm, "-hant") != NULL) return true;
    static const char *REGIONS[3] = { "zh-tw", "zh-hk", "zh-mo" };
    for (int r = 0; r < 3; r++) {
        size_t rlen = strlen(REGIONS[r]);
        if (strncmp(norm, REGIONS[r], rlen) == 0 && (norm[rlen] == '\0' || norm[rlen] == '-')) {
            return true;
        }
    }
    return false;
}

const char *mw_toolkit_language(const char *locale_tag) {
    mw_lang_t lang = mw_workbench_lang(locale_tag);
    if (lang == MW_LANG_ZH) {
        return is_traditional_zh(locale_tag) ? "zh_TW" : "zh_CN";
    }
    if (lang == MW_LANG_JA) {
        return "ja";
    }
    return "en";
}

/* Preload script injected into every document (all frames) at document start.
 * Main frame only:
 * - replaces window.print -> window.open(open_print)
 * - reports Shown(paint, token) at pageshow (handles history back/forward recovery)
 * - watches localStorage markitai.lang / markitai.theme -> Look(lang, theme, doc, n)
 * - blocks mouse back/forward buttons (buttons 3 & 4)
 */
char *mw_build_preload_script(const char *open_print) {
    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b,
        "(() => {\n"
        "const post = (method, args) => {\n"
        "  try {\n"
        "    if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.markitaiWeb) {\n"
        "      window.webkit.messageHandlers.markitaiWeb.postMessage({ method, args });\n"
        "    }\n"
        "  } catch {}\n"
        "};\n"
        "if (window.top !== window) return;\n"
        "try { window.__mwPost = post; } catch {}\n"
        "window.print = () => { window.open(");
    mw_buf_append_json_escaped(&b, open_print ? open_print : "");
    mw_buf_append_str(&b,
        "); };\n"
        "const workbench = location.protocol === \"http:\";\n"
        "if (workbench) { try { document.documentElement.dataset.shell = \"macos\"; document.documentElement.dataset.relay = \"1\"; } catch {} }\n"
        "let token = new URLSearchParams(location.hash.slice(1)).get(\"token\");\n"
        "if (token === null && workbench) { try { token = sessionStorage.getItem(\"markitai.service-token\"); } catch {} }\n"
        "const doc = Math.random().toString(36).slice(2);\n"
        "let looks = 0;\n"
        "const look = () => {\n"
        "  let lang = \"\", theme = \"\";\n"
        "  try { lang = localStorage.getItem(\"markitai.lang\") || \"\"; theme = localStorage.getItem(\"markitai.theme\") || \"\"; } catch {}\n"
        "  post(\"Look\", [lang, theme, doc, ++looks]);\n"
        "};\n"
        "if (workbench) {\n"
        "  for (const name of [\"setItem\", \"removeItem\", \"clear\"]) {\n"
        "    const original = Storage.prototype[name];\n"
        "    Storage.prototype[name] = function (...args) {\n"
        "      const result = original.apply(this, args);\n"
        "      try { if (this === localStorage && (name === \"clear\" || /^markitai\\.(lang|theme)$/.test(args[0]))) look(); } catch {}\n"
        "      return result;\n"
        "    };\n"
        "  }\n"
        "}\n"
        "addEventListener(\"pageshow\", () => {\n"
        "  post(\"Shown\", [Number(document.body && document.body.dataset.paint) || 0, workbench ? token || \"\" : \"\"]);\n"
        "  if (workbench) look();\n"
        "});\n"
        "for (const type of [\"mousedown\", \"mouseup\", \"auxclick\"]) {\n"
        "  addEventListener(type, (e) => { if (e.button === 3 || e.button === 4) e.preventDefault(); }, true);\n"
        "}\n"
        "})();\n");
    return mw_buf_detach(&b);
}

/* Linux preload script: matches desktop/web/pages.go preloadScript("linux") with
 * subframe Ctrl+wheel guard, keyboard shortcuts (Ctrl+=/-/0/Q, F11), Ctrl+wheel zoom,
 * and WebKitGTK >=2.52 file drop bridge (Dragged / Drop via markitaiWeb handler).
 */
char *mw_build_preload_script_linux(const char *open_print) {
    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b,
        "(() => {\n"
        "const post = (method, args) => {\n"
        "  try {\n"
        "    if (window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.markitaiWeb) {\n"
        "      window.webkit.messageHandlers.markitaiWeb.postMessage(JSON.stringify({ method, args }));\n"
        "    }\n"
        "  } catch {}\n"
        "};\n"
        "const keys = {\"=\": \"zoom-in\", \"+\": \"zoom-in\", \"-\": \"zoom-out\", \"0\": \"zoom-reset\", \"F11\": \"full-screen\", \"q\": \"quit\"};\n"
        "if (window.top !== window) {\n"
        "  addEventListener(\"wheel\", (e) => { if (e.ctrlKey) e.preventDefault(); }, { capture: true, passive: false });\n"
        "  return;\n"
        "}\n"
        "try { window.__mwPost = post; } catch {}\n"
        "window.print = () => { window.open(");
    mw_buf_append_json_escaped(&b, open_print ? open_print : "");
    mw_buf_append_str(&b,
        "); };\n"
        "const workbench = location.protocol === \"http:\";\n"
        "if (workbench) { try { document.documentElement.dataset.shell = \"linux\"; } catch {} }\n"
        "let token = new URLSearchParams(location.hash.slice(1)).get(\"token\");\n"
        "if (token === null && workbench) { try { token = sessionStorage.getItem(\"markitai.service-token\"); } catch {} }\n"
        "const doc = Math.random().toString(36).slice(2);\n"
        "let looks = 0;\n"
        "const look = () => {\n"
        "  let lang = \"\", theme = \"\";\n"
        "  try { lang = localStorage.getItem(\"markitai.lang\") || \"\"; theme = localStorage.getItem(\"markitai.theme\") || \"\"; } catch {}\n"
        "  post(\"Look\", [lang, theme, doc, ++looks]);\n"
        "};\n"
        "if (workbench) {\n"
        "  for (const name of [\"setItem\", \"removeItem\", \"clear\"]) {\n"
        "    const original = Storage.prototype[name];\n"
        "    Storage.prototype[name] = function (...args) {\n"
        "      const result = original.apply(this, args);\n"
        "      try { if (this === localStorage && (name === \"clear\" || /^markitai\\.(lang|theme)$/.test(args[0]))) look(); } catch {}\n"
        "      return result;\n"
        "    };\n"
        "  }\n"
        "}\n"
        "addEventListener(\"pageshow\", () => {\n"
        "  post(\"Shown\", [Number(document.body && document.body.dataset.paint) || 0, workbench ? token || \"\" : \"\"]);\n"
        "  if (workbench) look();\n"
        "});\n"
        "for (const type of [\"mousedown\", \"mouseup\", \"auxclick\"]) {\n"
        "  addEventListener(type, (e) => { if (e.button === 3 || e.button === 4) e.preventDefault(); }, true);\n"
        "}\n"
        "if (workbench) {\n"
        "  let depth = 0, carried = 0, nextReq = 0;\n"
        "  const pending = new Map();\n"
        "  window.__mwDraggedReply = (id, n) => { const fn = pending.get(id); if (fn) { pending.delete(id); fn(n); } };\n"
        "  const askDragged = () => new Promise((resolve) => {\n"
        "    const id = ++nextReq;\n"
        "    pending.set(id, resolve);\n"
        "    setTimeout(() => { if (pending.delete(id)) resolve(0); }, 2000);\n"
        "    post(\"Dragged\", [id]);\n"
        "  });\n"
        "  const handed = (e) => { const t = e.dataTransfer ? [...e.dataTransfer.types] : []; return !t.includes(\"Files\") && t.includes(\"text/uri-list\"); };\n"
        "  const veil = (shown) => dispatchEvent(new CustomEvent(\"markitai:drag\", { detail: shown ? \"enter\" : \"leave\" }));\n"
        "  addEventListener(\"dragenter\", (e) => {\n"
        "    if (!handed(e) || depth++) return;\n"
        "    carried = 0;\n"
        "    askDragged().then((n) => { if (depth && n > 0) { carried = n; veil(true); } });\n"
        "  }, true);\n"
        "  addEventListener(\"dragleave\", (e) => {\n"
        "    if (!handed(e) || !depth || --depth) return;\n"
        "    if (carried) veil(false);\n"
        "    carried = 0;\n"
        "  }, true);\n"
        "  addEventListener(\"dragover\", (e) => {\n"
        "    const input = document.querySelector(\"input[data-drop-input]\");\n"
        "    if (!carried || !input || !handed(e)) return;\n"
        "    e.preventDefault();\n"
        "    e.dataTransfer.dropEffect = input.disabled ? \"none\" : \"copy\";\n"
        "  }, true);\n"
        "  addEventListener(\"drop\", (e) => {\n"
        "    if (!handed(e)) return;\n"
        "    const had = carried;\n"
        "    depth = 0;\n"
        "    carried = 0;\n"
        "    if (!had) return;\n"
        "    e.preventDefault();\n"
        "    veil(false);\n"
        "    post(\"Drop\", []);\n"
        "  }, true);\n"
        "}\n"
        "const zoomOwned = (el) => el instanceof Element && Boolean(el.closest(\"[data-zoom-owner]\"));\n"
        "addEventListener(\"keydown\", (e) => {\n"
        "  if (e.isComposing || e.altKey || e.metaKey) return;\n"
        "  const plain = e.key.length === 1 && !e.shiftKey ? e.key.toLowerCase() : e.key;\n"
        "  const name = e.key === \"F11\" ? (e.ctrlKey || e.shiftKey ? undefined : keys.F11) : e.ctrlKey ? keys[plain] : undefined;\n"
        "  if (!name) return;\n"
        "  if ((name === \"zoom-in\" || name === \"zoom-out\" || name === \"zoom-reset\") && (zoomOwned(e.target) || zoomOwned(document.activeElement) || Boolean(document.querySelector(\"[data-zoom-owner]:hover\")))) return;\n"
        "  e.preventDefault();\n"
        "  post(\"Key\", [name]);\n"
        "}, true);\n"
        "addEventListener(\"wheel\", (e) => {\n"
        "  if (!e.ctrlKey || zoomOwned(e.target)) return;\n"
        "  e.preventDefault();\n"
        "  if (e.wheelDeltaY) post(\"Wheel\", [e.wheelDeltaY]);\n"
        "}, { capture: true, passive: false });\n"
        "})();\n");
    return mw_buf_detach(&b);
}

/* Windows preload script: matches desktop/web/pages.go preloadScript("windows") with
 * subframe Ctrl+wheel guard, keyboard shortcuts (Ctrl+=/-/0, F11), Ctrl+wheel zoom,
 * and WebView2 window.chrome.webview.postMessage JSON bridge.
 */
char *mw_build_preload_script_windows(const char *open_print) {
    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b,
        "(() => {\n"
        "const post = (method, args) => {\n"
        "  try {\n"
        "    if (window.chrome && window.chrome.webview && window.chrome.webview.postMessage) {\n"
        "      window.chrome.webview.postMessage(JSON.stringify({ method, args }));\n"
        "    }\n"
        "  } catch {}\n"
        "};\n"
        "const keys = {\"=\": \"zoom-in\", \"+\": \"zoom-in\", \"-\": \"zoom-out\", \"0\": \"zoom-reset\", \"F11\": \"full-screen\"};\n"
        "if (window.top !== window) {\n"
        "  addEventListener(\"wheel\", (e) => { if (e.ctrlKey) e.preventDefault(); }, { capture: true, passive: false });\n"
        "  return;\n"
        "}\n"
        "try { window.__mwPost = post; } catch {}\n"
        "window.print = () => { window.open(");
    mw_buf_append_json_escaped(&b, open_print ? open_print : "");
    mw_buf_append_str(&b,
        "); };\n"
        "const workbench = location.protocol === \"http:\";\n"
        "if (workbench) { try { document.documentElement.dataset.shell = \"windows\"; } catch {} }\n"
        "let token = new URLSearchParams(location.hash.slice(1)).get(\"token\");\n"
        "if (token === null && workbench) { try { token = sessionStorage.getItem(\"markitai.service-token\"); } catch {} }\n"
        "const doc = Math.random().toString(36).slice(2);\n"
        "let looks = 0;\n"
        "const look = () => {\n"
        "  let lang = \"\", theme = \"\";\n"
        "  try { lang = localStorage.getItem(\"markitai.lang\") || \"\"; theme = localStorage.getItem(\"markitai.theme\") || \"\"; } catch {}\n"
        "  post(\"Look\", [lang, theme, doc, ++looks]);\n"
        "};\n"
        "if (workbench) {\n"
        "  for (const name of [\"setItem\", \"removeItem\", \"clear\"]) {\n"
        "    const original = Storage.prototype[name];\n"
        "    Storage.prototype[name] = function (...args) {\n"
        "      const result = original.apply(this, args);\n"
        "      try { if (this === localStorage && (name === \"clear\" || /^markitai\\.(lang|theme)$/.test(args[0]))) look(); } catch {}\n"
        "      return result;\n"
        "    };\n"
        "  }\n"
        "}\n"
        "addEventListener(\"pageshow\", () => {\n"
        "  post(\"Shown\", [Number(document.body && document.body.dataset.paint) || 0, workbench ? token || \"\" : \"\"]);\n"
        "  if (workbench) look();\n"
        "});\n"
        "for (const type of [\"mousedown\", \"mouseup\", \"auxclick\"]) {\n"
        "  addEventListener(type, (e) => { if (e.button === 3 || e.button === 4) e.preventDefault(); }, true);\n"
        "}\n"
        "const zoomOwned = (el) => el instanceof Element && Boolean(el.closest(\"[data-zoom-owner]\"));\n"
        "addEventListener(\"keydown\", (e) => {\n"
        "  if (e.isComposing || e.altKey || e.metaKey) return;\n"
        "  const plain = e.key.length === 1 && !e.shiftKey ? e.key.toLowerCase() : e.key;\n"
        "  const name = e.key === \"F11\" ? (e.ctrlKey || e.shiftKey ? undefined : keys.F11) : e.ctrlKey ? keys[plain] : undefined;\n"
        "  if (!name) return;\n"
        "  if ((name === \"zoom-in\" || name === \"zoom-out\" || name === \"zoom-reset\") && (zoomOwned(e.target) || zoomOwned(document.activeElement) || Boolean(document.querySelector(\"[data-zoom-owner]:hover\")))) return;\n"
        "  e.preventDefault();\n"
        "  post(\"Key\", [name]);\n"
        "}, true);\n"
        "addEventListener(\"wheel\", (e) => {\n"
        "  if (!e.ctrlKey || zoomOwned(e.target)) return;\n"
        "  e.preventDefault();\n"
        "  if (e.wheelDeltaY) post(\"Wheel\", [e.wheelDeltaY]);\n"
        "}, { capture: true, passive: false });\n"
        "})();\n");
    return mw_buf_detach(&b);
}

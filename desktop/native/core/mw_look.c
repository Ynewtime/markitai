#include "mw_core.h"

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
                snprintf(r->retired[r->retired_count], sizeof(r->retired[0]), "%s", r->doc);
                r->retired_count++;
            } else {
                memmove(r->retired[0], r->retired[1], 31 * sizeof(r->retired[0]));
                snprintf(r->retired[31], sizeof(r->retired[0]), "%s", r->doc);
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
        "window.print = () => { window.open(");
    mw_buf_append_json_escaped(&b, open_print ? open_print : "");
    mw_buf_append_str(&b,
        "); };\n"
        "const workbench = location.protocol === \"http:\";\n"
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

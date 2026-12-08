#include "mw_core.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *STATUS_HEAD =
    "<head>\n"
    "<meta charset=\"utf-8\">\n"
    "<meta name=\"color-scheme\" content=\"light dark\">\n"
    "<title>Markitai Web</title>\n"
    "<style>\n"
    "  :root {\n"
    "    --bg: #fafafa; --surface: #ffffff; --text-1: #18181b; --text-2: #52525b; --hairline: #e4e4e7;\n"
    "    --accent: #18181b; --accent-contrast: #ffffff;\n"
    "    font: 15px/1.5 -apple-system, BlinkMacSystemFont, \"Segoe UI\", \"PingFang SC\", \"Microsoft YaHei\",\n"
    "      \"Noto Sans CJK SC\", \"Helvetica Neue\", Arial, sans-serif;\n"
    "  }\n"
    "  @media (prefers-color-scheme: dark) {\n"
    "    :root {\n"
    "      --bg: #09090b; --surface: #18181b; --text-1: #fafafa; --text-2: #a1a1aa; --hairline: #27272a;\n"
    "      --accent: #fafafa; --accent-contrast: #18181b;\n"
    "    }\n"
    "  }\n"
    "  html, body { height: 100%; margin: 0; }\n"
    "  body {\n"
    "    background: var(--bg); color: var(--text-1);\n"
    "    display: flex; align-items: center; justify-content: center;\n"
    "    -webkit-user-select: text; user-select: text;\n"
    "  }\n"
    "  main { width: min(640px, calc(100% - 48px)); }\n"
    "  h1 { font-size: 20px; font-weight: 600; margin: 0 0 8px; }\n"
    "  p { color: var(--text-2); margin: 0 0 8px; }\n"
    "  pre {\n"
    "    background: var(--surface); border: 1px solid var(--hairline); border-radius: 8px;\n"
    "    padding: 12px; margin: 16px 0 0; max-height: 40vh; overflow: auto;\n"
    "    font: 12px/1.5 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; word-break: break-word;\n"
    "  }\n"
    "  .actions { display: flex; gap: 8px; margin-top: 20px; }\n"
    "  .actions a {\n"
    "    padding: 7px 14px; border-radius: 8px; border: 1px solid var(--hairline);\n"
    "    color: var(--text-1); text-decoration: none; font-weight: 500;\n"
    "  }\n"
    "  .actions a.primary { background: var(--accent); border-color: var(--accent); color: var(--accent-contrast); }\n"
    "  .spinner {\n"
    "    width: 22px; height: 22px; margin-bottom: 16px; border-radius: 50%;\n"
    "    border: 2px solid var(--hairline); border-top-color: var(--text-1);\n"
    "    animation: spin 0.8s linear infinite;\n"
    "  }\n"
    "  body:not([data-phase=\"starting\"]):not([data-phase=\"stopping\"]) .spinner { display: none; }\n"
    "  @keyframes spin { to { transform: rotate(360deg); } }\n"
    "</style>\n"
    "</head>\n";

void mw_page_free(mw_page_t *p) {
    free(p->url);
    free(p->html);
    p->url = NULL;
    p->html = NULL;
}

void mw_render_page(const mw_phase_t *p, const mw_texts_t *t, int paint, mw_page_t *out) {
    out->url = NULL;
    out->html = NULL;

    if (p->kind == MW_PHASE_READY) {
        char url[256];
        mw_ready_url(&p->child, url, sizeof(url));
        out->url = strdup(url);
        return;
    }
    if (p->kind == MW_PHASE_STOPPED) {
        return;
    }

    const char *phase_str = "";
    const char *cause_str = "";
    const char *title = "";
    char body0[1280];
    const char *body1 = NULL;
    body0[0] = '\0';
    const char *tail = NULL;

    switch (p->kind) {
        case MW_PHASE_PREPARING:
        case MW_PHASE_STARTING:
            phase_str = "starting";
            title = t->starting;
            break;
        case MW_PHASE_STOPPING:
            phase_str = "stopping";
            if (p->mode == MW_STOP_WHEN_DONE) {
                title = t->stopping_title;
                snprintf(body0, sizeof(body0), "%s", t->stopping_body);
            } else {
                title = t->stopping_now;
            }
            break;
        case MW_PHASE_FAILED:
            phase_str = "failed";
            if (p->tail[0] != '\0') tail = p->tail;
            switch (p->cause.kind) {
                case MW_CAUSE_EXITED:
                    cause_str = "exited";
                    title = t->exited_title;
                    mw_fmt_exited_body(t, &p->cause, body0, sizeof(body0));
                    body1 = t->exited_hint;
                    break;
                case MW_CAUSE_NOT_READY:
                    cause_str = "not-ready";
                    title = t->not_ready_title;
                    mw_fmt_not_ready_body(t, MW_READY_TIMEOUT_SEC, body0, sizeof(body0));
                    break;
                case MW_CAUSE_NO_PROGRAM:
                    cause_str = "no-program";
                    title = t->no_program_title;
                    mw_fmt_no_program_body(t, p->cause.detail, body0, sizeof(body0));
                    break;
                case MW_CAUSE_SPAWN_FAILED:
                    cause_str = "spawn-failed";
                    title = t->spawn_title;
                    snprintf(body0, sizeof(body0), "%s", p->cause.detail);
                    break;
                default:
                    break;
            }
            break;
        default:
            return;
    }

    mw_req_t reqs[4];
    size_t nreqs = mw_offers(p, reqs);

    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b, "<!doctype html>\n<html lang=\"");
    mw_buf_append_html_escaped(&b, t->html_tag);
    mw_buf_append_str(&b, "\">\n");
    mw_buf_append_str(&b, STATUS_HEAD);
    mw_buf_append_str(&b, "<body data-phase=\"");
    mw_buf_append_html_escaped(&b, phase_str);
    mw_buf_append_str(&b, "\" data-cause=\"");
    mw_buf_append_html_escaped(&b, cause_str);
    mw_buf_append_fmt(&b, "\" data-paint=\"%d\">\n<main>\n  <div class=\"spinner\"></div>\n  <h1>", paint);
    mw_buf_append_html_escaped(&b, title);
    mw_buf_append_str(&b, "</h1>\n");
    if (body0[0] != '\0') {
        mw_buf_append_str(&b, "  <p>");
        mw_buf_append_html_escaped(&b, body0);
        mw_buf_append_str(&b, "</p>\n");
    }
    if (body1 && body1[0] != '\0') {
        mw_buf_append_str(&b, "  <p>");
        mw_buf_append_html_escaped(&b, body1);
        mw_buf_append_str(&b, "</p>\n");
    }
    if (tail && tail[0] != '\0') {
        mw_buf_append_str(&b, "  <pre>");
        mw_buf_append_html_escaped(&b, tail);
        mw_buf_append_str(&b, "</pre>\n");
    }
    if (nreqs > 0) {
        mw_buf_append_str(&b, "  <div class=\"actions\">\n");
        for (size_t i = 0; i < nreqs; i++) {
            const char *href = NULL;
            const char *label = NULL;
            bool primary = false;
            switch (reqs[i]) {
                case MW_REQ_RETRY:    href = MW_OPEN_RETRY;    label = t->retry;    primary = true; break;
                case MW_REQ_SHOW_LOG: href = MW_OPEN_SHOW_LOG; label = t->show_log; break;
                case MW_REQ_STOP_NOW: href = MW_OPEN_STOP_NOW; label = t->stop_now; break;
                default: break;
            }
            if (!href) continue;
            mw_buf_append_str(&b, "    <a href=\"");
            mw_buf_append_html_escaped(&b, href);
            mw_buf_append_str(&b, "\" target=\"_blank\"");
            if (primary) mw_buf_append_str(&b, " class=\"primary\"");
            mw_buf_append_str(&b, ">");
            mw_buf_append_html_escaped(&b, label);
            mw_buf_append_str(&b, "</a>\n");
        }
        mw_buf_append_str(&b, "  </div>\n");
    }
    mw_buf_append_str(&b, "</main>\n</body>\n</html>\n");
    out->html = mw_buf_detach(&b);
}

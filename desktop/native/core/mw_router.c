#include "mw_core.h"

#include <ctype.h>
#include <stdio.h>
#include <string.h>

static bool starts_with_ci(const char *s, const char *prefix) {
    while (*prefix) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return false;
        s++;
        prefix++;
    }
    return true;
}

mw_req_t mw_route(const char *raw, const char *open_print) {
    if (!raw || !raw[0]) return MW_REQ_DENIED;
    if (open_print && open_print[0] && strcmp(raw, open_print) == 0) return MW_REQ_PRINT;
    if (strcmp(raw, MW_OPEN_RETRY) == 0) return MW_REQ_RETRY;
    if (strcmp(raw, MW_OPEN_STOP_NOW) == 0) return MW_REQ_STOP_NOW;
    if (strcmp(raw, MW_OPEN_SHOW_LOG) == 0) return MW_REQ_SHOW_LOG;

    if (starts_with_ci(raw, "http://") || starts_with_ci(raw, "https://")) {
        const char *host = strstr(raw, "://") + 3;
        if (*host != '\0' && *host != '/' && *host != '?' && *host != '#') {
            return MW_REQ_EXTERNAL;
        }
        return MW_REQ_DENIED;
    }
    if (starts_with_ci(raw, "mailto:")) {
        const char *opaque = raw + 7;
        if (*opaque != '\0') return MW_REQ_EXTERNAL;
        return MW_REQ_DENIED;
    }
    return MW_REQ_DENIED;
}

bool mw_origin(const char *raw, char *out, size_t cap) {
    if (!raw || !out || cap == 0) return false;
    out[0] = '\0';
    if (starts_with_ci(raw, "blob:")) {
        raw += 5;
    }
    const char *sep = strstr(raw, "://");
    if (!sep || sep == raw) return false;
    size_t scheme_len = (size_t)(sep - raw);
    for (size_t i = 0; i < scheme_len; i++) {
        unsigned char c = (unsigned char)raw[i];
        if (!isalnum(c) && c != '+' && c != '-' && c != '.') return false;
    }
    const char *host_start = sep + 3;
    const char *host_end = host_start;
    while (*host_end && *host_end != '/' && *host_end != '?' && *host_end != '#') {
        host_end++;
    }
    if (host_end == host_start) return false;
    size_t host_len = (size_t)(host_end - host_start);
    if (scheme_len + 3 + host_len + 1 > cap) return false;

    size_t pos = 0;
    for (size_t i = 0; i < scheme_len; i++) {
        out[pos++] = (char)tolower((unsigned char)raw[i]);
    }
    out[pos++] = ':';
    out[pos++] = '/';
    out[pos++] = '/';
    for (size_t i = 0; i < host_len; i++) {
        out[pos++] = (char)tolower((unsigned char)host_start[i]);
    }
    out[pos] = '\0';
    return true;
}

bool mw_stays(const mw_phase_t *p, const char *raw) {
    if (!raw) return false;
    if (p->kind == MW_PHASE_READY) {
        char got[256];
        char want[256];
        if (!mw_origin(raw, got, sizeof(got))) return false;
        mw_child_origin(&p->child, want, sizeof(want));
        return strcmp(got, want) == 0;
    }
    return strcmp(raw, "about:blank") == 0;
}

size_t mw_offers(const mw_phase_t *p, mw_req_t out[4]) {
    size_t n = 0;
    switch (p->kind) {
        case MW_PHASE_READY:
            out[n++] = MW_REQ_PRINT;
            break;
        case MW_PHASE_FAILED:
            out[n++] = MW_REQ_RETRY;
            if (p->cause.kind == MW_CAUSE_EXITED || p->cause.kind == MW_CAUSE_NOT_READY) {
                out[n++] = MW_REQ_SHOW_LOG;
            }
            break;
        case MW_PHASE_STOPPING:
            if (p->mode == MW_STOP_WHEN_DONE) {
                out[n++] = MW_REQ_STOP_NOW;
            }
            break;
        default:
            break;
    }
    return n;
}

bool mw_phase_offers(const mw_phase_t *p, mw_req_t req) {
    mw_req_t list[4];
    size_t n = mw_offers(p, list);
    for (size_t i = 0; i < n; i++) {
        if (list[i] == req) return true;
    }
    return false;
}

static bool has_suffix(const char *s, const char *suffix) {
    size_t sl = strlen(s);
    size_t xl = strlen(suffix);
    return sl >= xl && strcmp(s + sl - xl, suffix) == 0;
}

void mw_window_title(const char *page_title, char *out, size_t cap) {
    if (!page_title) {
        snprintf(out, cap, "Markitai Web");
        return;
    }
    const char *p = page_title;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '\0') {
        snprintf(out, cap, "Markitai Web");
        return;
    }
    if (has_suffix(page_title, "Markitai Web")) {
        snprintf(out, cap, "%s", page_title);
    } else if (has_suffix(page_title, "Markitai")) {
        snprintf(out, cap, "%s Web", page_title);
    } else {
        snprintf(out, cap, "%s \xC2\xB7 Markitai Web", page_title);
    }
}

void mw_file_name(const char *title, char *out, size_t cap) {
    if (!out || cap == 0) return;
    char tmp[512];
    size_t len = 0;
    if (title) {
        for (const unsigned char *p = (const unsigned char *)title; *p && len < sizeof(tmp) - 1; p++) {
            unsigned char c = *p;
            if (c < 0x20 || c == 0x7f || strchr("<>:\"/\\|?*", (int)c) != NULL) {
                tmp[len++] = '-';
            } else {
                tmp[len++] = (char)c;
            }
        }
    }
    tmp[len] = '\0';

    /* Trim to <= 200 UTF-8 bytes without splitting a multi-byte rune. */
    while (len > 200) {
        len--;
        while (len > 0 && ((unsigned char)tmp[len] & 0xC0) == 0x80) {
            len--;
        }
    }
    tmp[len] = '\0';

    /* Trim leading/trailing spaces and dots. */
    size_t start = 0;
    while (start < len && (tmp[start] == ' ' || tmp[start] == '.')) start++;
    while (len > start && (tmp[len - 1] == ' ' || tmp[len - 1] == '.')) len--;
    tmp[len] = '\0';

    if (len == start) {
        snprintf(out, cap, "Markitai Web");
    } else {
        snprintf(out, cap, "%s", tmp + start);
    }
}

void mw_fit_size(int width, int height, int area_w, int area_h, int *out_w, int *out_h) {
    if (area_w > 0) {
        if (width > area_w) width = area_w;
        if (width < MW_MIN_WIDTH) width = MW_MIN_WIDTH;
    }
    if (area_h > 0) {
        if (height > area_h) height = area_h;
        if (height < MW_MIN_HEIGHT) height = MW_MIN_HEIGHT;
    }
    if (out_w) *out_w = width;
    if (out_h) *out_h = height;
}

static bool eq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++;
        b++;
    }
    return *a == '\0' && *b == '\0';
}

bool mw_format_ext_matches(const char *suggested_ext, const char *chosen_ext) {
    if (!suggested_ext || !suggested_ext[0]) return true;
    if (!chosen_ext || !chosen_ext[0]) return false;
    if (eq_ci(suggested_ext, ".md")) {
        return eq_ci(chosen_ext, ".md") || eq_ci(chosen_ext, ".markdown");
    }
    return eq_ci(suggested_ext, chosen_ext);
}

const char *mw_format_label(const char *ext_no_dot) {
    if (!ext_no_dot) return "";
    if (eq_ci(ext_no_dot, "pdf"))  return "PDF";
    if (eq_ci(ext_no_dot, "md"))   return "Markdown";
    if (eq_ci(ext_no_dot, "zip"))  return "ZIP";
    if (eq_ci(ext_no_dot, "html")) return "HTML";
    if (eq_ci(ext_no_dot, "json")) return "JSON";
    if (eq_ci(ext_no_dot, "txt"))  return "Text";
    return NULL;
}

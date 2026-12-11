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
#ifdef _WIN32
    if (starts_with_ci(raw, "data:text/html")) return true;
#endif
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
        snprintf(out, cap, "Markitai");
        return;
    }
    const char *p = page_title;
    while (*p && isspace((unsigned char)*p)) p++;
    if (*p == '\0') {
        snprintf(out, cap, "Markitai");
        return;
    }
    if (has_suffix(page_title, "Markitai")) {
        snprintf(out, cap, "%s", page_title);
    } else {
        snprintf(out, cap, "%s \xC2\xB7 Markitai", page_title);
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
        snprintf(out, cap, "Markitai");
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

bool mw_safe_version_str(const char *ver) {
    if (!ver || !ver[0]) return false;
    if (ver[0] < '0' || ver[0] > '9') return false;
    bool has_dot = false;
    size_t len = 0;
    for (const char *p = ver; *p; p++, len++) {
        if (len >= 63) return false;
        unsigned char c = (unsigned char)*p;
        if (c == '.') {
            has_dot = true;
            if (p[1] == '.') return false;
        } else if (!isalnum(c) && c != '-' && c != '_') {
            return false;
        }
    }
    return has_dot;
}

static bool is_hex_digit(char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

bool mw_sha256_hex_equal(const char *a, const char *b) {
    if (!a || !b) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < 64; i++) {
        if (!is_hex_digit(a[i]) || !is_hex_digit(b[i])) return false;
        unsigned char ca = (unsigned char)tolower((unsigned char)a[i]);
        unsigned char cb = (unsigned char)tolower((unsigned char)b[i]);
        diff |= (unsigned char)(ca ^ cb);
    }
    if (a[64] != '\0' || b[64] != '\0') return false;
    return diff == 0;
}

bool mw_sha256sums_find(const char *sums, const char *asset_name, char out_hex[65]) {
    if (out_hex) out_hex[0] = '\0';
    if (!sums || !asset_name || !asset_name[0] || !out_hex) return false;
    size_t want_len = strlen(asset_name);
    for (size_t i = 0; i < want_len; i++) {
        char c = asset_name[i];
        if (c == '/' || c == '\\' || c == '\r' || c == '\n') return false;
        if (c == '.' && i + 1 < want_len && asset_name[i + 1] == '.') return false;
    }

    const char *p = sums;
    while (*p) {
        const char *line_start = p;
        while (*p && *p != '\n') p++;
        size_t line_len = (size_t)(p - line_start);
        if (*p == '\n') p++;
        while (line_len > 0 && line_start[line_len - 1] == '\r') {
            line_len--;
        }
        if (line_len < 66) continue;
        bool hex_ok = true;
        for (size_t i = 0; i < 64; i++) {
            if (!is_hex_digit(line_start[i])) {
                hex_ok = false;
                break;
            }
        }
        if (!hex_ok) continue;
        if (line_start[64] != ' ' || (line_start[65] != ' ' && line_start[65] != '*')) {
            continue;
        }
        const char *name = line_start + 66;
        size_t name_len = line_len - 66;
        if (name_len == want_len && memcmp(name, asset_name, want_len) == 0) {
            for (size_t i = 0; i < 64; i++) {
                out_hex[i] = (char)tolower((unsigned char)line_start[i]);
            }
            out_hex[64] = '\0';
            return true;
        }
    }
    return false;
}

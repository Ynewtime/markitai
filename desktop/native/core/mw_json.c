#include "mw_core.h"

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Minimal strict top-level JSON object scanner for small desktop control/config
 * objects (web.json, env-cache.json, serve/control, /api/capabilities,
 * /api/update/control). Properly skips nested objects/arrays and unescapes JSON strings. */

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static bool hex_val(char c, unsigned *out) {
    if (c >= '0' && c <= '9') { *out = (unsigned)(c - '0'); return true; }
    if (c >= 'a' && c <= 'f') { *out = (unsigned)(c - 'a' + 10); return true; }
    if (c >= 'A' && c <= 'F') { *out = (unsigned)(c - 'A' + 10); return true; }
    return false;
}

static bool append_utf8(mw_buf_t *b, uint32_t cp) {
    char tmp[4];
    if (cp <= 0x7F) {
        tmp[0] = (char)cp;
        return mw_buf_append(b, tmp, 1);
    } else if (cp <= 0x7FF) {
        tmp[0] = (char)(0xC0 | (cp >> 6));
        tmp[1] = (char)(0x80 | (cp & 0x3F));
        return mw_buf_append(b, tmp, 2);
    } else if (cp <= 0xFFFF) {
        tmp[0] = (char)(0xE0 | (cp >> 12));
        tmp[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[2] = (char)(0x80 | (cp & 0x3F));
        return mw_buf_append(b, tmp, 3);
    } else if (cp <= 0x10FFFF) {
        tmp[0] = (char)(0xF0 | (cp >> 18));
        tmp[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        tmp[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        tmp[3] = (char)(0x80 | (cp & 0x3F));
        return mw_buf_append(b, tmp, 4);
    }
    return false;
}

static const char *parse_string(const char *p, mw_buf_t *out) {
    if (*p != '"') return NULL;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\') {
            p++;
            switch (*p) {
                case '"':  if (out && !mw_buf_append_char(out, '"')) return NULL; p++; break;
                case '\\': if (out && !mw_buf_append_char(out, '\\')) return NULL; p++; break;
                case '/':  if (out && !mw_buf_append_char(out, '/')) return NULL; p++; break;
                case 'b':  if (out && !mw_buf_append_char(out, '\b')) return NULL; p++; break;
                case 'f':  if (out && !mw_buf_append_char(out, '\f')) return NULL; p++; break;
                case 'n':  if (out && !mw_buf_append_char(out, '\n')) return NULL; p++; break;
                case 'r':  if (out && !mw_buf_append_char(out, '\r')) return NULL; p++; break;
                case 't':  if (out && !mw_buf_append_char(out, '\t')) return NULL; p++; break;
                case 'u': {
                    unsigned h[4];
                    if (!p[1] || !p[2] || !p[3] || !p[4]) return NULL;
                    for (int i = 0; i < 4; i++) {
                        if (!hex_val(p[1 + i], &h[i])) return NULL;
                    }
                    uint32_t cp = (h[0] << 12) | (h[1] << 8) | (h[2] << 4) | h[3];
                    p += 5;
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                        unsigned l[4];
                        if (p[2] && p[3] && p[4] && p[5] &&
                            hex_val(p[2], &l[0]) && hex_val(p[3], &l[1]) &&
                            hex_val(p[4], &l[2]) && hex_val(p[5], &l[3])) {
                            uint32_t low = (l[0] << 12) | (l[1] << 8) | (l[2] << 4) | l[3];
                            if (low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                                p += 6;
                            }
                        }
                    }
                    if (out && !append_utf8(out, cp)) return NULL;
                    break;
                }
                default:
                    return NULL;
            }
        } else {
            if (out && !mw_buf_append_char(out, *p)) return NULL;
            p++;
        }
    }
    if (*p != '"') return NULL;
    return p + 1;
}

static const char *skip_value(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        return parse_string(p, NULL);
    }
    if (*p == '{' || *p == '[') {
        char open = *p;
        char close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = parse_string(p, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return depth == 0 ? p : NULL;
    }
    /* number / true / false / null */
    const char *start = p;
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p > start ? p : NULL;
}

static const char *find_top_key(const char *json, const char *key) {
    if (!json || !key) return NULL;
    const char *p = skip_ws(json);
    if (*p != '{') return NULL;
    p = skip_ws(p + 1);
    if (*p == '}') return NULL;

    while (*p) {
        mw_buf_t k;
        mw_buf_init(&k);
        const char *next = parse_string(p, &k);
        if (!next) {
            mw_buf_free(&k);
            return NULL;
        }
        p = skip_ws(next);
        if (*p != ':') {
            mw_buf_free(&k);
            return NULL;
        }
        p = skip_ws(p + 1);
        bool match = (k.data && strcmp(k.data, key) == 0);
        mw_buf_free(&k);
        if (match) {
            return p;
        }
        p = skip_value(p);
        if (!p) return NULL;
        p = skip_ws(p);
        if (*p == ',') {
            p = skip_ws(p + 1);
            continue;
        }
        if (*p == '}') return NULL;
        return NULL;
    }
    return NULL;
}

bool mw_json_get_string(const char *json, const char *key, char *out, size_t cap) {
    if (!out || cap == 0) return false;
    const char *v = find_top_key(json, key);
    if (!v || *v != '"') return false;
    mw_buf_t b;
    mw_buf_init(&b);
    if (!parse_string(v, &b)) {
        mw_buf_free(&b);
        return false;
    }
    if (b.len >= cap) {
        memcpy(out, b.data, cap - 1);
        out[cap - 1] = '\0';
    } else if (b.data) {
        memcpy(out, b.data, b.len + 1);
    } else {
        out[0] = '\0';
    }
    mw_buf_free(&b);
    return true;
}

bool mw_json_get_int(const char *json, const char *key, int *out) {
    const char *v = find_top_key(json, key);
    if (!v) return false;
    if (*v == '-') {
        if (!isdigit((unsigned char)v[1])) return false;
    } else if (!isdigit((unsigned char)*v)) {
        return false;
    }
    errno = 0;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    if (end == v || errno == ERANGE || val < INT_MIN || val > INT_MAX) return false;
    if (*end != '\0' && *end != ',' && *end != '}' && !isspace((unsigned char)*end)) return false;
    if (out) *out = (int)val;
    return true;
}

bool mw_json_get_bool(const char *json, const char *key, bool *out) {
    const char *v = find_top_key(json, key);
    if (!v) return false;
    if (strncmp(v, "true", 4) == 0 && (v[4] == '\0' || v[4] == ',' || v[4] == '}' || isspace((unsigned char)v[4]))) {
        if (out) *out = true;
        return true;
    }
    if (strncmp(v, "false", 5) == 0 && (v[5] == '\0' || v[5] == ',' || v[5] == '}' || isspace((unsigned char)v[5]))) {
        if (out) *out = false;
        return true;
    }
    return false;
}

void mw_strv_free(char **items, size_t count) {
    if (!items) return;
    for (size_t i = 0; i < count; i++) {
        free(items[i]);
    }
    free(items);
}

bool mw_json_parse_string_array(const char *json, const char *key, char ***out_items, size_t *out_count) {
    *out_items = NULL;
    *out_count = 0;
    const char *v = find_top_key(json, key);
    if (!v || *v != '[') return false;
    const char *p = skip_ws(v + 1);
    if (*p == ']') return true;

    size_t cap = 16;
    size_t count = 0;
    char **items = (char **)malloc(cap * sizeof(char *));
    if (!items) return false;

    while (*p) {
        mw_buf_t s;
        mw_buf_init(&s);
        const char *next = parse_string(p, &s);
        if (!next) {
            mw_buf_free(&s);
            mw_strv_free(items, count);
            return false;
        }
        if (count == cap) {
            cap *= 2;
            char **ni = (char **)realloc(items, cap * sizeof(char *));
            if (!ni) {
                mw_buf_free(&s);
                mw_strv_free(items, count);
                return false;
            }
            items = ni;
        }
        items[count++] = mw_buf_detach(&s);
        p = skip_ws(next);
        if (*p == ',') {
            p = skip_ws(p + 1);
            continue;
        }
        if (*p == ']') {
            *out_items = items;
            *out_count = count;
            return true;
        }
        mw_strv_free(items, count);
        return false;
    }
    mw_strv_free(items, count);
    return false;
}

#include "mw_core.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char **environ;
#endif

#define MW_APP_ENV_MAX 32
typedef struct {
    char key[64];
    bool had_orig;
    char *orig_val;
} mw_app_env_entry_t;

#ifdef _WIN32
static INIT_ONCE g_app_env_once = INIT_ONCE_STATIC_INIT;
static mw_mutex_t g_app_env_mu;
static BOOL CALLBACK app_env_mu_init(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    mw_mutex_init(&g_app_env_mu);
    return TRUE;
}
static inline void app_env_lock(void) {
    InitOnceExecuteOnce(&g_app_env_once, app_env_mu_init, NULL, NULL);
    mw_mutex_lock(&g_app_env_mu);
}
static inline void app_env_unlock(void) { mw_mutex_unlock(&g_app_env_mu); }
#else
static pthread_mutex_t g_app_env_mu = PTHREAD_MUTEX_INITIALIZER;
static inline void app_env_lock(void) { pthread_mutex_lock(&g_app_env_mu); }
static inline void app_env_unlock(void) { pthread_mutex_unlock(&g_app_env_mu); }
#endif

static mw_app_env_entry_t g_app_env[MW_APP_ENV_MAX];
static size_t g_app_env_count = 0;

static bool env_key_eq_n(const char *a, size_t alen, const char *b, size_t blen) {
    if (alen != blen) return false;
#ifdef _WIN32
    for (size_t i = 0; i < alen; i++) {
        if (toupper((unsigned char)a[i]) != toupper((unsigned char)b[i])) return false;
    }
    return true;
#else
    return memcmp(a, b, alen) == 0;
#endif
}

void mw_app_env_note(const char *key) {
    if (!key || !key[0]) return;
    app_env_lock();
    size_t klen = strlen(key);
    for (size_t i = 0; i < g_app_env_count; i++) {
        if (env_key_eq_n(g_app_env[i].key, strlen(g_app_env[i].key), key, klen)) {
            app_env_unlock();
            return;
        }
    }
    if (g_app_env_count < MW_APP_ENV_MAX) {
        mw_app_env_entry_t *e = &g_app_env[g_app_env_count++];
        snprintf(e->key, sizeof(e->key), "%s", key);
#ifdef _WIN32
        wchar_t *wkey = mw_utf8_to_wide(key);
        DWORD n = wkey ? GetEnvironmentVariableW(wkey, NULL, 0) : 0;
        if (wkey && n > 0) {
            wchar_t *wval = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
            if (wval && GetEnvironmentVariableW(wkey, wval, n) > 0) {
                e->had_orig = true;
                e->orig_val = mw_wide_to_utf8(wval);
            } else {
                e->had_orig = false;
                e->orig_val = NULL;
            }
            free(wval);
        } else {
            e->had_orig = false;
            e->orig_val = NULL;
        }
        free(wkey);
#else
        const char *cur = getenv(key);
        if (cur) {
            e->had_orig = true;
            e->orig_val = strdup(cur);
        } else {
            e->had_orig = false;
            e->orig_val = NULL;
        }
#endif
    }
    app_env_unlock();
}

void mw_app_env_set(const char *key, const char *value) {
    if (!key || !key[0]) return;
    mw_app_env_note(key);
#ifdef _WIN32
    wchar_t *wkey = mw_utf8_to_wide(key);
    wchar_t *wval = value ? mw_utf8_to_wide(value) : NULL;
    if (wkey) {
        SetEnvironmentVariableW(wkey, wval);
    }
    free(wkey);
    free(wval);
#else
    if (value) {
        setenv(key, value, 1);
    } else {
        unsetenv(key);
    }
#endif
}

void mw_app_env_for_each(mw_app_env_cb cb, void *ctx) {
    if (!cb) return;
    app_env_lock();
    for (size_t i = 0; i < g_app_env_count; i++) {
        cb(g_app_env[i].key, g_app_env[i].orig_val, g_app_env[i].had_orig, ctx);
    }
    app_env_unlock();
}

static bool app_env_is_noted_locked(const char *name, size_t nlen) {
    for (size_t i = 0; i < g_app_env_count; i++) {
        if (env_key_eq_n(g_app_env[i].key, strlen(g_app_env[i].key), name, nlen)) {
            return true;
        }
    }
    return false;
}

static bool env_put(mw_env_t *e, const char *kv) {
    if (!e || !kv) return false;
    const char *eq = strchr(kv, '=');
    size_t nlen = eq ? (size_t)(eq - kv) : strlen(kv);
    char *dup = strdup(kv);
    if (!dup) return false;

    size_t first_match = e->count;
    size_t w = 0;
    for (size_t i = 0; i < e->count; i++) {
        const char *cur = e->items[i];
        const char *ceq = strchr(cur, '=');
        size_t clen = ceq ? (size_t)(ceq - cur) : strlen(cur);
        if (env_key_eq_n(cur, clen, kv, nlen)) {
            free(e->items[i]);
            if (first_match == e->count) {
                first_match = w;
                e->items[w++] = dup;
            }
        } else {
            e->items[w++] = e->items[i];
        }
    }
    if (first_match < e->count) {
        e->count = w;
        e->items[e->count] = NULL;
        return true;
    }

    char **ni = (char **)realloc(e->items, (e->count + 2) * sizeof(char *));
    if (!ni) {
        free(dup);
        return false;
    }
    e->items = ni;
    e->items[e->count++] = dup;
    e->items[e->count] = NULL;
    return true;
}

static void restore_user_env(const mw_env_t *src, mw_env_t *dst) {
    memset(dst, 0, sizeof(*dst));
    app_env_lock();
    if (src) {
        for (size_t i = 0; i < src->count; i++) {
            const char *kv = src->items[i];
            const char *eq = strchr(kv, '=');
            size_t nlen = eq ? (size_t)(eq - kv) : strlen(kv);
            if (app_env_is_noted_locked(kv, nlen)) {
                continue;
            }
            (void)env_put(dst, kv);
        }
    }
    for (size_t i = 0; i < g_app_env_count; i++) {
        if (g_app_env[i].had_orig && g_app_env[i].orig_val) {
            mw_buf_t b;
            mw_buf_init(&b);
            if (!mw_buf_append_fmt(&b, "%s=%s", g_app_env[i].key, g_app_env[i].orig_val) || !b.data) {
                mw_buf_free(&b);
                continue;
            }
            (void)env_put(dst, b.data);
            mw_buf_free(&b);
        }
    }
    app_env_unlock();
}

#ifndef _WIN32
static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}
#endif

void mw_env_free(mw_env_t *e) {
    if (!e) return;
    mw_strv_free(e->items, e->count);
    e->items = NULL;
    e->count = 0;
}

static bool env_push(mw_env_t *e, const char *kv) {
    char **ni = (char **)realloc(e->items, (e->count + 2) * sizeof(char *));
    if (!ni) return false;
    e->items = ni;
    e->items[e->count] = strdup(kv);
    if (!e->items[e->count]) return false;
    e->count++;
    e->items[e->count] = NULL;
    return true;
}

const char *mw_env_get(const mw_env_t *e, const char *key) {
    if (!e || !key) return NULL;
    size_t klen = strlen(key);
    const char *found = NULL;
    for (size_t i = 0; i < e->count; i++) {
        const char *kv = e->items[i];
        const char *eq = strchr(kv, '=');
        if (eq && env_key_eq_n(kv, (size_t)(eq - kv), key, klen)) {
            found = eq + 1;
        }
    }
    return found;
}

void mw_env_snapshot(mw_env_t *out) {
    memset(out, 0, sizeof(*out));
#ifdef _WIN32
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return;
    for (const wchar_t *p = block; *p; p += wcslen(p) + 1) {
        if (*p == L'=') continue; /* Skip hidden per-drive CWD entries (=C:=...). */
        char *u = mw_wide_to_utf8(p);
        if (u) {
            (void)env_push(out, u);
            free(u);
        }
    }
    FreeEnvironmentStringsW(block);
#else
    if (!environ) return;
    for (char **p = environ; *p; p++) {
        (void)env_push(out, *p);
    }
#endif
}

void mw_env_clone(const mw_env_t *src, mw_env_t *out) {
    memset(out, 0, sizeof(*out));
    if (!src) return;
    for (size_t i = 0; i < src->count; i++) {
        (void)env_push(out, src->items[i]);
    }
}

static void copy_current_env(mw_env_t *out) {
    mw_env_snapshot(out);
}

bool mw_has_terminal(void) {
#ifdef _WIN32
    return GetConsoleWindow() != NULL;
#else
    int fd = open("/dev/tty", O_RDWR | O_CLOEXEC);
    if (fd < 0) return false;
    close(fd);
    return true;
#endif
}

static void clean_path(const char *in, char *out, size_t cap) {
    if (!in || !out || cap == 0) return;
    size_t j = 0;
    for (size_t i = 0; in[i] && j + 1 < cap; i++) {
#ifdef _WIN32
        char c = in[i];
        if ((c == '\\' || c == '/') && j > 0 && (out[j - 1] == '\\' || out[j - 1] == '/')) {
            if (j == 1 && i == 1 && c == '\\' && out[0] == '\\') {
                /* Keep leading UNC \\ */
            } else {
                continue;
            }
        }
        out[j++] = c;
#else
        if (in[i] == '/' && j > 0 && out[j - 1] == '/') continue;
        out[j++] = in[i];
#endif
    }
#ifdef _WIN32
    while (j > 1 && (out[j - 1] == '/' || out[j - 1] == '\\')) {
        if (j == 3 && out[1] == ':') break;
        j--;
    }
#else
    while (j > 1 && out[j - 1] == '/') j--;
#endif
    out[j] = '\0';
}

void mw_markitai_home(const mw_env_t *env, const char *user_home, char *out, size_t cap) {
    const char *val = mw_env_get(env, "MARKITAI_HOME");
    char raw[1024];
#ifdef _WIN32
    const char sep = '\\';
#else
    const char sep = '/';
#endif
    if (!val || !val[0]) {
        snprintf(raw, sizeof(raw), "%s%c.markitai", user_home ? user_home : "", sep);
    } else if (val[0] == '~' && (val[1] == '\0' || val[1] == '/' || val[1] == '\\')) {
        snprintf(raw, sizeof(raw), "%s%s", user_home ? user_home : "", val + 1);
    } else if (mw_is_abs_path(val)) {
        snprintf(raw, sizeof(raw), "%s", val);
    } else {
        snprintf(raw, sizeof(raw), "%s%c%s", user_home ? user_home : "", sep, val);
    }
    clean_path(raw, out, cap);
}

static bool has_prefix_ci(const char *s, size_t slen, const char *prefix) {
    size_t plen = strlen(prefix);
    if (slen < plen) return false;
    for (size_t i = 0; i < plen; i++) {
        if (toupper((unsigned char)s[i]) != toupper((unsigned char)prefix[i])) return false;
    }
    return true;
}

static bool eq_ci_n(const char *s, size_t slen, const char *other) {
    size_t olen = strlen(other);
    if (slen != olen) return false;
    for (size_t i = 0; i < slen; i++) {
        if (toupper((unsigned char)s[i]) != toupper((unsigned char)other[i])) return false;
    }
    return true;
}

void mw_build_child_env(const mw_env_t *login, const char *token, const char *lang_code,
                        const char *home, mw_env_t *out) {
    mw_env_t restored;
    restore_user_env(login, &restored);
    memset(out, 0, sizeof(*out));
    for (size_t i = 0; i < restored.count; i++) {
        const char *kv = restored.items[i];
        const char *eq = strchr(kv, '=');
        size_t nlen = eq ? (size_t)(eq - kv) : strlen(kv);
        if (has_prefix_ci(kv, nlen, "MARKITAI_SERVE_") ||
            has_prefix_ci(kv, nlen, "MYGO_") ||
            eq_ci_n(kv, nlen, "MARKITAI_HOME") ||
            eq_ci_n(kv, nlen, "MARKITAI_READY_FD") ||
            eq_ci_n(kv, nlen, "MARKITAI_READY_HANDLE")) {
            continue;
        }
        (void)env_put(out, kv);
    }
    const char *orig_home = mw_env_get(&restored, "MARKITAI_HOME");
    if (orig_home && orig_home[0]) {
        char buf[1200];
        snprintf(buf, sizeof(buf), "MARKITAI_HOME=%s", home ? home : "");
        (void)env_put(out, buf);
    }
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "MARKITAI_SERVE_TOKEN=%s", token ? token : "");
        (void)env_put(out, buf);
    }
    const char *v_lang = mw_env_get(&restored, "LANG");
    const char *v_lcall = mw_env_get(&restored, "LC_ALL");
    const char *v_lcmsg = mw_env_get(&restored, "LC_MESSAGES");
    const char *v_mlang = mw_env_get(&restored, "MARKITAI_LANG");
    if ((!v_lang || !v_lang[0]) && (!v_lcall || !v_lcall[0]) &&
        (!v_lcmsg || !v_lcmsg[0]) && (!v_mlang || !v_mlang[0])) {
        const char *loc = (lang_code && strcmp(lang_code, "zh") == 0) ? "zh_CN.UTF-8" : "en_US.UTF-8";
        char buf[64];
        snprintf(buf, sizeof(buf), "LANG=%s", loc);
        (void)env_put(out, buf);
    }
    mw_env_free(&restored);
}

#ifdef _WIN32
void mw_build_fallback_env_from(const mw_env_t *base_env, mw_env_t *out) {
    restore_user_env(base_env, out);
}
#else
static void resolve_home_from_env(const mw_env_t *env, char *out, size_t cap) {
    const char *h = mw_env_get(env, "HOME");
    if (h && h[0]) {
        snprintf(out, cap, "%s", h);
        return;
    }
    struct passwd pw;
    struct passwd *res = NULL;
    char pbuf[1024];
    if (getpwuid_r(getuid(), &pw, pbuf, sizeof(pbuf), &res) == 0 && res && res->pw_dir && res->pw_dir[0]) {
        snprintf(out, cap, "%s", res->pw_dir);
        return;
    }
    if (cap > 0) out[0] = '\0';
}

void mw_build_fallback_env_from(const mw_env_t *base_env, mw_env_t *out) {
    restore_user_env(base_env, out);
    const char *cur_path = mw_env_get(out, "PATH");
    char home[1024];
    resolve_home_from_env(out, home, sizeof(home));
    char local_bin[1100];
    if (home[0]) {
        snprintf(local_bin, sizeof(local_bin), "%s/.local/bin", home);
    } else {
        local_bin[0] = '\0';
    }

    const char *extras[3] = {"/opt/homebrew/bin", "/usr/local/bin", local_bin};
    mw_buf_t p;
    mw_buf_init(&p);
    mw_buf_append_str(&p, "PATH=");
    if (cur_path && cur_path[0]) {
        mw_buf_append_str(&p, cur_path);
    }
    for (int i = 0; i < 3; i++) {
        if (!extras[i][0]) continue;
        bool present = false;
        if (cur_path) {
            const char *s = cur_path;
            size_t elen = strlen(extras[i]);
            while (*s) {
                const char *colon = strchr(s, ':');
                size_t seg = colon ? (size_t)(colon - s) : strlen(s);
                if (seg == elen && strncmp(s, extras[i], elen) == 0) {
                    present = true;
                    break;
                }
                if (!colon) break;
                s = colon + 1;
            }
        }
        if (!present) {
            if (p.len > 5) mw_buf_append_char(&p, ':');
            mw_buf_append_str(&p, extras[i]);
        }
    }
    if (p.data) {
        (void)env_put(out, p.data);
    }
    mw_buf_free(&p);
}
#endif

void mw_build_fallback_env(mw_env_t *out) {
    mw_env_t cur;
    copy_current_env(&cur);
    mw_build_fallback_env_from(&cur, out);
    mw_env_free(&cur);
}

bool mw_parse_login_env(const char *data, size_t len, const char *marker, mw_env_t *out, char *err_buf, size_t err_cap) {
    memset(out, 0, sizeof(*out));
    size_t mlen = strlen(marker);
    if (!data || len < mlen) {
        if (err_buf) snprintf(err_buf, err_cap, "the login shell printed no environment");
        return false;
    }
    /* Find start marker in raw bytes (data may contain embedded NULs). */
    const char *start = NULL;
    for (size_t i = 0; i + mlen <= len; i++) {
        if (memcmp(data + i, marker, mlen) == 0) {
            start = data + i + mlen;
            break;
        }
    }
    if (!start) {
        if (err_buf) snprintf(err_buf, err_cap, "the login shell printed no environment");
        return false;
    }
    const char *end = data + len;
    const char *p = start;
    while (p < end) {
        const char *nul = (const char *)memchr(p, '\0', (size_t)(end - p));
        size_t flen = nul ? (size_t)(nul - p) : (size_t)(end - p);
        if (flen >= mlen && memcmp(p, marker, mlen) == 0) {
            const char *path = mw_env_get(out, "PATH");
            if (!path || !path[0]) {
                mw_env_free(out);
                if (err_buf) snprintf(err_buf, err_cap, "the login shell's environment has no PATH");
                return false;
            }
            return true;
        }
        const char *eq = (const char *)memchr(p, '=', flen);
        if (eq && eq > p) {
            char *kv = (char *)malloc(flen + 1);
            if (kv) {
                memcpy(kv, p, flen);
                kv[flen] = '\0';
                env_push(out, kv);
                free(kv);
            }
        }
        if (!nul) break;
        p = nul + 1;
    }
    mw_env_free(out);
    if (err_buf) snprintf(err_buf, err_cap, "the login shell's environment was cut short");
    return false;
}

#ifndef _WIN32
static const char *login_shell_path(const mw_env_t *base) {
    const char *sh = mw_env_get(base, "SHELL");
    if (sh && sh[0]) return sh;
#if defined(__APPLE__)
    return "/bin/zsh";
#else
    return "/bin/sh";
#endif
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

/* Digest inherited desktop-session proxy, TLS CA, locale and Markitai runtime
 * variables (e.g. from systemd environment.d, Hyprland/GNOME/KDE sessions or
 * launchctl setenv) so changing or clearing them invalidates env-cache.json on
 * relaunch even when shell startup files were not edited. */
static uint64_t inherited_net_env_hash(const mw_env_t *base) {
    static const char *const keys[] = {
        "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
        "https_proxy", "http_proxy", "all_proxy", "no_proxy",
        "SSL_CERT_FILE", "SSL_CERT_DIR",
        "PATH", "LANG", "LC_ALL", "LC_CTYPE",
        "MARKITAI_HOME", "MARKITAI_NO_REMOTE_FETCH",
        "MARKITAI_OCR_BACKEND", "MARKITAI_BROWSER_PATH",
    };
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        const char *v = mw_env_get(base, keys[i]);
        h = fnv1a_update(h, keys[i], strlen(keys[i]));
        h = fnv1a_update(h, "=", 1);
        if (v) {
            h = fnv1a_update(h, "1:", 2);
            h = fnv1a_update(h, v, strlen(v));
        } else {
            h = fnv1a_update(h, "0", 1);
        }
        h = fnv1a_update(h, "\0", 1);
    }
    return h;
}

static bool contains_ci_substr(const char *hay, size_t hay_len, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0 || hay_len < nlen) return false;
    for (size_t i = 0; i + nlen <= hay_len; i++) {
        bool match = true;
        for (size_t j = 0; j < nlen; j++) {
            if (toupper((unsigned char)hay[i + j]) != toupper((unsigned char)needle[j])) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

/* Refuse to persist env-cache.json whenever the login shell environment
 * carries secret-bearing variables (API keys, tokens, passwords, cookies,
 * auth headers or private keys). The live child still receives the fresh
 * shell environment in memory, without writing plaintext credentials to disk. */
static bool is_sensitive_env_entry(const char *kv) {
    if (!kv) return false;
    const char *eq = strchr(kv, '=');
    size_t klen = eq ? (size_t)(eq - kv) : strlen(kv);
    if (klen == 0) return false;
    static const char *const markers[] = {
        "_KEY", "_TOKEN", "_SECRET", "_PASS",
        "CREDENTIAL", "COOKIE", "AUTH", "PRIVATE",
        "APIKEY", "ACCESS_ID", "SESSION_ID", "BEARER",
    };
    for (size_t i = 0; i < sizeof(markers) / sizeof(markers[0]); i++) {
        if (contains_ci_substr(kv, klen, markers[i])) {
            return true;
        }
    }
    return false;
}

static bool env_has_sensitive_entries(const mw_env_t *env) {
    if (!env) return false;
    for (size_t i = 0; i < env->count; i++) {
        if (is_sensitive_env_entry(env->items[i])) {
            return true;
        }
    }
    return false;
}

static char *shell_fingerprint(const mw_env_t *base, const char *home) {
    const char *zdot = mw_env_get(base, "ZDOTDIR");
    if (!zdot || !zdot[0]) zdot = home ? home : "";
    const char *mkhome = mw_env_get(base, "MARKITAI_HOME");
    if (!mkhome) mkhome = "";

    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b, mkhome);
    mw_buf_append_char(&b, '\t');
    mw_buf_append_str(&b, zdot);

    const char *sys_paths[5] = {
        "/etc/paths", "/etc/zshenv", "/etc/zprofile", "/etc/zshrc", "/etc/profile"
    };
    const char *zdot_rel[4] = { ".zshenv", ".zprofile", ".zshrc", ".zlogin" };
    const char *home_rel[7] = {
        ".profile", ".bash_profile", ".bash_login", ".bashrc",
        ".cshrc", ".login", ".config/fish/config.fish"
    };

    char paths[16][1024];
    int npaths = 0;
    for (int i = 0; i < 5; i++) snprintf(paths[npaths++], sizeof(paths[0]), "%s", sys_paths[i]);
    if (home && home[0]) {
        for (int i = 0; i < 4; i++) snprintf(paths[npaths++], sizeof(paths[0]), "%s/%s", zdot, zdot_rel[i]);
        for (int i = 0; i < 7; i++) snprintf(paths[npaths++], sizeof(paths[0]), "%s/%s", home, home_rel[i]);
    }
    for (int i = 0; i < npaths; i++) {
        mw_buf_append_char(&b, '|');
        struct stat st;
        if (stat(paths[i], &st) == 0) {
#if defined(__APPLE__)
            int64_t ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
            int64_t ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
            mw_buf_append_fmt(&b, "%llx:%llx", (unsigned long long)st.st_size, (unsigned long long)ns);
        }
    }
    mw_buf_append_fmt(&b, "|p:%016llx", (unsigned long long)inherited_net_env_hash(base));
    return mw_buf_detach(&b);
}

static bool read_env_cache(const char *path, const char *shell, const char *home, const char *key, mw_env_t *out) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    if (sz <= 0 || sz > (2 << 20)) {
        fclose(f);
        return false;
    }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return false;
    }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[n] = '\0';

    int ver = 0;
    char c_shell[512], c_home[1024], c_key[2048];
    bool ok = mw_json_get_int(buf, "version", &ver) && ver == 2 &&
              mw_json_get_string(buf, "shell", c_shell, sizeof(c_shell)) && strcmp(c_shell, shell) == 0 &&
              mw_json_get_string(buf, "home", c_home, sizeof(c_home)) && strcmp(c_home, home) == 0 &&
              mw_json_get_string(buf, "key", c_key, sizeof(c_key)) && strcmp(c_key, key) == 0;
    if (!ok) {
        free(buf);
        if (ver == 1) {
            (void)unlink(path);
        }
        return false;
    }
    char **items = NULL;
    size_t count = 0;
    if (!mw_json_parse_string_array(buf, "env", &items, &count)) {
        free(buf);
        return false;
    }
    free(buf);
    out->items = items;
    out->count = count;
    const char *p = mw_env_get(out, "PATH");
    if (!p || !p[0] || env_has_sensitive_entries(out)) {
        mw_env_free(out);
        (void)unlink(path);
        return false;
    }
    return true;
}

static void write_env_cache(const char *path, const char *shell, const char *home, const char *key, const mw_env_t *env) {
    if (env_has_sensitive_entries(env)) {
        (void)unlink(path);
        return;
    }
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", path);
    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = '\0';
        if (mw_mkdir_p(dir, 0700) != 0) return;
    }
    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_str(&b, "{\"version\":2,\"shell\":");
    mw_buf_append_json_escaped(&b, shell);
    mw_buf_append_str(&b, ",\"home\":");
    mw_buf_append_json_escaped(&b, home);
    mw_buf_append_str(&b, ",\"key\":");
    mw_buf_append_json_escaped(&b, key);
    mw_buf_append_str(&b, ",\"env\":[");
    for (size_t i = 0; i < env->count; i++) {
        if (i > 0) mw_buf_append_char(&b, ',');
        mw_buf_append_json_escaped(&b, env->items[i]);
    }
    mw_buf_append_str(&b, "]}");

    char tmp[1040];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd >= 0) {
        size_t written = 0;
        bool write_ok = true;
        while (written < b.len) {
            ssize_t wr = write(fd, b.data + written, b.len - written);
            if (wr < 0) {
                if (errno == EINTR) continue;
                write_ok = false;
                break;
            }
            if (wr == 0) {
                write_ok = false;
                break;
            }
            written += (size_t)wr;
        }
        int rc = close(fd);
        if (write_ok && rc == 0) {
            if (rename(tmp, path) != 0) unlink(tmp);
        } else {
            unlink(tmp);
        }
    }
    mw_buf_free(&b);
}

static bool run_shell_env(const mw_env_t *base_env, const char *shell, const mw_atomic_int_t *cancel_flag, mw_env_t *out, char *err_buf, size_t err_cap) {
    char tok[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(tok)) {
        snprintf(err_buf, err_cap, "failed to generate random marker");
        return false;
    }
    char marker[48];
    snprintf(marker, sizeof(marker), "markitai-env-%.16s", tok);

    char script[256];
    snprintf(script, sizeof(script), "printf %%s %s; env -0; printf %%s %s", marker, marker);

    int out_pipe[2], err_pipe[2], in_pipe[2] = {-1, -1};
    if (pipe(out_pipe) != 0) {
        snprintf(err_buf, err_cap, "pipe: %s", strerror(errno));
        return false;
    }
    if (pipe(err_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        snprintf(err_buf, err_cap, "pipe: %s", strerror(errno));
        return false;
    }

    const char *base = strrchr(shell, '/');
    base = base ? base + 1 : shell;
    bool is_csh = (strcmp(base, "csh") == 0 || strcmp(base, "tcsh") == 0);
    if (is_csh && pipe(in_pipe) != 0) {
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        snprintf(err_buf, err_cap, "pipe: %s", strerror(errno));
        return false;
    }

    mw_env_t shell_user;
    restore_user_env(base_env, &shell_user);

    pid_t pid = fork();
    if (pid < 0) {
        mw_env_free(&shell_user);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        if (is_csh) { close(in_pipe[0]); close(in_pipe[1]); }
        snprintf(err_buf, err_cap, "fork: %s", strerror(errno));
        return false;
    }

    if (pid == 0) {
        /* Child: detach into new session so interactive shells never block on SIGTTIN/SIGTTOU. */
        setsid();
        if (is_csh) {
            dup2(in_pipe[0], STDIN_FILENO);
            close(in_pipe[0]); close(in_pipe[1]);
        } else {
            int devnull = open("/dev/null", O_RDONLY);
            if (devnull >= 0) {
                dup2(devnull, STDIN_FILENO);
                close(devnull);
            }
        }
        dup2(out_pipe[1], STDOUT_FILENO);
        dup2(err_pipe[1], STDERR_FILENO);
        close(out_pipe[0]); close(out_pipe[1]);
        close(err_pipe[0]); close(err_pipe[1]);
        char *empty_env[1] = { NULL };
        char **envp = shell_user.items ? shell_user.items : empty_env;
        if (is_csh) {
            char *argv[] = { (char *)shell, (char *)"-l", NULL };
            execve(shell, argv, envp);
        } else {
            char *argv[] = { (char *)shell, (char *)"-l", (char *)"-i", (char *)"-c", script, NULL };
            execve(shell, argv, envp);
        }
        _exit(127);
    }
    mw_env_free(&shell_user);

    close(out_pipe[1]);
    close(err_pipe[1]);
    if (is_csh) {
        close(in_pipe[0]);
        mw_buf_t s;
        mw_buf_init(&s);
        mw_buf_append_fmt(&s, "%s\n", script);
        if (write(in_pipe[1], s.data, s.len) < 0) {}
        mw_buf_free(&s);
        close(in_pipe[1]);
    }

    fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    mw_buf_t stdout_buf, stderr_buf;
    mw_buf_init(&stdout_buf);
    mw_buf_init(&stderr_buf);

    int64_t deadline = now_ms() + (int64_t)MW_LOGIN_TIMEOUT_SEC * 1000;
    bool child_done = false;
    int status = 0;
    bool timed_out = false;
    int64_t drain_end = 0;

    while (out_pipe[0] >= 0 || err_pipe[0] >= 0 || !child_done) {
        if (cancel_flag && mw_atomic_load(cancel_flag)) {
            kill(-pid, SIGKILL);
            timed_out = true;
            break;
        }
        int64_t now = now_ms();
        if (!child_done) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                child_done = true;
                kill(-pid, SIGKILL);
                drain_end = now + 1000;
            } else if (now >= deadline) {
                kill(-pid, SIGKILL);
                waitpid(pid, &status, 0);
                child_done = true;
                timed_out = true;
                break;
            }
        } else if (now >= drain_end) {
            break;
        }

        struct pollfd fds[2];
        int nfds = 0;
        if (out_pipe[0] >= 0) { fds[nfds].fd = out_pipe[0]; fds[nfds].events = POLLIN; nfds++; }
        if (err_pipe[0] >= 0) { fds[nfds].fd = err_pipe[0]; fds[nfds].events = POLLIN; nfds++; }

        if (nfds == 0) {
            if (child_done) break;
            usleep(10000);
            continue;
        }

        int wait_ms = 50;
        int64_t lim = child_done ? drain_end : deadline;
        if (lim - now < wait_ms) wait_ms = (int)(lim - now);
        if (wait_ms < 1) wait_ms = 1;

        int pr = poll(fds, (nfds_t)nfds, wait_ms);
        if (pr > 0) {
            char tmp[4096];
            for (int i = 0; i < nfds; i++) {
                if (fds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                    ssize_t r = read(fds[i].fd, tmp, sizeof(tmp));
                    if (r > 0) {
                        mw_buf_t *dst = (fds[i].fd == out_pipe[0]) ? &stdout_buf : &stderr_buf;
                        if (dst->len < (2 << 20)) {
                            mw_buf_append(dst, tmp, (size_t)r);
                        }
                    } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) {
                        if (fds[i].fd == out_pipe[0]) { close(out_pipe[0]); out_pipe[0] = -1; }
                        else { close(err_pipe[0]); err_pipe[0] = -1; }
                    }
                }
            }
        }
    }

    if (out_pipe[0] >= 0) close(out_pipe[0]);
    if (err_pipe[0] >= 0) close(err_pipe[0]);
    if (!child_done) {
        kill(-pid, SIGKILL);
        waitpid(pid, &status, 0);
    }

    bool ok = false;
    if (timed_out) {
        snprintf(err_buf, err_cap, "its startup files did not finish within %ds", MW_LOGIN_TIMEOUT_SEC);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const char *last_line = "";
        if (stderr_buf.data && stderr_buf.len > 0) {
            size_t end = stderr_buf.len;
            while (end > 0 && isspace((unsigned char)stderr_buf.data[end - 1])) end--;
            stderr_buf.data[end] = '\0';
            char *nl = strrchr(stderr_buf.data, '\n');
            last_line = nl ? nl + 1 : stderr_buf.data;
        }
        if (last_line[0]) {
            snprintf(err_buf, err_cap, "exit status %d: %s", WIFEXITED(status) ? WEXITSTATUS(status) : -1, last_line);
        } else {
            snprintf(err_buf, err_cap, "exit status %d", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        }
    } else {
        ok = mw_parse_login_env(stdout_buf.data, stdout_buf.len, marker, out, err_buf, err_cap);
    }

    mw_buf_free(&stdout_buf);
    mw_buf_free(&stderr_buf);
    return ok;
}

bool mw_resolve_cached_login_env(const mw_env_t *base_env, const char *cache_path,
                                 const mw_atomic_int_t *cancel_flag,
                                 mw_env_t *out, char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    mw_env_t snap;
    const mw_env_t *base = base_env;
    if (!base) {
        copy_current_env(&snap);
        base = &snap;
    }
    if (mw_has_terminal()) {
        restore_user_env(base, out);
        if (!base_env) mw_env_free(&snap);
        return true;
    }
    const char *shell = login_shell_path(base);
    const char *home = mw_env_get(base, "HOME");
    if (!home) home = "";
    char *key = shell_fingerprint(base, home);
    if (cache_path && cache_path[0] && home[0] && key) {
        if (read_env_cache(cache_path, shell, home, key, out)) {
            free(key);
            if (!base_env) mw_env_free(&snap);
            return true;
        }
    }
    char raw_err[512];
    raw_err[0] = '\0';
    if (run_shell_env(base, shell, cancel_flag, out, raw_err, sizeof(raw_err))) {
        if (cache_path && cache_path[0] && home[0] && key) {
            write_env_cache(cache_path, shell, home, key, out);
        }
        free(key);
        if (!base_env) mw_env_free(&snap);
        return true;
    }
    free(key);
    mw_build_fallback_env_from(base, out);
    if (err_buf) snprintf(err_buf, err_cap, "%s: %s", shell, raw_err);
    if (!base_env) mw_env_free(&snap);
    return false;
}
#else
bool mw_resolve_cached_login_env(const mw_env_t *base_env, const char *cache_path,
                                 const mw_atomic_int_t *cancel_flag,
                                 mw_env_t *out, char *err_buf, size_t err_cap) {
    (void)cache_path;
    (void)cancel_flag;
    if (err_buf && err_cap > 0) err_buf[0] = '\0';
    if (base_env) {
        restore_user_env(base_env, out);
    } else {
        mw_env_t snap;
        copy_current_env(&snap);
        restore_user_env(&snap, out);
        mw_env_free(&snap);
    }
    return true;
}
#endif

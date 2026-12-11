#include "mw_core.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#else
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _WIN32
wchar_t *mw_utf8_to_wide(const char *s) {
    if (!s) return NULL;
    int n = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t *w = (wchar_t *)malloc((size_t)n * sizeof(wchar_t));
    if (!w) return NULL;
    if (MultiByteToWideChar(CP_UTF8, 0, s, -1, w, n) <= 0) {
        free(w);
        return NULL;
    }
    return w;
}

char *mw_wide_to_utf8(const wchar_t *w) {
    if (!w) return NULL;
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (n <= 0) return NULL;
    char *s = (char *)malloc((size_t)n);
    if (!s) return NULL;
    if (WideCharToMultiByte(CP_UTF8, 0, w, -1, s, n, NULL, NULL) <= 0) {
        free(s);
        return NULL;
    }
    return s;
}

static INIT_ONCE g_winsock_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK winsock_init_cb(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    WSADATA wsa;
    (void)WSAStartup(MAKEWORD(2, 2), &wsa);
    return TRUE;
}

void mw_winsock_init(void) {
    InitOnceExecuteOnce(&g_winsock_once, winsock_init_cb, NULL, NULL);
}

static bool win_mkdir_one(const char *utf8) {
    wchar_t *w = mw_utf8_to_wide(utf8);
    if (!w) return false;
    DWORD attrs = GetFileAttributesW(w);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY)) {
        free(w);
        return true;
    }
    BOOL ok = CreateDirectoryW(w, NULL);
    DWORD err = ok ? 0 : GetLastError();
    free(w);
    if (ok || err == ERROR_ALREADY_EXISTS) return true;
    return false;
}

int mw_mkdir_p(const char *path, uint32_t mode) {
    (void)mode;
    if (!path || !path[0]) return -1;
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
        if (len == 3 && tmp[1] == ':') break;
        tmp[--len] = '\0';
    }
    size_t start = 1;
    if (len >= 3 && tmp[1] == ':' && (tmp[2] == '\\' || tmp[2] == '/')) {
        start = 3;
    } else if (len >= 2 && tmp[0] == '\\' && tmp[1] == '\\') {
        /* UNC path: skip \\server\share\ */
        int slashes = 0;
        start = 2;
        while (start < len && slashes < 2) {
            if (tmp[start] == '\\' || tmp[start] == '/') slashes++;
            start++;
        }
    }
    for (size_t i = start; i < len; i++) {
        if (tmp[i] == '/' || tmp[i] == '\\') {
            char saved = tmp[i];
            tmp[i] = '\0';
            if (!win_mkdir_one(tmp)) return -1;
            tmp[i] = saved;
        }
    }
    return win_mkdir_one(tmp) ? 0 : -1;
}

void mw_user_home(char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    wchar_t wbuf[1024];
    DWORD n = GetEnvironmentVariableW(L"USERPROFILE", wbuf, (DWORD)(sizeof(wbuf) / sizeof(wbuf[0])));
    if (n > 0 && n < sizeof(wbuf) / sizeof(wbuf[0])) {
        char *u = mw_wide_to_utf8(wbuf);
        if (u) {
            snprintf(out, cap, "%s", u);
            free(u);
            return;
        }
    }
    n = GetEnvironmentVariableW(L"HOME", wbuf, (DWORD)(sizeof(wbuf) / sizeof(wbuf[0])));
    if (n > 0 && n < sizeof(wbuf) / sizeof(wbuf[0])) {
        char *u = mw_wide_to_utf8(wbuf);
        if (u) {
            snprintf(out, cap, "%s", u);
            free(u);
            return;
        }
    }
}
#else
int mw_mkdir_p(const char *path, uint32_t mode) {
    if (!path || !path[0]) return -1;
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    while (len > 1 && tmp[len - 1] == '/') {
        tmp[--len] = '\0';
    }
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, (mode_t)mode) != 0 && errno != EEXIST) {
                return -1;
            }
            *p = '/';
        }
    }
    if (mkdir(tmp, (mode_t)mode) != 0 && errno != EEXIST) {
        return -1;
    }
    return 0;
}

void mw_user_home(char *out, size_t cap) {
    const char *env_home = getenv("HOME");
    if (env_home && env_home[0]) {
        snprintf(out, cap, "%s", env_home);
        return;
    }
    struct passwd *pw = getpwuid(getuid());
    if (pw && pw->pw_dir && pw->pw_dir[0]) {
        snprintf(out, cap, "%s", pw->pw_dir);
        return;
    }
    if (cap > 0) out[0] = '\0';
}
#endif

void mw_memory_open(mw_memory_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    snprintf(m->path, sizeof(m->path), "%s", path ? path : "");
    mw_mutex_init(&m->mu);
    mw_mutex_init(&m->saving);

    FILE *f = NULL;
#ifdef _WIN32
    wchar_t *wpath = mw_utf8_to_wide(m->path);
    if (wpath) {
        f = _wfopen(wpath, L"rb");
        free(wpath);
    }
#else
    f = fopen(m->path, "rb");
#endif
    if (f) {
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        buf[n] = '\0';
        int port = 0;
        if (mw_json_get_int(buf, "port", &port) && port > 0 && port <= 65535) {
            m->cur.port = (uint16_t)port;
        }
        char theme[32];
        if (mw_json_get_string(buf, "theme", theme, sizeof(theme))) {
            m->cur.theme = mw_theme_parse(theme);
        }
    }
    m->saved = m->cur;
}

void mw_memory_destroy(mw_memory_t *m) {
    mw_mutex_destroy(&m->mu);
    mw_mutex_destroy(&m->saving);
}

mw_mem_data_t mw_memory_get(mw_memory_t *m) {
    mw_mutex_lock(&m->mu);
    mw_mem_data_t d = m->cur;
    mw_mutex_unlock(&m->mu);
    return d;
}

void mw_memory_set_port(mw_memory_t *m, uint16_t port) {
    mw_mutex_lock(&m->mu);
    m->cur.port = port;
    mw_mutex_unlock(&m->mu);
}

void mw_memory_set_theme(mw_memory_t *m, mw_theme_t theme) {
    mw_mutex_lock(&m->mu);
    m->cur.theme = theme;
    mw_mutex_unlock(&m->mu);
}

int mw_memory_save(mw_memory_t *m) {
    mw_mutex_lock(&m->saving);
    mw_mutex_lock(&m->mu);
    mw_mem_data_t cur = m->cur;
    mw_mem_data_t saved = m->saved;
    mw_mutex_unlock(&m->mu);

    if (cur.port == saved.port && cur.theme == saved.theme) {
        mw_mutex_unlock(&m->saving);
        return 0;
    }

    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", m->path);
    char *slash = strrchr(dir, '/');
#ifdef _WIN32
    char *bslash = strrchr(dir, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
    if (slash) {
        *slash = '\0';
        if (mw_mkdir_p(dir, 0700) != 0) {
            mw_mutex_unlock(&m->saving);
            return -1;
        }
    }

    mw_buf_t b;
    mw_buf_init(&b);
    mw_buf_append_char(&b, '{');
    bool first = true;
    if (cur.port != 0) {
        mw_buf_append_fmt(&b, "\"port\":%u", (unsigned)cur.port);
        first = false;
    }
    const char *theme_s = mw_theme_name(cur.theme);
    if (theme_s[0] != '\0') {
        if (!first) mw_buf_append_char(&b, ',');
        mw_buf_append_str(&b, "\"theme\":");
        mw_buf_append_json_escaped(&b, theme_s);
    }
    mw_buf_append_char(&b, '}');

#ifdef _WIN32
    static volatile LONG tmp_seq = 0;
    LONG seq = InterlockedIncrement(&tmp_seq);
    char tmp[1100];
    snprintf(tmp, sizeof(tmp), "%s.%lu.%ld.tmp", m->path,
             (unsigned long)GetCurrentProcessId(), (long)seq);
    wchar_t *wtmp = mw_utf8_to_wide(tmp);
    wchar_t *wdst = mw_utf8_to_wide(m->path);
    if (!wtmp || !wdst) {
        free(wtmp);
        free(wdst);
        mw_buf_free(&b);
        mw_mutex_unlock(&m->saving);
        return -1;
    }
    HANDLE hf = CreateFileW(wtmp, GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                            NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) {
        free(wtmp);
        free(wdst);
        mw_buf_free(&b);
        mw_mutex_unlock(&m->saving);
        return -1;
    }
    size_t written = 0;
    bool write_ok = true;
    while (written < b.len) {
        DWORD chunk = 0;
        if (!WriteFile(hf, b.data + written, (DWORD)(b.len - written), &chunk, NULL) || chunk == 0) {
            write_ok = false;
            break;
        }
        written += (size_t)chunk;
    }
    BOOL closed = CloseHandle(hf);
    if (!write_ok || !closed) {
        DeleteFileW(wtmp);
        free(wtmp);
        free(wdst);
        mw_buf_free(&b);
        mw_mutex_unlock(&m->saving);
        return -1;
    }

    /* Windows refuses to replace a file another process has open (antivirus
     * scan, backup, or a reader without FILE_SHARE_DELETE). Retry MoveFileExW
     * with progressive backoff (~5.3 s total), then fall back to a shared
     * in-place write if the destination is still held open. */
    static const DWORD delays_ms[] = {
        10, 20, 40, 60, 100, 150, 200, 250, 300, 350,
        400, 450, 500, 500, 500, 500, 500, 500
    };
    const size_t max_retries = sizeof(delays_ms) / sizeof(delays_ms[0]);
    BOOL moved = FALSE;
    DWORD last_err = 0;
    for (size_t attempt = 0; ; attempt++) {
        moved = MoveFileExW(wtmp, wdst, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        if (moved) break;
        last_err = GetLastError();
        if (attempt >= max_retries ||
            (last_err != ERROR_SHARING_VIOLATION && last_err != ERROR_ACCESS_DENIED)) {
            break;
        }
        Sleep(delays_ms[attempt]);
    }

    bool saved_ok = (moved != FALSE);
    if (!saved_ok && (last_err == ERROR_SHARING_VIOLATION || last_err == ERROR_ACCESS_DENIED)) {
        HANDLE dh = CreateFileW(wdst, GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (dh != INVALID_HANDLE_VALUE) {
            size_t dw = 0;
            bool dok = true;
            while (dw < b.len) {
                DWORD chunk = 0;
                if (!WriteFile(dh, b.data + dw, (DWORD)(b.len - dw), &chunk, NULL) || chunk == 0) {
                    dok = false;
                    break;
                }
                dw += (size_t)chunk;
            }
            BOOL dclosed = CloseHandle(dh);
            if (dok && dclosed) {
                saved_ok = true;
            }
        }
    }
    if (!moved) {
        DeleteFileW(wtmp);
    }
    mw_buf_free(&b);
    free(wtmp);
    free(wdst);
    if (!saved_ok) {
        mw_mutex_unlock(&m->saving);
        return -1;
    }
#else
    char tmp[1040];
    snprintf(tmp, sizeof(tmp), "%s.tmp", m->path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        mw_buf_free(&b);
        mw_mutex_unlock(&m->saving);
        return -1;
    }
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
    int close_rc = close(fd);
    mw_buf_free(&b);
    if (!write_ok || close_rc != 0) {
        unlink(tmp);
        mw_mutex_unlock(&m->saving);
        return -1;
    }
    if (rename(tmp, m->path) != 0) {
        unlink(tmp);
        mw_mutex_unlock(&m->saving);
        return -1;
    }
#endif

    mw_mutex_lock(&m->mu);
    m->saved = cur;
    mw_mutex_unlock(&m->mu);
    mw_mutex_unlock(&m->saving);
    return 0;
}

#include "mw_core.h"

#include <errno.h>
#include <fcntl.h>
#include <pwd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

void mw_memory_open(mw_memory_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
    snprintf(m->path, sizeof(m->path), "%s", path ? path : "");
    pthread_mutex_init(&m->mu, NULL);
    pthread_mutex_init(&m->saving, NULL);

    FILE *f = fopen(m->path, "rb");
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
    pthread_mutex_destroy(&m->mu);
    pthread_mutex_destroy(&m->saving);
}

mw_mem_data_t mw_memory_get(mw_memory_t *m) {
    pthread_mutex_lock(&m->mu);
    mw_mem_data_t d = m->cur;
    pthread_mutex_unlock(&m->mu);
    return d;
}

void mw_memory_set_port(mw_memory_t *m, uint16_t port) {
    pthread_mutex_lock(&m->mu);
    m->cur.port = port;
    pthread_mutex_unlock(&m->mu);
}

void mw_memory_set_theme(mw_memory_t *m, mw_theme_t theme) {
    pthread_mutex_lock(&m->mu);
    m->cur.theme = theme;
    pthread_mutex_unlock(&m->mu);
}

int mw_memory_save(mw_memory_t *m) {
    pthread_mutex_lock(&m->saving);
    pthread_mutex_lock(&m->mu);
    mw_mem_data_t cur = m->cur;
    mw_mem_data_t saved = m->saved;
    pthread_mutex_unlock(&m->mu);

    if (cur.port == saved.port && cur.theme == saved.theme) {
        pthread_mutex_unlock(&m->saving);
        return 0;
    }

    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", m->path);
    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = '\0';
        if (mw_mkdir_p(dir, 0700) != 0) {
            pthread_mutex_unlock(&m->saving);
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

    char tmp[1040];
    snprintf(tmp, sizeof(tmp), "%s.tmp", m->path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        mw_buf_free(&b);
        pthread_mutex_unlock(&m->saving);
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
        pthread_mutex_unlock(&m->saving);
        return -1;
    }
    if (rename(tmp, m->path) != 0) {
        unlink(tmp);
        pthread_mutex_unlock(&m->saving);
        return -1;
    }

    pthread_mutex_lock(&m->mu);
    m->saved = cur;
    pthread_mutex_unlock(&m->mu);
    pthread_mutex_unlock(&m->saving);
    return 0;
}

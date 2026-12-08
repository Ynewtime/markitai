#include "mw_core.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static bool wait_fd(int fd, short events, int64_t deadline) {
    int64_t rem = deadline - now_ms();
    if (rem <= 0) return false;
    struct pollfd pfd = { .fd = fd, .events = events, .revents = 0 };
    int r = poll(&pfd, 1, (int)rem);
    return r > 0 && (pfd.revents & (events | POLLHUP | POLLERR));
}

static bool write_all_timed(int fd, const char *data, size_t len, int64_t deadline) {
    size_t sent = 0;
    while (sent < len) {
        if (!wait_fd(fd, POLLOUT, deadline)) return false;
        int sflags = 0;
#ifdef MSG_NOSIGNAL
        sflags = MSG_NOSIGNAL;
#endif
        ssize_t w = send(fd, data + sent, len - sent, sflags);
        if (w < 0) {
            if (errno == EINTR || errno == EAGAIN) continue;
            return false;
        }
        sent += (size_t)w;
    }
    return true;
}

static bool starts_with_ci(const char *s, const char *prefix) {
    while (*prefix) {
        if (tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return false;
        s++;
        prefix++;
    }
    return true;
}

static bool contains_ci(const char *hay, const char *needle) {
    size_t nlen = strlen(needle);
    if (nlen == 0) return true;
    for (; *hay; hay++) {
        if (starts_with_ci(hay, needle)) return true;
    }
    return false;
}

static bool decode_chunked(const char *src, size_t len, mw_buf_t *out) {
    const size_t max_body = 4 << 20;
    size_t pos = 0;
    while (pos < len) {
        const char *nl = (const char *)memchr(src + pos, '\n', len - pos);
        if (!nl) return false;
        size_t line_len = (size_t)(nl - (src + pos));
        char hex[64];
        size_t hlen = line_len < sizeof(hex) - 1 ? line_len : sizeof(hex) - 1;
        memcpy(hex, src + pos, hlen);
        hex[hlen] = '\0';
        char *semi = strchr(hex, ';');
        if (semi) *semi = '\0';
        char *end = NULL;
        long chunk = strtol(hex, &end, 16);
        if (end == hex || chunk < 0) return false;
        pos = (size_t)(nl - src) + 1;
        if (chunk == 0) return true;
        if ((size_t)chunk > len - pos || out->len + (size_t)chunk > max_body) return false;
        if (!mw_buf_append(out, src + pos, (size_t)chunk)) return false;
        pos += (size_t)chunk;
        if (pos < len && src[pos] == '\r') pos++;
        if (pos < len && src[pos] == '\n') pos++;
    }
    return false;
}

int mw_http_get_json(uint16_t port, const char *path, const char *header_name,
                     const char *header_val, int timeout_ms, mw_buf_t *out_body) {
    if (timeout_ms <= 0) timeout_ms = 2000;
    int64_t deadline = now_ms() + timeout_ms;

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    int rc = connect(fd, (struct sockaddr *)&addr, sizeof(addr));
    if (rc < 0) {
        if (errno != EINPROGRESS) {
            close(fd);
            return -1;
        }
        if (!wait_fd(fd, POLLOUT, deadline)) {
            close(fd);
            return -1;
        }
        int so_err = 0;
        socklen_t slen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            close(fd);
            return -1;
        }
    }

    mw_buf_t req;
    mw_buf_init(&req);
    mw_buf_append_fmt(&req, "GET %s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\n", path, (unsigned)port);
    if (header_name && header_name[0] && header_val) {
        mw_buf_append_fmt(&req, "%s: %s\r\n", header_name, header_val);
    }
    mw_buf_append_str(&req, "Connection: close\r\n\r\n");

    bool sent = write_all_timed(fd, req.data, req.len, deadline);
    mw_buf_free(&req);
    if (!sent) {
        close(fd);
        return -1;
    }

    const size_t max_raw = (4 << 20) + 16384;
    mw_buf_t raw;
    mw_buf_init(&raw);
    char tmp[8192];
    for (;;) {
        if (!wait_fd(fd, POLLIN, deadline)) {
            mw_buf_free(&raw);
            close(fd);
            return -1;
        }
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r > 0) {
            if (raw.len + (size_t)r > max_raw) {
                mw_buf_free(&raw);
                close(fd);
                return -1;
            }
            mw_buf_append(&raw, tmp, (size_t)r);
        } else if (r == 0) {
            break;
        } else if (errno != EINTR && errno != EAGAIN) {
            mw_buf_free(&raw);
            close(fd);
            return -1;
        }
    }
    close(fd);

    if (!raw.data || raw.len == 0) {
        mw_buf_free(&raw);
        return -1;
    }

    const char *hdr_end = strstr(raw.data, "\r\n\r\n");
    if (!hdr_end) {
        mw_buf_free(&raw);
        return -1;
    }
    const char *body_ptr = hdr_end + 4;
    size_t body_len = raw.len - (size_t)(body_ptr - raw.data);

    /* Parse status line: HTTP/1.1 200 OK */
    const char *sp = strchr(raw.data, ' ');
    if (!sp || sp > hdr_end) {
        mw_buf_free(&raw);
        return -1;
    }
    int status_code = atoi(sp + 1);
    if (status_code != 200) {
        mw_buf_free(&raw);
        return -1;
    }

    bool chunked = false;
    long content_len = -1;
    const char *line = strstr(raw.data, "\r\n");
    while (line && line < hdr_end) {
        line += 2;
        if (line >= hdr_end) break;
        const char *next = strstr(line, "\r\n");
        if (!next || next > hdr_end) next = hdr_end;
        size_t llen = (size_t)(next - line);
        char hline[512];
        size_t copy = llen < sizeof(hline) - 1 ? llen : sizeof(hline) - 1;
        memcpy(hline, line, copy);
        hline[copy] = '\0';
        if (starts_with_ci(hline, "content-length:")) {
            content_len = strtol(hline + 15, NULL, 10);
        } else if (starts_with_ci(hline, "transfer-encoding:")) {
            if (contains_ci(hline + 18, "chunked")) chunked = true;
        }
        line = next;
    }

    int result = 0;
    if (chunked) {
        if (!decode_chunked(body_ptr, body_len, out_body)) {
            result = -1;
        }
    } else if (content_len >= 0) {
        if ((size_t)content_len > body_len || (size_t)content_len > (4 << 20)) {
            result = -1;
        } else {
            mw_buf_append(out_body, body_ptr, (size_t)content_len);
        }
    } else {
        mw_buf_append(out_body, body_ptr, body_len);
    }

    mw_buf_free(&raw);
    return result;
}

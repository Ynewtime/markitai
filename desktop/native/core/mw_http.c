#include "mw_core.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#endif

#ifdef _WIN32
typedef SOCKET mw_sock_t;
#define MW_INVALID_SOCK INVALID_SOCKET
#define mw_close_sock(s) closesocket(s)

static int64_t http_now_ms(void) { return mw_now_ms(); }

#define MW_WAIT_READ  1
#define MW_WAIT_WRITE 2

static bool wait_sock(mw_sock_t fd, int events, int64_t deadline) {
    int64_t rem = deadline - http_now_ms();
    if (rem <= 0) return false;
    fd_set rfds, wfds, efds;
    FD_ZERO(&rfds);
    FD_ZERO(&wfds);
    FD_ZERO(&efds);
    if (events & MW_WAIT_READ) FD_SET(fd, &rfds);
    if (events & MW_WAIT_WRITE) FD_SET(fd, &wfds);
    FD_SET(fd, &efds);
    struct timeval tv;
    tv.tv_sec = (long)(rem / 1000);
    tv.tv_usec = (long)((rem % 1000) * 1000);
    int r = select(0, (events & MW_WAIT_READ) ? &rfds : NULL,
                   (events & MW_WAIT_WRITE) ? &wfds : NULL, &efds, &tv);
    return r > 0;
}

static bool write_all_timed(mw_sock_t fd, const char *data, size_t len, int64_t deadline) {
    size_t sent = 0;
    while (sent < len) {
        if (!wait_sock(fd, MW_WAIT_WRITE, deadline)) return false;
        int w = send(fd, data + sent, (int)(len - sent), 0);
        if (w == SOCKET_ERROR) {
            int err = WSAGetLastError();
            if (err == WSAEWOULDBLOCK || err == WSAEINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += (size_t)w;
    }
    return true;
}
#else
typedef int mw_sock_t;
#define MW_INVALID_SOCK (-1)
#define mw_close_sock(s) close(s)
#define MW_WAIT_READ  POLLIN
#define MW_WAIT_WRITE POLLOUT

static int64_t http_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static bool wait_sock(mw_sock_t fd, short events, int64_t deadline) {
    int64_t rem = deadline - http_now_ms();
    if (rem <= 0) return false;
    struct pollfd pfd = { .fd = fd, .events = events, .revents = 0 };
    int r = poll(&pfd, 1, (int)rem);
    return r > 0 && (pfd.revents & (events | POLLHUP | POLLERR));
}

static bool write_all_timed(mw_sock_t fd, const char *data, size_t len, int64_t deadline) {
    size_t sent = 0;
    while (sent < len) {
        if (!wait_sock(fd, MW_WAIT_WRITE, deadline)) return false;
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
#endif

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

static bool http_response_complete(const char *data, size_t len) {
    if (!data || len == 0) return false;
    const char *hdr_end = strstr(data, "\r\n\r\n");
    if (!hdr_end) return false;
    const char *body_ptr = hdr_end + 4;
    size_t body_len = len - (size_t)(body_ptr - data);

    bool chunked = false;
    long content_len = -1;
    const char *line = strstr(data, "\r\n");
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
    if (content_len >= 0) {
        return body_len >= (size_t)content_len;
    }
    if (chunked) {
        mw_buf_t probe;
        mw_buf_init(&probe);
        bool done = decode_chunked(body_ptr, body_len, &probe);
        mw_buf_free(&probe);
        return done;
    }
    return false;
}

int mw_http_get_json(uint16_t port, const char *path, const char *header_name,
                     const char *header_val, int timeout_ms, mw_buf_t *out_body) {
    if (timeout_ms <= 0) timeout_ms = 2000;
    int64_t deadline = http_now_ms() + timeout_ms;

#ifdef _WIN32
    mw_winsock_init();
#endif
    mw_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == MW_INVALID_SOCK) return -1;

#ifdef _WIN32
    u_long nonblock = 1;
    ioctlsocket(fd, FIONBIO, &nonblock);
#else
    int flags = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, flags | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
#endif

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    int rc = connect(fd, (struct sockaddr *)&addr, (int)sizeof(addr));
    if (rc != 0) {
#ifdef _WIN32
        int err = WSAGetLastError();
        if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) {
            mw_close_sock(fd);
            return -1;
        }
#else
        if (errno != EINPROGRESS) {
            mw_close_sock(fd);
            return -1;
        }
#endif
        if (!wait_sock(fd, MW_WAIT_WRITE, deadline)) {
            mw_close_sock(fd);
            return -1;
        }
        int so_err = 0;
#ifdef _WIN32
        int slen = (int)sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, (char *)&so_err, &slen) != 0 || so_err != 0) {
            mw_close_sock(fd);
            return -1;
        }
#else
        socklen_t slen = sizeof(so_err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) != 0 || so_err != 0) {
            mw_close_sock(fd);
            return -1;
        }
#endif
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
        mw_close_sock(fd);
        return -1;
    }

    const size_t max_raw = (4 << 20) + 16384;
    mw_buf_t raw;
    mw_buf_init(&raw);
    char tmp[8192];
    for (;;) {
        if (!wait_sock(fd, MW_WAIT_READ, deadline)) {
            mw_buf_free(&raw);
            mw_close_sock(fd);
            return -1;
        }
#ifdef _WIN32
        int r = recv(fd, tmp, (int)sizeof(tmp), 0);
        if (r > 0) {
            if (raw.len + (size_t)r > max_raw) {
                mw_buf_free(&raw);
                mw_close_sock(fd);
                return -1;
            }
            mw_buf_append(&raw, tmp, (size_t)r);
            if (http_response_complete(raw.data, raw.len)) {
                break;
            }
        } else if (r == 0) {
            break;
        } else {
            int err = WSAGetLastError();
            if (err != WSAEINTR && err != WSAEWOULDBLOCK) {
                mw_buf_free(&raw);
                mw_close_sock(fd);
                return -1;
            }
        }
#else
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r > 0) {
            if (raw.len + (size_t)r > max_raw) {
                mw_buf_free(&raw);
                mw_close_sock(fd);
                return -1;
            }
            mw_buf_append(&raw, tmp, (size_t)r);
            if (http_response_complete(raw.data, raw.len)) {
                break;
            }
        } else if (r == 0) {
            break;
        } else if (errno != EINTR && errno != EAGAIN) {
            mw_buf_free(&raw);
            mw_close_sock(fd);
            return -1;
        }
#endif
    }
    mw_close_sock(fd);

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

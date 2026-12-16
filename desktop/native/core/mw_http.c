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

static uint32_t sha256_rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

void mw_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t block[64];
    uint64_t total_bits = (uint64_t)len * 8u;
    size_t offset = 0;
    bool padded = false;
    bool done = false;

    while (!done) {
        if (offset + 64 <= len) {
            memcpy(block, data + offset, 64);
            offset += 64;
        } else {
            memset(block, 0, sizeof(block));
            size_t rem = len - offset;
            if (!padded) {
                if (rem > 0) memcpy(block, data + offset, rem);
                offset = len;
                block[rem] = 0x80u;
                padded = true;
                if (rem < 56) {
                    for (int i = 0; i < 8; i++) {
                        block[56 + i] = (uint8_t)(total_bits >> (56 - i * 8));
                    }
                    done = true;
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    block[56 + i] = (uint8_t)(total_bits >> (56 - i * 8));
                }
                done = true;
            }
        }

        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[i * 4] << 24) |
                   ((uint32_t)block[i * 4 + 1] << 16) |
                   ((uint32_t)block[i * 4 + 2] << 8) |
                   ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t s1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 4; j++) {
            uint8_t byte = (uint8_t)(h[i] >> (24 - j * 8));
            out_hex[(i * 4 + j) * 2] = hex[byte >> 4];
            out_hex[(i * 4 + j) * 2 + 1] = hex[byte & 0x0fu];
        }
    }
    out_hex[64] = '\0';
}

void mw_ready_proof(const char *token, const char *challenge, char out_hex[65]) {
    mw_buf_t msg;
    mw_buf_init(&msg);
    mw_buf_append_fmt(&msg, "markitai-ready-v1:%s:%s", token ? token : "", challenge ? challenge : "");
    mw_sha256_hex((const uint8_t *)(msg.data ? msg.data : ""), msg.len, out_hex);
    mw_buf_free(&msg);
}

static int http_get_raw(uint16_t port, const char *path, const char *header_name,
                        const char *header_val, int timeout_ms,
                        int *out_status, mw_buf_t *out_raw) {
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
    char tmp[8192];
    for (;;) {
        if (!wait_sock(fd, MW_WAIT_READ, deadline)) {
            mw_close_sock(fd);
            return -1;
        }
#ifdef _WIN32
        int r = recv(fd, tmp, (int)sizeof(tmp), 0);
        if (r > 0) {
            if (out_raw->len + (size_t)r > max_raw) {
                mw_close_sock(fd);
                return -1;
            }
            mw_buf_append(out_raw, tmp, (size_t)r);
            if (http_response_complete(out_raw->data, out_raw->len)) {
                break;
            }
        } else if (r == 0) {
            break;
        } else {
            int err = WSAGetLastError();
            if (err != WSAEINTR && err != WSAEWOULDBLOCK) {
                mw_close_sock(fd);
                return -1;
            }
        }
#else
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r > 0) {
            if (out_raw->len + (size_t)r > max_raw) {
                mw_close_sock(fd);
                return -1;
            }
            mw_buf_append(out_raw, tmp, (size_t)r);
            if (http_response_complete(out_raw->data, out_raw->len)) {
                break;
            }
        } else if (r == 0) {
            break;
        } else if (errno != EINTR && errno != EAGAIN) {
            mw_close_sock(fd);
            return -1;
        }
#endif
    }
    mw_close_sock(fd);

    if (!out_raw->data || out_raw->len == 0) {
        return -1;
    }

    const char *hdr_end = strstr(out_raw->data, "\r\n\r\n");
    if (!hdr_end) {
        return -1;
    }
    const char *sp = strchr(out_raw->data, ' ');
    if (!sp || sp > hdr_end) {
        return -1;
    }
    if (out_status) *out_status = atoi(sp + 1);
    return 0;
}

int mw_http_get_header(uint16_t port, const char *path, const char *req_header_name,
                       const char *req_header_val, const char *resp_header_name,
                       int timeout_ms, int *out_status, char *out_val, size_t out_cap) {
    if (out_val && out_cap > 0) out_val[0] = '\0';
    if (out_status) *out_status = 0;

    mw_buf_t raw;
    mw_buf_init(&raw);
    int status_code = 0;
    if (http_get_raw(port, path, req_header_name, req_header_val, timeout_ms, &status_code, &raw) != 0) {
        mw_buf_free(&raw);
        return -1;
    }
    if (out_status) *out_status = status_code;

    const char *hdr_end = strstr(raw.data, "\r\n\r\n");
    if (hdr_end && resp_header_name && resp_header_name[0] && out_val && out_cap > 0) {
        size_t name_len = strlen(resp_header_name);
        const char *line = strstr(raw.data, "\r\n");
        while (line && line < hdr_end) {
            line += 2;
            if (line >= hdr_end) break;
            const char *next = strstr(line, "\r\n");
            if (!next || next > hdr_end) next = hdr_end;
            size_t llen = (size_t)(next - line);
            if (llen > name_len && line[name_len] == ':' && starts_with_ci(line, resp_header_name)) {
                const char *v = line + name_len + 1;
                while (v < next && (*v == ' ' || *v == '\t')) v++;
                const char *vend = next;
                while (vend > v && (vend[-1] == ' ' || vend[-1] == '\t')) vend--;
                size_t vlen = (size_t)(vend - v);
                if (vlen >= out_cap) vlen = out_cap - 1;
                memcpy(out_val, v, vlen);
                out_val[vlen] = '\0';
                break;
            }
            line = next;
        }
    }

    mw_buf_free(&raw);
    return 0;
}

int mw_http_get_json(uint16_t port, const char *path, const char *header_name,
                     const char *header_val, int timeout_ms, mw_buf_t *out_body) {
    mw_buf_t raw;
    mw_buf_init(&raw);
    int status_code = 0;
    if (http_get_raw(port, path, header_name, header_val, timeout_ms, &status_code, &raw) != 0) {
        mw_buf_free(&raw);
        return -1;
    }
    if (status_code != 200) {
        mw_buf_free(&raw);
        return -1;
    }

    const char *hdr_end = strstr(raw.data, "\r\n\r\n");
    const char *body_ptr = hdr_end + 4;
    size_t body_len = raw.len - (size_t)(body_ptr - raw.data);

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

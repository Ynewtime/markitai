#ifdef MARKITAI_E2E

#include "mw_windows.h"

#include <afunix.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Implements the newline-delimited JSON RPCs over MYGO_AUTOMATION AF_UNIX socket
 * used by scripts/desktop_web_e2e.py: windows, eval, idle, capture.
 */

struct mw_win_e2e {
    char socket_path[256];
    mw_win_app_t *app;
    SOCKET srv_fd;
    HANDLE accept_thread;
    mw_atomic_int_t stop_flag;
    bool running;
};

static const char *skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static char *json_get_string_alloc(const char *json, const char *key) {
    if (!json || !key) return NULL;
    char needle[128];
    snprintf(needle, sizeof(needle), "\"%s\"", key);
    const char *p = json;
    while ((p = strstr(p, needle)) != NULL) {
        p += strlen(needle);
        p = skip_ws(p);
        if (*p != ':') continue;
        p = skip_ws(p + 1);
        if (*p != '"') return NULL;
        p++;
        mw_buf_t b;
        mw_buf_init(&b);
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                p++;
                switch (*p) {
                    case '"': mw_buf_append_char(&b, '"'); break;
                    case '\\': mw_buf_append_char(&b, '\\'); break;
                    case '/': mw_buf_append_char(&b, '/'); break;
                    case 'b': mw_buf_append_char(&b, '\b'); break;
                    case 'f': mw_buf_append_char(&b, '\f'); break;
                    case 'n': mw_buf_append_char(&b, '\n'); break;
                    case 'r': mw_buf_append_char(&b, '\r'); break;
                    case 't': mw_buf_append_char(&b, '\t'); break;
                    case 'u': {
                        unsigned int cp = 0;
                        if (sscanf(p + 1, "%4x", &cp) == 1) {
                            if (cp < 0x80) {
                                mw_buf_append_char(&b, (char)cp);
                            } else if (cp < 0x800) {
                                mw_buf_append_char(&b, (char)(0xC0 | (cp >> 6)));
                                mw_buf_append_char(&b, (char)(0x80 | (cp & 0x3F)));
                            } else {
                                mw_buf_append_char(&b, (char)(0xE0 | (cp >> 12)));
                                mw_buf_append_char(&b, (char)(0x80 | ((cp >> 6) & 0x3F)));
                                mw_buf_append_char(&b, (char)(0x80 | (cp & 0x3F)));
                            }
                            p += 4;
                        }
                        break;
                    }
                    default: mw_buf_append_char(&b, *p); break;
                }
                p++;
            } else {
                mw_buf_append_char(&b, *p++);
            }
        }
        return mw_buf_detach(&b);
    }
    return NULL;
}

/* Extract the raw JSON value token starting at p (string, object, array, number, bool, null). */
static char *extract_json_value_raw(const char *p) {
    p = skip_ws(p);
    if (!p || !*p) return NULL;
    const char *start = p;
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        if (*p == '"') p++;
    } else if (*p == '{' || *p == '[') {
        int depth = 0;
        bool in_str = false;
        while (*p) {
            if (in_str) {
                if (*p == '\\' && p[1]) { p += 2; continue; }
                if (*p == '"') in_str = false;
            } else {
                if (*p == '"') in_str = true;
                else if (*p == '{' || *p == '[') depth++;
                else if (*p == '}' || *p == ']') {
                    depth--;
                    if (depth == 0) { p++; break; }
                }
            }
            p++;
        }
    } else {
        while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
            p++;
        }
    }
    size_t len = (size_t)(p - start);
    if (len == 0) return NULL;
    char *out = (char *)malloc(len + 1);
    if (!out) return NULL;
    memcpy(out, start, len);
    out[len] = '\0';
    return out;
}

/* Find top-level key inside a JSON object starting at obj ('{'). */
static const char *json_object_find_key(const char *obj, const char *key) {
    const char *p = skip_ws(obj);
    if (!p || *p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    while (*p) {
        p = skip_ws(p);
        if (*p == '}') return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;
        const char *ks = p + 1;
        p++;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else p++;
        }
        size_t len = (size_t)(p - ks);
        if (*p == '"') p++;
        p = skip_ws(p);
        if (*p != ':') return NULL;
        p = skip_ws(p + 1);
        if (len == klen && memcmp(ks, key, klen) == 0) {
            return p;
        }
        /* Skip this value */
        char *skip = extract_json_value_raw(p);
        if (!skip) return NULL;
        p += strlen(skip);
        free(skip);
    }
    return NULL;
}

static void send_line(SOCKET fd, const char *data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int w = send(fd, data + sent, (int)(len - sent), 0);
        if (w <= 0) break;
        sent += (size_t)w;
    }
}

/* ---- Ref-counted RPC wait box ---- */

typedef struct {
    mw_mutex_t mu;
    mw_cond_t cv;
    bool done;
    mw_win_app_t *app;
    char *script;
    char *result_json;
    char *err_msg;
    mw_atomic_int_t refs;
} rpc_box_t;

static rpc_box_t *rpc_box_new(mw_win_app_t *app) {
    rpc_box_t *b = (rpc_box_t *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    mw_mutex_init(&b->mu);
    mw_cond_init(&b->cv);
    b->app = app;
    mw_atomic_init(&b->refs, 2); /* caller + main-thread callback */
    return b;
}

static void rpc_box_finish(rpc_box_t *b) {
    mw_mutex_lock(&b->mu);
    b->done = true;
    mw_cond_signal(&b->cv);
    mw_mutex_unlock(&b->mu);
}

static bool rpc_box_wait(rpc_box_t *b, int timeout_ms) {
    int64_t deadline = mw_now_ms() + timeout_ms;
    mw_mutex_lock(&b->mu);
    while (!b->done) {
        int64_t rem = deadline - mw_now_ms();
        if (rem <= 0) {
            mw_mutex_unlock(&b->mu);
            return false;
        }
        if (!mw_cond_timedwait_ms(&b->cv, &b->mu, (int)rem)) {
            if (!b->done) {
                mw_mutex_unlock(&b->mu);
                return false;
            }
        }
    }
    mw_mutex_unlock(&b->mu);
    return true;
}

static void rpc_box_release(rpc_box_t *b) {
    if (b && mw_atomic_fetch_sub(&b->refs, 1) == 1) {
        mw_mutex_destroy(&b->mu);
        mw_cond_destroy(&b->cv);
        free(b->script);
        free(b->result_json);
        free(b->err_msg);
        free(b);
    }
}

/* ---- Main-thread RPC implementations ---- */

static void task_windows(mw_win_app_t *app, void *ctx) {
    rpc_box_t *b = (rpc_box_t *)ctx;
    char title[512], url[1024];
    mw_buf_t out;
    mw_buf_init(&out);
    if (mw_win_app_info(app, title, sizeof(title), url, sizeof(url))) {
        mw_buf_append_str(&out, "{\"windows\":[{\"id\":1,\"title\":");
        mw_buf_append_json_escaped(&out, title);
        mw_buf_append_str(&out, ",\"url\":");
        mw_buf_append_json_escaped(&out, url);
        mw_buf_append_str(&out, "}]}");
    } else {
        mw_buf_append_str(&out, "{\"windows\":[]}");
    }
    b->result_json = mw_buf_detach(&out);
    rpc_box_finish(b);
    rpc_box_release(b);
}

static void on_eval_cdp_done(bool ok, const char *result_json, const char *err, void *ctx) {
    rpc_box_t *b = (rpc_box_t *)ctx;
    if (!ok || !result_json) {
        b->err_msg = strdup(err ? err : "eval failed");
    } else {
        const char *exc = json_object_find_key(result_json, "exceptionDetails");
        if (exc) {
            char msg[512] = {0};
            if (!mw_json_get_string(exc, "description", msg, sizeof(msg))) {
                (void)mw_json_get_string(exc, "text", msg, sizeof(msg));
            }
            b->err_msg = strdup(msg[0] ? msg : "JS exception");
        } else {
            const char *res_obj = json_object_find_key(result_json, "result");
            const char *val_ptr = res_obj ? json_object_find_key(res_obj, "value") : NULL;
            char *raw_val = val_ptr ? extract_json_value_raw(val_ptr) : NULL;
            mw_buf_t out;
            mw_buf_init(&out);
            mw_buf_append_str(&out, "{\"value\":");
            mw_buf_append_str(&out, raw_val ? raw_val : "null");
            mw_buf_append_char(&out, '}');
            free(raw_val);
            b->result_json = mw_buf_detach(&out);
        }
    }
    rpc_box_finish(b);
    rpc_box_release(b);
}

static void task_eval(mw_win_app_t *app, void *ctx) {
    rpc_box_t *b = (rpc_box_t *)ctx;
    mw_buf_t expr;
    mw_buf_init(&expr);
    mw_buf_append_str(&expr, "(async () => {\n");
    mw_buf_append_str(&expr, b->script ? b->script : "");
    mw_buf_append_str(&expr, "\n})()");

    mw_buf_t params;
    mw_buf_init(&params);
    mw_buf_append_str(&params, "{\"expression\":");
    mw_buf_append_json_escaped(&params, expr.data ? expr.data : "");
    mw_buf_append_str(&params, ",\"awaitPromise\":true,\"returnByValue\":true,\"userGesture\":true}");
    mw_buf_free(&expr);

    bool started = mw_win_app_devtools(app, "Runtime.evaluate", params.data ? params.data : "{}",
                                       on_eval_cdp_done, b);
    mw_buf_free(&params);
    if (!started) {
        b->err_msg = strdup("no webview");
        rpc_box_finish(b);
        rpc_box_release(b);
    }
}

static void on_capture_png_done(bool ok, const unsigned char *png, size_t len, const char *err, void *ctx) {
    rpc_box_t *b = (rpc_box_t *)ctx;
    if (!ok || !png || len == 0) {
        b->err_msg = strdup(err ? err : "capture failed");
    } else {
        char *b64 = mw_base64_encode(png, len);
        if (b64) {
            mw_buf_t out;
            mw_buf_init(&out);
            mw_buf_append_str(&out, "{\"png\":\"");
            mw_buf_append_str(&out, b64);
            mw_buf_append_str(&out, "\"}");
            free(b64);
            b->result_json = mw_buf_detach(&out);
        } else {
            b->err_msg = strdup("base64 encode failed");
        }
    }
    rpc_box_finish(b);
    rpc_box_release(b);
}

static void task_capture(mw_win_app_t *app, void *ctx) {
    rpc_box_t *b = (rpc_box_t *)ctx;
    if (!mw_win_app_capture_png(app, on_capture_png_done, b)) {
        b->err_msg = strdup("no webview");
        rpc_box_finish(b);
        rpc_box_release(b);
    }
}

/* ---- Request Dispatcher ---- */

static void handle_request(mw_win_e2e_t *srv, SOCKET cfd, const char *line) {
    int req_id = 0;
    (void)mw_json_get_int(line, "id", &req_id);
    char method[64];
    method[0] = '\0';
    (void)mw_json_get_string(line, "method", method, sizeof(method));

    mw_buf_t resp;
    mw_buf_init(&resp);

    if (strcmp(method, "windows") == 0) {
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            if (!mw_win_app_post_e2e(srv->app, task_windows, b)) {
                rpc_box_release(b);
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"app closed\"}\n", req_id);
            } else if (rpc_box_wait(b, 8000) && b->result_json) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n", req_id, b->result_json);
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"windows timed out\"}\n", req_id);
            }
            rpc_box_release(b);
        }
    } else if (strcmp(method, "eval") == 0) {
        char *script = json_get_string_alloc(line, "script");
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            b->script = script ? script : strdup("");
            if (!mw_win_app_post_e2e(srv->app, task_eval, b)) {
                rpc_box_release(b);
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"app closed\"}\n", req_id);
            } else if (!rpc_box_wait(b, 15000)) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"eval timed out\"}\n", req_id);
            } else if (b->err_msg) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":", req_id);
                mw_buf_append_json_escaped(&resp, b->err_msg);
                mw_buf_append_str(&resp, "}\n");
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n",
                                  req_id, b->result_json ? b->result_json : "{\"value\":null}");
            }
            rpc_box_release(b);
        } else {
            free(script);
        }
    } else if (strcmp(method, "idle") == 0) {
        int timeout_ms = 10000;
        (void)mw_json_get_int(line, "timeout", &timeout_ms);
        if (timeout_ms <= 0) timeout_ms = 10000;
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            b->script = strdup("await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); return true;");
            if (!mw_win_app_post_e2e(srv->app, task_eval, b)) {
                rpc_box_release(b);
            } else {
                (void)rpc_box_wait(b, timeout_ms);
            }
            mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":{\"ok\":true}}\n", req_id);
            rpc_box_release(b);
        }
    } else if (strcmp(method, "capture") == 0) {
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            if (!mw_win_app_post_e2e(srv->app, task_capture, b)) {
                rpc_box_release(b);
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"app closed\"}\n", req_id);
            } else if (!rpc_box_wait(b, 20000)) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"capture timed out\"}\n", req_id);
            } else if (b->err_msg || !b->result_json) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":", req_id);
                mw_buf_append_json_escaped(&resp, b->err_msg ? b->err_msg : "capture failed");
                mw_buf_append_str(&resp, "}\n");
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n", req_id, b->result_json);
            }
            rpc_box_release(b);
        }
    } else {
        mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"unknown method\"}\n", req_id);
    }

    if (resp.data && resp.len > 0) {
        send_line(cfd, resp.data, resp.len);
    }
    mw_buf_free(&resp);
}

typedef struct {
    mw_win_e2e_t *srv;
    SOCKET cfd;
} client_arg_t;

static unsigned __stdcall client_thread_win(void *arg) {
    client_arg_t *ca = (client_arg_t *)arg;
    mw_win_e2e_t *srv = ca->srv;
    SOCKET cfd = ca->cfd;
    free(ca);

    mw_buf_t buf;
    mw_buf_init(&buf);
    char tmp[4096];
    for (;;) {
        int n = recv(cfd, tmp, (int)sizeof(tmp), 0);
        if (n <= 0) break;
        mw_buf_append(&buf, tmp, (size_t)n);
        for (;;) {
            if (!buf.data) break;
            char *nl = strchr(buf.data, '\n');
            if (!nl) break;
            size_t line_len = (size_t)(nl - buf.data);
            char *line = (char *)malloc(line_len + 1);
            if (line) {
                memcpy(line, buf.data, line_len);
                line[line_len] = '\0';
                handle_request(srv, cfd, line);
                free(line);
            }
            size_t rest = buf.len - (line_len + 1);
            if (rest > 0) memmove(buf.data, nl + 1, rest);
            buf.len = rest;
            buf.data[buf.len] = '\0';
        }
    }
    mw_buf_free(&buf);
    closesocket(cfd);
    return 0;
}

static unsigned __stdcall accept_thread_win(void *arg) {
    mw_win_e2e_t *srv = (mw_win_e2e_t *)arg;
    while (!mw_atomic_load(&srv->stop_flag)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv->srv_fd, &rfds);
        struct timeval tv = { 0, 50000 }; /* 50 ms */
        int r = select(0, &rfds, NULL, NULL, &tv);
        if (r <= 0) continue;
        SOCKET cfd = accept(srv->srv_fd, NULL, NULL);
        if (cfd == INVALID_SOCKET) continue;
        u_long blocking = 0;
        ioctlsocket(cfd, FIONBIO, &blocking);
        client_arg_t *ca = (client_arg_t *)malloc(sizeof(*ca));
        if (ca) {
            ca->srv = srv;
            ca->cfd = cfd;
            uintptr_t th = _beginthreadex(NULL, 0, client_thread_win, ca, 0, NULL);
            if (th != 0) {
                CloseHandle((HANDLE)th);
            } else {
                closesocket(cfd);
                free(ca);
            }
        } else {
            closesocket(cfd);
        }
    }
    return 0;
}

mw_win_e2e_t *mw_win_e2e_start(const char *socket_path, mw_win_app_t *app) {
    if (!socket_path || strlen(socket_path) >= sizeof(((SOCKADDR_UN *)0)->sun_path)) {
        return NULL;
    }
    mw_winsock_init();
    wchar_t *ws = mw_utf8_to_wide(socket_path);
    if (ws) {
        DeleteFileW(ws);
        free(ws);
    }

    SOCKET fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return NULL;
    SOCKADDR_UN addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1);
    if (bind(fd, (struct sockaddr *)&addr, (int)sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        closesocket(fd);
        return NULL;
    }
    u_long nonblock = 1;
    ioctlsocket(fd, FIONBIO, &nonblock);

    mw_win_e2e_t *srv = (mw_win_e2e_t *)calloc(1, sizeof(*srv));
    if (!srv) {
        closesocket(fd);
        return NULL;
    }
    snprintf(srv->socket_path, sizeof(srv->socket_path), "%s", socket_path);
    srv->app = app;
    srv->srv_fd = fd;
    mw_atomic_init(&srv->stop_flag, 0);

    uintptr_t th = _beginthreadex(NULL, 0, accept_thread_win, srv, 0, NULL);
    if (th == 0) {
        closesocket(fd);
        free(srv);
        return NULL;
    }
    srv->accept_thread = (HANDLE)th;
    srv->running = true;
    return srv;
}

void mw_win_e2e_stop(mw_win_e2e_t *srv) {
    if (!srv) return;
    mw_atomic_store(&srv->stop_flag, 1);
    if (srv->running && srv->accept_thread) {
        WaitForSingleObject(srv->accept_thread, 2000);
        CloseHandle(srv->accept_thread);
        srv->accept_thread = NULL;
        srv->running = false;
    }
    if (srv->srv_fd != INVALID_SOCKET) {
        closesocket(srv->srv_fd);
        srv->srv_fd = INVALID_SOCKET;
    }
    wchar_t *ws = mw_utf8_to_wide(srv->socket_path);
    if (ws) {
        DeleteFileW(ws);
        free(ws);
    }
    free(srv);
}

#endif /* MARKITAI_E2E */

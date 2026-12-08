#ifdef MARKITAI_E2E

#include "mw_linux.h"
#include "mw_gtk_dyn.h"

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

/* Implements the exact newline-delimited JSON RPCs over MYGO_AUTOMATION Unix socket
 * used by scripts/desktop_web_e2e.py: windows, eval, idle, capture, menu.
 */

struct mw_linux_e2e {
    char socket_path[256];
    mw_linux_app_t *app;
    int srv_fd;
    int wake_pipe[2];
    pthread_t accept_thread;
    bool running;
};

/* ---- JSON helpers for arbitrary-length script strings ---- */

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

static void send_line(int fd, const char *data, size_t len) {
    size_t sent = 0;
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags = MSG_NOSIGNAL;
#endif
    while (sent < len) {
        ssize_t w = send(fd, data + sent, len - sent, flags);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        sent += (size_t)w;
    }
}

/* ---- Main-thread synchronization helper ---- */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool done;
    mw_linux_app_t *app;
    char *script;
    char *result_json;
    char *err_msg;
} rpc_wait_t;

static void rpc_wait_init(rpc_wait_t *w, mw_linux_app_t *app) {
    memset(w, 0, sizeof(*w));
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->cv, NULL);
    w->app = app;
}

static void rpc_wait_finish(rpc_wait_t *w) {
    pthread_mutex_lock(&w->mu);
    w->done = true;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
}

static bool rpc_wait_timed(rpc_wait_t *w, int timeout_ms) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&w->mu);
    while (!w->done) {
        if (pthread_cond_timedwait(&w->cv, &w->mu, &ts) == ETIMEDOUT) {
            pthread_mutex_unlock(&w->mu);
            return false;
        }
    }
    pthread_mutex_unlock(&w->mu);
    return true;
}

static void rpc_wait_destroy(rpc_wait_t *w) {
    pthread_mutex_destroy(&w->mu);
    pthread_cond_destroy(&w->cv);
    free(w->script);
    free(w->result_json);
    free(w->err_msg);
}

/* Ref-counted wrapper so if a caller times out, the main-thread callback does not UAF. */
typedef struct {
    rpc_wait_t w;
    _Atomic int refs;
} rpc_box_t;

static rpc_box_t *rpc_box_new(mw_linux_app_t *app) {
    rpc_box_t *b = (rpc_box_t *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    rpc_wait_init(&b->w, app);
    atomic_init(&b->refs, 2); /* caller + main-thread callback */
    return b;
}

static void rpc_box_release(rpc_box_t *b) {
    if (b && atomic_fetch_sub(&b->refs, 1) == 1) {
        rpc_wait_destroy(&b->w);
        free(b);
    }
}

/* ---- RPC: windows ---- */

static gboolean idle_windows(gpointer data) {
    rpc_box_t *b = (rpc_box_t *)data;
    gpointer win = mw_linux_app_window(b->w.app);
    gpointer wv = mw_linux_app_webview(b->w.app);
    mw_buf_t out;
    mw_buf_init(&out);
    if (win && wv) {
        const gchar *title = g_gtk.gtk_window_get_title(win);
        const gchar *uri = g_gtk.webkit_web_view_get_uri(wv);
        mw_buf_append_str(&out, "{\"windows\":[{\"id\":1,\"title\":");
        mw_buf_append_json_escaped(&out, title ? title : "");
        mw_buf_append_str(&out, ",\"url\":");
        mw_buf_append_json_escaped(&out, uri ? uri : "");
        mw_buf_append_str(&out, "}]}");
    } else {
        mw_buf_append_str(&out, "{\"windows\":[]}");
    }
    b->w.result_json = mw_buf_detach(&out);
    rpc_wait_finish(&b->w);
    rpc_box_release(b);
    return 0;
}

/* ---- RPC: eval & idle ---- */

static void on_eval_async_done(gpointer src, gpointer res, gpointer user_data) {
    rpc_box_t *b = (rpc_box_t *)user_data;
    GError *err = NULL;
    gpointer jsc_val = g_gtk.webkit_web_view_call_async_javascript_function_finish(src, res, &err);
    if (err) {
        b->w.err_msg = strdup(err->message ? err->message : "eval error");
        g_gtk.g_error_free(err);
    } else if (!jsc_val || g_gtk.jsc_value_is_null(jsc_val) || g_gtk.jsc_value_is_undefined(jsc_val)) {
        b->w.result_json = strdup("{\"value\":null}");
    } else {
        gchar *json_val = g_gtk.jsc_value_to_json(jsc_val, 0);
        mw_buf_t out;
        mw_buf_init(&out);
        mw_buf_append_str(&out, "{\"value\":");
        mw_buf_append_str(&out, (json_val && json_val[0]) ? json_val : "null");
        mw_buf_append_char(&out, '}');
        if (json_val) g_gtk.g_free(json_val);
        b->w.result_json = mw_buf_detach(&out);
    }
    if (jsc_val) g_gtk.g_object_unref(jsc_val);
    rpc_wait_finish(&b->w);
    rpc_box_release(b);
}

static void on_eval_fallback_done(gpointer src, gpointer res, gpointer user_data) {
    rpc_box_t *b = (rpc_box_t *)user_data;
    GError *err = NULL;
    gpointer jr = g_gtk.webkit_web_view_run_javascript_finish(src, res, &err);
    if (err) {
        b->w.err_msg = strdup(err->message ? err->message : "eval error");
        g_gtk.g_error_free(err);
    } else if (!jr) {
        b->w.result_json = strdup("{\"value\":null}");
    } else {
        gpointer jsc_val = g_gtk.webkit_javascript_result_get_js_value(jr);
        if (!jsc_val || g_gtk.jsc_value_is_null(jsc_val) || g_gtk.jsc_value_is_undefined(jsc_val)) {
            b->w.result_json = strdup("{\"value\":null}");
        } else {
            gchar *json_val = g_gtk.jsc_value_to_json(jsc_val, 0);
            mw_buf_t out;
            mw_buf_init(&out);
            mw_buf_append_str(&out, "{\"value\":");
            mw_buf_append_str(&out, (json_val && json_val[0]) ? json_val : "null");
            mw_buf_append_char(&out, '}');
            if (json_val) g_gtk.g_free(json_val);
            b->w.result_json = mw_buf_detach(&out);
        }
        g_gtk.webkit_javascript_result_unref(jr);
    }
    rpc_wait_finish(&b->w);
    rpc_box_release(b);
}

static gboolean idle_eval(gpointer data) {
    rpc_box_t *b = (rpc_box_t *)data;
    gpointer wv = mw_linux_app_webview(b->w.app);
    if (!wv) {
        b->w.err_msg = strdup("no webview");
        rpc_wait_finish(&b->w);
        rpc_box_release(b);
        return 0;
    }
    if (g_gtk.webkit_web_view_call_async_javascript_function &&
        g_gtk.webkit_web_view_call_async_javascript_function_finish) {
        g_gtk.webkit_web_view_call_async_javascript_function(
            wv, b->w.script ? b->w.script : "", -1, NULL, NULL, NULL, NULL, on_eval_async_done, b);
    } else {
        mw_buf_t wrapped;
        mw_buf_init(&wrapped);
        mw_buf_append_str(&wrapped, "(() => { ");
        mw_buf_append_str(&wrapped, b->w.script ? b->w.script : "");
        mw_buf_append_str(&wrapped, " })()");
        g_gtk.webkit_web_view_run_javascript(wv, wrapped.data, NULL, on_eval_fallback_done, b);
        mw_buf_free(&wrapped);
    }
    return 0;
}

/* ---- RPC: capture ---- */

static int cairo_buf_write(void *closure, const unsigned char *data, unsigned int length) {
    mw_buf_t *buf = (mw_buf_t *)closure;
    return mw_buf_append(buf, (const char *)data, length) ? 0 : 11; /* CAIRO_STATUS_SUCCESS / WRITE_ERROR */
}

static void on_snapshot_done(gpointer src, gpointer res, gpointer user_data) {
    rpc_box_t *b = (rpc_box_t *)user_data;
    GError *err = NULL;
    gpointer surf = g_gtk.webkit_web_view_get_snapshot_finish(src, res, &err);
    if (err || !surf) {
        b->w.err_msg = strdup((err && err->message) ? err->message : "capture failed");
        if (err) g_gtk.g_error_free(err);
    } else if (!g_gtk.cairo_surface_write_to_png_stream || !g_gtk.cairo_surface_destroy) {
        b->w.err_msg = strdup("libcairo PNG encoder unavailable");
    } else {
        mw_buf_t png;
        mw_buf_init(&png);
        int st = g_gtk.cairo_surface_write_to_png_stream(surf, cairo_buf_write, &png);
        g_gtk.cairo_surface_destroy(surf);
        if (st == 0 && png.len > 0) {
            gchar *b64 = g_gtk.g_base64_encode((const unsigned char *)png.data, png.len);
            if (b64) {
                mw_buf_t out;
                mw_buf_init(&out);
                mw_buf_append_str(&out, "{\"png\":\"");
                mw_buf_append_str(&out, b64);
                mw_buf_append_str(&out, "\"}");
                g_gtk.g_free(b64);
                b->w.result_json = mw_buf_detach(&out);
            } else {
                b->w.err_msg = strdup("base64 encode failed");
            }
        } else {
            b->w.err_msg = strdup("png encode failed");
        }
        mw_buf_free(&png);
    }
    rpc_wait_finish(&b->w);
    rpc_box_release(b);
}

static gboolean idle_capture(gpointer data) {
    rpc_box_t *b = (rpc_box_t *)data;
    gpointer wv = mw_linux_app_webview(b->w.app);
    if (!wv) {
        b->w.err_msg = strdup("no webview");
        rpc_wait_finish(&b->w);
        rpc_box_release(b);
        return 0;
    }
    g_gtk.webkit_web_view_get_snapshot(wv, MW_WEBKIT_SNAPSHOT_REGION_VISIBLE, MW_WEBKIT_SNAPSHOT_OPTIONS_NONE,
                                       NULL, on_snapshot_done, b);
    return 0;
}

/* ---- Request dispatcher ---- */

static void handle_request(mw_linux_e2e_t *srv, int cfd, const char *line) {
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
            g_gtk.g_idle_add(idle_windows, b);
            if (rpc_wait_timed(&b->w, 8000) && b->w.result_json) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n", req_id, b->w.result_json);
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"windows timed out\"}\n", req_id);
            }
            rpc_box_release(b);
        }
    } else if (strcmp(method, "eval") == 0) {
        char *script = json_get_string_alloc(line, "script");
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            b->w.script = script ? script : strdup("");
            g_gtk.g_idle_add(idle_eval, b);
            if (!rpc_wait_timed(&b->w, 12000)) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"eval timed out\"}\n", req_id);
            } else if (b->w.err_msg) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":", req_id);
                mw_buf_append_json_escaped(&resp, b->w.err_msg);
                mw_buf_append_str(&resp, "}\n");
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n",
                                  req_id, b->w.result_json ? b->w.result_json : "{\"value\":null}");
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
            b->w.script = strdup("await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); return true;");
            g_gtk.g_idle_add(idle_eval, b);
            (void)rpc_wait_timed(&b->w, timeout_ms);
            mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":{\"ok\":true}}\n", req_id);
            rpc_box_release(b);
        }
    } else if (strcmp(method, "capture") == 0) {
        rpc_box_t *b = rpc_box_new(srv->app);
        if (b) {
            g_gtk.g_idle_add(idle_capture, b);
            if (!rpc_wait_timed(&b->w, 20000)) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":\"capture timed out\"}\n", req_id);
            } else if (b->w.err_msg || !b->w.result_json) {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"error\":", req_id);
                mw_buf_append_json_escaped(&resp, b->w.err_msg ? b->w.err_msg : "capture failed");
                mw_buf_append_str(&resp, "}\n");
            } else {
                mw_buf_append_fmt(&resp, "{\"id\":%d,\"result\":%s}\n", req_id, b->w.result_json);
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
    mw_linux_e2e_t *srv;
    int cfd;
} client_arg_t;

static void *client_thread(void *arg) {
    client_arg_t *ca = (client_arg_t *)arg;
    mw_linux_e2e_t *srv = ca->srv;
    int cfd = ca->cfd;
    free(ca);

    mw_buf_t buf;
    mw_buf_init(&buf);
    char tmp[4096];
    for (;;) {
        ssize_t n = recv(cfd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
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
    close(cfd);
    return NULL;
}

static void *accept_thread(void *arg) {
    mw_linux_e2e_t *srv = (mw_linux_e2e_t *)arg;
    for (;;) {
        struct pollfd fds[2] = {
            { .fd = srv->wake_pipe[0], .events = POLLIN, .revents = 0 },
            { .fd = srv->srv_fd, .events = POLLIN, .revents = 0 },
        };
        if (poll(fds, 2, -1) <= 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (fds[0].revents & (POLLIN | POLLHUP)) break;
        if (fds[1].revents & POLLIN) {
            int cfd = accept(srv->srv_fd, NULL, NULL);
            if (cfd >= 0) {
                fcntl(cfd, F_SETFD, FD_CLOEXEC);
                client_arg_t *ca = (client_arg_t *)malloc(sizeof(*ca));
                if (ca) {
                    ca->srv = srv;
                    ca->cfd = cfd;
                    pthread_attr_t attr;
                    pthread_attr_init(&attr);
                    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                    pthread_t th;
                    if (pthread_create(&th, &attr, client_thread, ca) != 0) {
                        close(cfd);
                        free(ca);
                    }
                    pthread_attr_destroy(&attr);
                } else {
                    close(cfd);
                }
            }
        }
    }
    return NULL;
}

mw_linux_e2e_t *mw_linux_e2e_start(const char *socket_path, mw_linux_app_t *app) {
    if (!socket_path || strlen(socket_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) {
        return NULL;
    }
    unlink(socket_path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    fcntl(fd, F_SETFD, FD_CLOEXEC);

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, socket_path, strlen(socket_path) + 1);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return NULL;
    }

    mw_linux_e2e_t *srv = (mw_linux_e2e_t *)calloc(1, sizeof(*srv));
    if (!srv) {
        close(fd);
        return NULL;
    }
    snprintf(srv->socket_path, sizeof(srv->socket_path), "%s", socket_path);
    srv->app = app;
    srv->srv_fd = fd;
    srv->wake_pipe[0] = -1;
    srv->wake_pipe[1] = -1;
    if (pipe(srv->wake_pipe) != 0) {
        mw_linux_e2e_stop(srv);
        return NULL;
    }
    fcntl(srv->wake_pipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(srv->wake_pipe[1], F_SETFD, FD_CLOEXEC);

    srv->running = true;
    if (pthread_create(&srv->accept_thread, NULL, accept_thread, srv) != 0) {
        srv->running = false;
        mw_linux_e2e_stop(srv);
        return NULL;
    }
    return srv;
}

void mw_linux_e2e_stop(mw_linux_e2e_t *srv) {
    if (!srv) return;
    if (srv->wake_pipe[1] >= 0) {
        char b = 1;
        if (write(srv->wake_pipe[1], &b, 1) < 0) {}
    }
    if (srv->running) {
        pthread_join(srv->accept_thread, NULL);
        srv->running = false;
    }
    if (srv->wake_pipe[0] >= 0) close(srv->wake_pipe[0]);
    if (srv->wake_pipe[1] >= 0) close(srv->wake_pipe[1]);
    if (srv->srv_fd >= 0) {
        close(srv->srv_fd);
        unlink(srv->socket_path);
    }
    free(srv);
}

#endif /* MARKITAI_E2E */

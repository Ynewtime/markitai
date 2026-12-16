#include "mw_core.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Dynamic buffer helpers ---- */

void mw_buf_init(mw_buf_t *b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

void mw_buf_free(mw_buf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

bool mw_buf_reserve(mw_buf_t *b, size_t extra) {
    size_t need = b->len + extra + 1;
    if (need <= b->cap) {
        return true;
    }
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < need) {
        ncap *= 2;
    }
    char *p = (char *)realloc(b->data, ncap);
    if (!p) {
        return false;
    }
    b->data = p;
    b->cap = ncap;
    b->data[b->len] = '\0';
    return true;
}

bool mw_buf_append(mw_buf_t *b, const char *s, size_t n) {
    if (!mw_buf_reserve(b, n)) {
        return false;
    }
    if (n > 0) {
        memcpy(b->data + b->len, s, n);
        b->len += n;
    }
    b->data[b->len] = '\0';
    return true;
}

bool mw_buf_append_str(mw_buf_t *b, const char *s) {
    return mw_buf_append(b, s ? s : "", s ? strlen(s) : 0);
}

bool mw_buf_append_char(mw_buf_t *b, char c) {
    return mw_buf_append(b, &c, 1);
}

bool mw_buf_append_fmt(mw_buf_t *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return false;
    }
    if (!mw_buf_reserve(b, (size_t)n)) {
        va_end(ap2);
        return false;
    }
    vsnprintf(b->data + b->len, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
    return true;
}

bool mw_buf_append_html_escaped(mw_buf_t *b, const char *s) {
    if (!s) return true;
    for (const char *p = s; *p; p++) {
        switch (*p) {
            case '&':  if (!mw_buf_append_str(b, "&amp;")) return false; break;
            case '<':  if (!mw_buf_append_str(b, "&lt;")) return false; break;
            case '>':  if (!mw_buf_append_str(b, "&gt;")) return false; break;
            case '"':  if (!mw_buf_append_str(b, "&#34;")) return false; break;
            case '\'': if (!mw_buf_append_str(b, "&#39;")) return false; break;
            default:   if (!mw_buf_append_char(b, *p)) return false; break;
        }
    }
    return true;
}

bool mw_buf_append_json_escaped(mw_buf_t *b, const char *s) {
    if (!mw_buf_append_char(b, '"')) return false;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            switch (*p) {
                case '"':  if (!mw_buf_append_str(b, "\\\"")) return false; break;
                case '\\': if (!mw_buf_append_str(b, "\\\\")) return false; break;
                case '\b': if (!mw_buf_append_str(b, "\\b")) return false; break;
                case '\f': if (!mw_buf_append_str(b, "\\f")) return false; break;
                case '\n': if (!mw_buf_append_str(b, "\\n")) return false; break;
                case '\r': if (!mw_buf_append_str(b, "\\r")) return false; break;
                case '\t': if (!mw_buf_append_str(b, "\\t")) return false; break;
                default:
                    if (*p < 0x20) {
                        if (!mw_buf_append_fmt(b, "\\u%04x", (unsigned)*p)) return false;
                    } else {
                        if (!mw_buf_append_char(b, (char)*p)) return false;
                    }
                    break;
            }
        }
    }
    return mw_buf_append_char(b, '"');
}

char *mw_buf_detach(mw_buf_t *b) {
    if (!b->data) {
        char *empty = (char *)malloc(1);
        if (empty) empty[0] = '\0';
        return empty;
    }
    char *p = b->data;
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    return p;
}

/* ---- Lifecycle FSM (exact parity with desktop/web/lifecycle.go) ---- */

static void phase_stopped_of(int dying, mw_phase_t *out) {
    memset(out, 0, sizeof(*out));
    if (dying == 0) {
        out->kind = MW_PHASE_STOPPED;
    } else {
        out->kind = MW_PHASE_STOPPING;
        out->mode = MW_STOP_NOW;
        out->stopping_pid = dying;
    }
}

void mw_phase_start(mw_phase_t *out_phase, mw_effect_t *out_effect) {
    memset(out_phase, 0, sizeof(*out_phase));
    out_phase->kind = MW_PHASE_PREPARING;
    if (out_effect) {
        memset(out_effect, 0, sizeof(*out_effect));
        out_effect->kind = MW_EFF_PREPARE;
    }
}

void mw_phase_next(const mw_phase_t *cur, const mw_event_t *ev, mw_phase_t *out_phase, mw_effect_t *out_effect) {
    *out_phase = *cur;
    memset(out_effect, 0, sizeof(*out_effect));
    out_effect->kind = MW_EFF_NONE;

    switch (cur->kind) {
        case MW_PHASE_PREPARING:
            switch (ev->kind) {
                case MW_EV_PREPARED:
                    out_effect->kind = MW_EFF_SPAWN;
                    return;
                case MW_EV_EXITED:
                    if (ev->pid == cur->dying_pid && cur->dying_pid != 0) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_PREPARING;
                        out_effect->kind = MW_EFF_SPAWN;
                    }
                    return;
                case MW_EV_SPAWNED:
                    memset(out_phase, 0, sizeof(*out_phase));
                    out_phase->kind = MW_PHASE_STARTING;
                    out_phase->child = ev->child;
                    return;
                case MW_EV_SPAWN_FAILED:
                    memset(out_phase, 0, sizeof(*out_phase));
                    out_phase->kind = MW_PHASE_FAILED;
                    out_phase->cause = ev->cause;
                    return;
                case MW_EV_STOP:
                    phase_stopped_of(cur->dying_pid, out_phase);
                    return;
                default:
                    return;
            }

        case MW_PHASE_STARTING: {
            const mw_child_t *c = &cur->child;
            switch (ev->kind) {
                case MW_EV_READY:
                    if (ev->pid == c->pid) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_READY;
                        out_phase->child = *c;
                        out_effect->kind = MW_EFF_REMEMBER;
                        out_effect->port = c->port;
                    }
                    return;
                case MW_EV_NOT_READY:
                    if (ev->pid == c->pid) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_FAILED;
                        out_phase->cause.kind = MW_CAUSE_NOT_READY;
                        out_phase->dying_pid = c->pid;
                        snprintf(out_phase->tail, sizeof(out_phase->tail), "%s", ev->tail);
                        out_effect->kind = MW_EFF_STOP;
                        out_effect->pid = c->pid;
                        out_effect->mode = MW_STOP_NOW;
                    }
                    return;
                case MW_EV_EXITED:
                    if (ev->pid == c->pid) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_FAILED;
                        out_phase->cause = ev->cause;
                        snprintf(out_phase->tail, sizeof(out_phase->tail), "%s", ev->tail);
                    }
                    return;
                case MW_EV_STOP:
                    memset(out_phase, 0, sizeof(*out_phase));
                    out_phase->kind = MW_PHASE_STOPPING;
                    /* A child that has not finished starting may never read stdin ("drain");
                       escalate startup cancellation to a bounded forced stop. */
                    out_phase->mode = MW_STOP_NOW;
                    out_phase->stopping_pid = c->pid;
                    out_effect->kind = MW_EFF_STOP;
                    out_effect->pid = c->pid;
                    out_effect->mode = MW_STOP_NOW;
                    return;
                default:
                    return;
            }
        }

        case MW_PHASE_READY: {
            const mw_child_t *c = &cur->child;
            switch (ev->kind) {
                case MW_EV_EXITED:
                    if (ev->pid == c->pid) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_FAILED;
                        out_phase->cause = ev->cause;
                        snprintf(out_phase->tail, sizeof(out_phase->tail), "%s", ev->tail);
                    }
                    return;
                case MW_EV_STOP:
                    memset(out_phase, 0, sizeof(*out_phase));
                    out_phase->kind = MW_PHASE_STOPPING;
                    out_phase->mode = ev->mode;
                    out_phase->stopping_pid = c->pid;
                    out_effect->kind = MW_EFF_STOP;
                    out_effect->pid = c->pid;
                    out_effect->mode = ev->mode;
                    return;
                default:
                    return;
            }
        }

        case MW_PHASE_FAILED:
            switch (ev->kind) {
                case MW_EV_EXITED:
                    if (ev->pid == cur->dying_pid && cur->dying_pid != 0) {
                        out_phase->dying_pid = 0;
                    }
                    return;
                case MW_EV_RETRY:
                    memset(out_phase, 0, sizeof(*out_phase));
                    out_phase->kind = MW_PHASE_PREPARING;
                    out_phase->dying_pid = cur->dying_pid;
                    if (cur->dying_pid == 0) {
                        out_effect->kind = MW_EFF_SPAWN;
                    }
                    return;
                case MW_EV_STOP:
                    phase_stopped_of(cur->dying_pid, out_phase);
                    return;
                default:
                    return;
            }

        case MW_PHASE_STOPPING:
            switch (ev->kind) {
                case MW_EV_EXITED:
                    if (ev->pid == cur->stopping_pid) {
                        memset(out_phase, 0, sizeof(*out_phase));
                        out_phase->kind = MW_PHASE_STOPPED;
                    }
                    return;
                case MW_EV_STOP:
                    if (cur->mode == MW_STOP_WHEN_DONE && ev->mode == MW_STOP_NOW) {
                        out_phase->mode = MW_STOP_NOW;
                        out_effect->kind = MW_EFF_STOP;
                        out_effect->pid = cur->stopping_pid;
                        out_effect->mode = MW_STOP_NOW;
                    }
                    return;
                default:
                    return;
            }

        case MW_PHASE_STOPPED:
            return;
    }
}

bool mw_phase_equal(const mw_phase_t *a, const mw_phase_t *b) {
    if (a->kind != b->kind) return false;
    switch (a->kind) {
        case MW_PHASE_PREPARING:
            return a->dying_pid == b->dying_pid;
        case MW_PHASE_STARTING:
        case MW_PHASE_READY:
            return a->child.pid == b->child.pid &&
                   a->child.port == b->child.port &&
                   strcmp(a->child.token, b->child.token) == 0;
        case MW_PHASE_FAILED:
            return a->dying_pid == b->dying_pid &&
                   a->cause.kind == b->cause.kind &&
                   a->cause.exit_code == b->cause.exit_code &&
                   strcmp(a->cause.signal_name, b->cause.signal_name) == 0 &&
                   strcmp(a->cause.detail, b->cause.detail) == 0 &&
                   strcmp(a->tail, b->tail) == 0;
        case MW_PHASE_STOPPING:
            return a->mode == b->mode && a->stopping_pid == b->stopping_pid;
        case MW_PHASE_STOPPED:
            return true;
    }
    return false;
}

void mw_child_origin(const mw_child_t *c, char *buf, size_t cap) {
    snprintf(buf, cap, "http://127.0.0.1:%u", (unsigned)c->port);
}

void mw_ready_url(const mw_child_t *c, char *buf, size_t cap) {
    snprintf(buf, cap, "http://127.0.0.1:%u/#token=%s", (unsigned)c->port, c->token);
}

/* ---- Quit Gate (exact parity with desktop/web/main.go) ---- */

mw_gate_t mw_quit_gate(const mw_phase_t *p, bool asking, bool ending,
                       mw_unfinished_fn unfinished, void *ctx, mw_busy_t *out_busy) {
    if (out_busy) {
        out_busy->n = 0;
        out_busy->known = false;
    }
    mw_gate_t under_way = ending ? MW_GATE_WAIT : MW_GATE_FOCUS;
    if (p->kind == MW_PHASE_STOPPED) {
        return MW_GATE_LEAVE;
    }
    if (p->kind == MW_PHASE_STOPPING) {
        return under_way;
    }
    if (asking) {
        return under_way;
    }
    if (p->kind == MW_PHASE_READY) {
        int n = 0;
        if (!unfinished || unfinished(ctx, &n) != 0) {
            return MW_GATE_ASK;
        }
        if (n > 0) {
            if (out_busy) {
                out_busy->n = n;
                out_busy->known = true;
            }
            return MW_GATE_ASK;
        }
    }
    return MW_GATE_DRAIN;
}

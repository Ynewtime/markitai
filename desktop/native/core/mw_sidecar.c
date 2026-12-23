#include "mw_core.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <share.h>
#else
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/stat.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

static int64_t sidecar_now_ms(void) {
#ifdef _WIN32
    return mw_now_ms();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
#endif
}

#ifndef _WIN32
static void signal_name_of(int sig, char *out, size_t cap) {
    switch (sig) {
        case SIGHUP:  snprintf(out, cap, "SIGHUP"); break;
        case SIGINT:  snprintf(out, cap, "SIGINT"); break;
        case SIGQUIT: snprintf(out, cap, "SIGQUIT"); break;
        case SIGILL:  snprintf(out, cap, "SIGILL"); break;
        case SIGTRAP: snprintf(out, cap, "SIGTRAP"); break;
        case SIGABRT: snprintf(out, cap, "SIGABRT"); break;
        case SIGBUS:  snprintf(out, cap, "SIGBUS"); break;
        case SIGFPE:  snprintf(out, cap, "SIGFPE"); break;
        case SIGKILL: snprintf(out, cap, "SIGKILL"); break;
        case SIGUSR1: snprintf(out, cap, "SIGUSR1"); break;
        case SIGSEGV: snprintf(out, cap, "SIGSEGV"); break;
        case SIGUSR2: snprintf(out, cap, "SIGUSR2"); break;
        case SIGPIPE: snprintf(out, cap, "SIGPIPE"); break;
        case SIGALRM: snprintf(out, cap, "SIGALRM"); break;
        case SIGTERM: snprintf(out, cap, "SIGTERM"); break;
        default:      snprintf(out, cap, "signal %d", sig); break;
    }
}
#endif

void mw_log_tail_format(const char *data, size_t len, bool cut, const char *token, char *out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    if (!data || len == 0) return;

    const char *start = data;
    size_t rem = len;
    if (cut) {
        const char *nl = (const char *)memchr(start, '\n', rem);
        if (nl) {
            rem -= (size_t)(nl + 1 - start);
            start = nl + 1;
        }
    }
    while (rem > 0 && isspace((unsigned char)*start)) {
        start++;
        rem--;
    }
    while (rem > 0 && isspace((unsigned char)start[rem - 1])) {
        rem--;
    }
    if (rem == 0) return;

    mw_buf_t b;
    mw_buf_init(&b);
    size_t tlen = (token && token[0]) ? strlen(token) : 0;
    size_t i = 0;
    while (i < rem) {
        if (tlen > 0 && i + tlen <= rem && memcmp(start + i, token, tlen) == 0) {
            mw_buf_append_str(&b, "[redacted]");
            i += tlen;
        } else {
            mw_buf_append_char(&b, start[i]);
            i++;
        }
    }
    if (b.data) {
        snprintf(out, cap, "%s", b.data);
    }
    mw_buf_free(&b);
}

#define EV_QUEUE_CAP 64
#define MAX_PROCS 16

typedef struct {
    mw_mutex_t mu;
    int pid;
#ifdef _WIN32
    HANDLE hproc;
#endif
    bool reaped;
    mw_atomic_int_t cancelled;
    mw_atomic_int_t refs;
} proc_state_t;

static proc_state_t *proc_state_new(int pid, int refs) {
    proc_state_t *ps = (proc_state_t *)calloc(1, sizeof(*ps));
    if (!ps) return NULL;
    mw_mutex_init(&ps->mu);
    ps->pid = pid;
#ifdef _WIN32
    ps->hproc = NULL;
#endif
    ps->reaped = false;
    mw_atomic_init(&ps->cancelled, 0);
    mw_atomic_init(&ps->refs, refs);
    return ps;
}

static void proc_state_retain(proc_state_t *ps) {
    if (ps) mw_atomic_fetch_add(&ps->refs, 1);
}

static void proc_state_release(proc_state_t *ps) {
    if (ps && mw_atomic_fetch_sub(&ps->refs, 1) == 1) {
#ifdef _WIN32
        if (ps->hproc) CloseHandle(ps->hproc);
#endif
        mw_mutex_destroy(&ps->mu);
        free(ps);
    }
}

typedef struct {
    int pid;
#ifdef _WIN32
    HANDLE stdin_w;
#else
    int stdin_w;
#endif
    proc_state_t *ps;
} proc_entry_t;

struct mw_sidecar {
    char program[1024];
    char log_path[1024];
    char env_cache_path[1024];
    char base_home[1024];
    mw_env_t base_env;
    mw_memory_t *memory;
    mw_texts_cb texts_fn;
    void *texts_ctx;
    mw_phase_cb show_fn;
    void *show_ctx;
    int ready_timeout_sec;

    mw_mutex_t mu;
    mw_cond_t ev_cond;
    mw_cond_t done_cond;
    mw_cond_t workers_cond;
    int active_workers;

    mw_event_t queue[EV_QUEUE_CAP];
    size_t q_head;
    size_t q_count;

    mw_phase_t phase;
    bool done;
    bool started;
    mw_atomic_int_t cancel_prepare;

    /* Run thread only */
    mw_env_t env;
    char env_err[512];
    bool rotated;
    proc_entry_t procs[MAX_PROCS];
    size_t proc_count;

    mw_thread_t run_thread;
};

static void sidecar_worker_enter(mw_sidecar_t *sc) {
    mw_mutex_lock(&sc->mu);
    sc->active_workers++;
    mw_mutex_unlock(&sc->mu);
}

static void sidecar_worker_exit(mw_sidecar_t *sc) {
    mw_mutex_lock(&sc->mu);
    sc->active_workers--;
    if (sc->active_workers == 0) {
        mw_cond_broadcast(&sc->workers_cond);
    }
    mw_mutex_unlock(&sc->mu);
}

static void sidecar_post(mw_sidecar_t *sc, const mw_event_t *ev) {
    mw_mutex_lock(&sc->mu);
    if (!sc->done) {
        if (sc->q_count < EV_QUEUE_CAP) {
            size_t idx = (sc->q_head + sc->q_count) % EV_QUEUE_CAP;
            sc->queue[idx] = *ev;
            sc->q_count++;
            mw_cond_signal(&sc->ev_cond);
        } else if (ev->kind == MW_EV_STOP) {
            /* Never drop a stop request when the queue is full: overwrite the
             * newest non-stop entry so shutdown always reaches the supervisor. */
            size_t tail = (sc->q_head + sc->q_count - 1) % EV_QUEUE_CAP;
            sc->queue[tail] = *ev;
            mw_cond_signal(&sc->ev_cond);
        }
    }
    mw_mutex_unlock(&sc->mu);
}

bool mw_parse_ready_signal(const char *buf, size_t len, uint16_t expected_port) {
    if (!buf || len == 0 || expected_port == 0) return false;
    const char *nl = (const char *)memchr(buf, '\n', len);
    if (!nl) return false;
    /* Reject any trailing bytes after the terminating newline. */
    if ((size_t)(nl - buf) + 1 != len) return false;
    size_t line_len = (size_t)(nl - buf);
    if (line_len > 0 && buf[line_len - 1] == '\r') {
        line_len--;
    }
    if (line_len > 6 && memcmp(buf, "ready ", 6) == 0) {
        if (buf[6] == '0') return false;
        unsigned long port = 0;
        for (size_t i = 6; i < line_len; i++) {
            unsigned char ch = (unsigned char)buf[i];
            if (ch < '0' || ch > '9') return false;
            port = port * 10ul + (unsigned long)(ch - '0');
            if (port > 65535ul) return false;
        }
        return port == (unsigned long)expected_port;
    }
    return false;
}

static bool child_is_alive(proc_state_t *ps) {
    if (!ps || mw_atomic_load(&ps->cancelled)) return false;
    bool alive = false;
    mw_mutex_lock(&ps->mu);
#ifdef _WIN32
    if (!ps->reaped && ps->hproc != NULL) {
        alive = (WaitForSingleObject(ps->hproc, 0) == WAIT_TIMEOUT);
    }
#else
    if (!ps->reaped && ps->pid > 0) {
        siginfo_t si;
        memset(&si, 0, sizeof(si));
        int rc = waitid(P_PID, (id_t)ps->pid, &si, WEXITED | WNOWAIT | WNOHANG);
        alive = (rc == 0 && si.si_pid == 0);
    }
#endif
    mw_mutex_unlock(&ps->mu);
    return alive;
}

static bool probe_ready(const mw_child_t *c, proc_state_t *ps) {
    if (!child_is_alive(ps)) return false;

    /* Step 1: Authenticate the loopback responder using a fresh challenge
       BEFORE ever transmitting the bearer token. */
    char challenge[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(challenge)) return false;
    int status = 0;
    char got_proof[128];
    got_proof[0] = '\0';
    if (mw_http_get_header(c->port, "/api/capabilities",
                           "X-Markitai-Challenge", challenge,
                           "X-Markitai-Proof", 2000,
                           &status, got_proof, sizeof(got_proof)) != 0) {
        return false;
    }
    if (status != 401 || strlen(got_proof) != 64) {
        return false;
    }
    char expected_proof[65];
    mw_ready_proof(c->token, challenge, expected_proof);
    unsigned char diff = 0;
    for (size_t i = 0; i < 64; i++) {
        diff |= (unsigned char)(got_proof[i] ^ expected_proof[i]);
    }
    if (diff != 0) return false;

    /* Recheck cancellation and child liveness before sending the bearer token. */
    if (!child_is_alive(ps)) return false;

    /* Step 2: Responder proved possession of the supervised token; confirm capabilities. */
    char auth[128];
    snprintf(auth, sizeof(auth), "Bearer %s", c->token);
    mw_buf_t body;
    mw_buf_init(&body);
    int rc = mw_http_get_json(c->port, "/api/capabilities", "Authorization", auth, 2000, &body);
    bool ok = false;
    if (rc == 0 && body.data) {
        bool sup = false;
        if (mw_json_get_bool(body.data, "supervised", &sup) && sup) {
            ok = true;
        }
    }
    mw_buf_free(&body);
    if (!ok || !child_is_alive(ps)) return false;
    return true;
}

#ifdef _WIN32

static void sidecar_read_tail(mw_sidecar_t *sc, const char *token, int64_t from, char *out, size_t cap) {
    out[0] = '\0';
    wchar_t *wpath = mw_utf8_to_wide(sc->log_path);
    if (!wpath) return;
    HANDLE h = CreateFileW(wpath, GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wpath);
    if (h == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(h, &sz)) {
        CloseHandle(h);
        return;
    }
    int64_t start = sz.QuadPart > MW_TAIL_BYTES ? sz.QuadPart - MW_TAIL_BYTES : 0;
    if (start < from) start = from;
    LARGE_INTEGER pos;
    pos.QuadPart = start;
    if (!SetFilePointerEx(h, pos, NULL, FILE_BEGIN)) {
        CloseHandle(h);
        return;
    }
    char buf[MW_TAIL_BYTES + 1];
    DWORD n = 0;
    BOOL ok = ReadFile(h, buf, MW_TAIL_BYTES, &n, NULL);
    CloseHandle(h);
    if (!ok || n == 0) return;
    buf[n] = '\0';
    mw_log_tail_format(buf, (size_t)n, start > from, token, out, cap);
}

typedef struct {
    mw_sidecar_t *sc;
    mw_child_t child;
    int64_t log_from;
    HANDLE ready_r;
    proc_state_t *ps;
} await_ctx_t;

static unsigned __stdcall await_ready_thread_win(void *arg) {
    await_ctx_t *a = (await_ctx_t *)arg;
    mw_sidecar_t *sc = a->sc;
    int64_t deadline = sidecar_now_ms() + (int64_t)sc->ready_timeout_sec * 1000;
    int delay_ms = 2;
    char ready_buf[64];
    size_t ready_len = 0;
    bool child_ready = false;
    bool pipe_done = false;

    while (!mw_atomic_load(&a->ps->cancelled)) {
        if (!child_ready && !pipe_done && a->ready_r != INVALID_HANDLE_VALUE) {
            DWORD avail = 0;
            if (!PeekNamedPipe(a->ready_r, NULL, 0, NULL, &avail, NULL)) {
                CloseHandle(a->ready_r);
                a->ready_r = INVALID_HANDLE_VALUE;
                pipe_done = true;
            } else if (avail > 0) {
                DWORD want = (DWORD)(sizeof(ready_buf) - 1 - ready_len);
                if (want > 0) {
                    DWORD got = 0;
                    if (ReadFile(a->ready_r, ready_buf + ready_len, want, &got, NULL) && got > 0) {
                        ready_len += (size_t)got;
                        ready_buf[ready_len] = '\0';
                        if (mw_parse_ready_signal(ready_buf, ready_len, a->child.port)) {
                            child_ready = true;
                            CloseHandle(a->ready_r);
                            a->ready_r = INVALID_HANDLE_VALUE;
                            delay_ms = 2;
                        } else if (memchr(ready_buf, '\n', ready_len) != NULL ||
                                   ready_len >= sizeof(ready_buf) - 1) {
                            CloseHandle(a->ready_r);
                            a->ready_r = INVALID_HANDLE_VALUE;
                            pipe_done = true;
                        }
                    } else {
                        CloseHandle(a->ready_r);
                        a->ready_r = INVALID_HANDLE_VALUE;
                        pipe_done = true;
                    }
                } else {
                    CloseHandle(a->ready_r);
                    a->ready_r = INVALID_HANDLE_VALUE;
                    pipe_done = true;
                }
            }
        }

        if (child_ready) {
            if (!child_is_alive(a->ps)) break;
            if (probe_ready(&a->child, a->ps)) {
                mw_event_t ev;
                memset(&ev, 0, sizeof(ev));
                ev.kind = MW_EV_READY;
                ev.pid = a->child.pid;
                sidecar_post(sc, &ev);
                break;
            }
            if (!child_is_alive(a->ps)) break;
        }

        int64_t now = sidecar_now_ms();
        if (now >= deadline) {
            mw_event_t ev;
            memset(&ev, 0, sizeof(ev));
            ev.kind = MW_EV_NOT_READY;
            ev.pid = a->child.pid;
            sidecar_read_tail(sc, a->child.token, a->log_from, ev.tail, sizeof(ev.tail));
            sidecar_post(sc, &ev);
            break;
        }
        int wait_ms = delay_ms;
        if (!child_ready && wait_ms > 20) wait_ms = 20;
        if (deadline - now < wait_ms) wait_ms = (int)(deadline - now);
        if (wait_ms < 1) wait_ms = 1;
        Sleep((DWORD)wait_ms);
        delay_ms *= 2;
        if (delay_ms > 100) delay_ms = 100;
    }

    if (a->ready_r != INVALID_HANDLE_VALUE) CloseHandle(a->ready_r);
    proc_state_release(a->ps);
    free(a);
    sidecar_worker_exit(sc);
    return 0;
}

typedef struct {
    mw_sidecar_t *sc;
    mw_child_t child;
    int64_t log_from;
    proc_state_t *ps;
} wait_ctx_t;

static unsigned __stdcall wait_child_thread_win(void *arg) {
    wait_ctx_t *w = (wait_ctx_t *)arg;
    mw_sidecar_t *sc = w->sc;
    proc_state_t *ps = w->ps;

    WaitForSingleObject(ps->hproc, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(ps->hproc, &exit_code);

    mw_mutex_lock(&ps->mu);
    ps->reaped = true;
    mw_mutex_unlock(&ps->mu);
    mw_atomic_store(&ps->cancelled, 1);

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_EXITED;
    ev.pid = w->child.pid;
    ev.cause.kind = MW_CAUSE_EXITED;
    ev.cause.exit_code = (int)exit_code;
    sidecar_read_tail(sc, w->child.token, w->log_from, ev.tail, sizeof(ev.tail));
    sidecar_post(sc, &ev);
    proc_state_release(ps);
    free(w);
    sidecar_worker_exit(sc);
    return 0;
}

typedef struct {
    proc_state_t *ps;
} kill_timer_ctx_t;

static unsigned __stdcall kill_grace_thread_win(void *arg) {
    kill_timer_ctx_t *k = (kill_timer_ctx_t *)arg;
    proc_state_t *ps = k->ps;
    free(k);

    DWORD w = WaitForSingleObject(ps->hproc, MW_KILL_GRACE_MS);
    if (w == WAIT_TIMEOUT) {
        mw_mutex_lock(&ps->mu);
        if (!ps->reaped && ps->hproc) {
            TerminateProcess(ps->hproc, 1);
        }
        mw_mutex_unlock(&ps->mu);
    }
    proc_state_release(ps);
    return 0;
}

static unsigned __stdcall prepare_thread_win(void *arg) {
    mw_sidecar_t *sc = (mw_sidecar_t *)arg;
    mw_env_t env;
    char err[512];
    err[0] = '\0';
    (void)mw_resolve_cached_login_env(&sc->base_env, sc->env_cache_path, &sc->cancel_prepare, &env, err, sizeof(err));
    sc->env = env;
    snprintf(sc->env_err, sizeof(sc->env_err), "%s", err);

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_PREPARED;
    sidecar_post(sc, &ev);
    sidecar_worker_exit(sc);
    return 0;
}

static HANDLE open_serve_log_win(mw_sidecar_t *sc) {
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", sc->log_path);
    char *slash = strrchr(dir, '/');
    char *bslash = strrchr(dir, '\\');
    if (bslash && (!slash || bslash > slash)) slash = bslash;
    if (slash) {
        *slash = '\0';
        if (mw_mkdir_p(dir, 0700) != 0) return INVALID_HANDLE_VALUE;
    }
    wchar_t *wlog = mw_utf8_to_wide(sc->log_path);
    if (!wlog) return INVALID_HANDLE_VALUE;
    if (!sc->rotated) {
        sc->rotated = true;
        char prev[1048];
        size_t len = strlen(sc->log_path);
        if (len > 4 && strcmp(sc->log_path + len - 4, ".log") == 0) {
            snprintf(prev, sizeof(prev), "%.*s.previous.log", (int)(len - 4), sc->log_path);
        } else {
            snprintf(prev, sizeof(prev), "%s.previous.log", sc->log_path);
        }
        wchar_t *wprev = mw_utf8_to_wide(prev);
        if (wprev) {
            MoveFileExW(wlog, wprev, MOVEFILE_REPLACE_EXISTING);
            free(wprev);
        }
    }
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    const DWORD access = FILE_APPEND_DATA | FILE_WRITE_ATTRIBUTES | SYNCHRONIZE |
                         READ_CONTROL | FILE_WRITE_EA | FILE_READ_ATTRIBUTES;
    HANDLE h = CreateFileW(wlog, access,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    free(wlog);
    return h;
}

static wchar_t *build_win_env_block(const mw_env_t *env, const char *extra) {
    size_t total = 2; /* trailing double-NUL */
    size_t cap = env->count + (extra && extra[0] ? 1 : 0);
    wchar_t **witems = (wchar_t **)calloc(cap ? cap : 1, sizeof(wchar_t *));
    if (!witems) return NULL;
    size_t wcount = 0;
    for (size_t i = 0; i < env->count; i++) {
        wchar_t *w = mw_utf8_to_wide(env->items[i]);
        if (w) {
            witems[wcount++] = w;
            total += wcslen(w) + 1;
        }
    }
    if (extra && extra[0]) {
        wchar_t *w = mw_utf8_to_wide(extra);
        if (w) {
            witems[wcount++] = w;
            total += wcslen(w) + 1;
        }
    }
    wchar_t *block = (wchar_t *)calloc(total, sizeof(wchar_t));
    if (block) {
        size_t pos = 0;
        for (size_t i = 0; i < wcount; i++) {
            size_t len = wcslen(witems[i]);
            memcpy(block + pos, witems[i], (len + 1) * sizeof(wchar_t));
            pos += len + 1;
        }
        block[pos] = L'\0';
    }
    for (size_t i = 0; i < wcount; i++) free(witems[i]);
    free(witems);
    return block;
}

static bool sidecar_spawn(mw_sidecar_t *sc, mw_event_t *out_ev) {
    memset(out_ev, 0, sizeof(*out_ev));
    wchar_t *wprog = mw_utf8_to_wide(sc->program);
    if (!wprog || GetFileAttributesW(wprog) == INVALID_FILE_ATTRIBUTES) {
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_NO_PROGRAM;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "%s", sc->program);
        return true;
    }

    const char *user_home = mw_env_get(&sc->env, "USERPROFILE");
    if (!user_home || !user_home[0]) user_home = mw_env_get(&sc->env, "HOME");
    if (!user_home || !user_home[0]) user_home = sc->base_home;
    char mk_home[1024];
    mw_markitai_home(&sc->env, user_home, mk_home, sizeof(mk_home));
    if (mw_mkdir_p(mk_home, 0700) != 0) {
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "mkdir %.900s failed", mk_home);
        return true;
    }

    uint16_t port = mw_pick_port(mw_memory_get(sc->memory).port);
    if (port == 0) {
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "no free loopback port");
        return true;
    }

    HANDLE hlog = open_serve_log_win(sc);
    if (hlog == INVALID_HANDLE_VALUE) {
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "open log failed (err %lu)", (unsigned long)GetLastError());
        return true;
    }
    LARGE_INTEGER lsz;
    int64_t log_from = GetFileSizeEx(hlog, &lsz) ? lsz.QuadPart : 0;

    const mw_texts_t *texts = sc->texts_fn ? sc->texts_fn(sc->texts_ctx) : mw_texts_for(MW_LANG_EN);
    char token[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(token)) {
        CloseHandle(hlog);
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to generate random token");
        return true;
    }

    SECURITY_ATTRIBUTES sa_pipe;
    memset(&sa_pipe, 0, sizeof(sa_pipe));
    sa_pipe.nLength = sizeof(sa_pipe);
    sa_pipe.bInheritHandle = TRUE;
    HANDLE stdin_r = INVALID_HANDLE_VALUE, stdin_w = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&stdin_r, &stdin_w, &sa_pipe, 0)) {
        CloseHandle(hlog);
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "CreatePipe failed (%lu)", (unsigned long)GetLastError());
        return true;
    }
    if (!SetHandleInformation(stdin_w, HANDLE_FLAG_INHERIT, 0)) {
        DWORD err = GetLastError();
        CloseHandle(stdin_r);
        CloseHandle(stdin_w);
        CloseHandle(hlog);
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "SetHandleInformation stdin failed (%lu)", (unsigned long)err);
        return true;
    }

    HANDLE ready_r = INVALID_HANDLE_VALUE, ready_w = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&ready_r, &ready_w, &sa_pipe, 0)) {
        CloseHandle(stdin_r);
        CloseHandle(stdin_w);
        CloseHandle(hlog);
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "CreatePipe ready failed (%lu)", (unsigned long)GetLastError());
        return true;
    }
    if (!SetHandleInformation(ready_r, HANDLE_FLAG_INHERIT, 0) ||
        !SetHandleInformation(stdin_r, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) ||
        !SetHandleInformation(ready_w, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) ||
        !SetHandleInformation(hlog, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)) {
        DWORD err = GetLastError();
        CloseHandle(stdin_r);
        CloseHandle(stdin_w);
        CloseHandle(ready_r);
        CloseHandle(ready_w);
        CloseHandle(hlog);
        free(wprog);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "SetHandleInformation failed (%lu)", (unsigned long)err);
        return true;
    }

    char ready_env[64];
    snprintf(ready_env, sizeof(ready_env), "MARKITAI_READY_HANDLE=%llu",
             (unsigned long long)(uintptr_t)ready_w);
    mw_env_t cenv;
    mw_build_child_env(&sc->env, token, texts->lang_code, mk_home, &cenv);
    wchar_t *wenv = build_win_env_block(&cenv, ready_env);
    mw_env_free(&cenv);

    char cmd_u8[1280];
    snprintf(cmd_u8, sizeof(cmd_u8), "\"%s\" serve --supervised --host 127.0.0.1 --port %u",
             sc->program, (unsigned)port);
    wchar_t *wcmd = mw_utf8_to_wide(cmd_u8);
    wchar_t *wdir = mw_utf8_to_wide(mk_home);

    /* Restrict inherited handles strictly to the child's stdin, log, and ready pipe. */
    HANDLE inherit_list[3] = { stdin_r, hlog, ready_w };
    SIZE_T attr_size = 0;
    InitializeProcThreadAttributeList(NULL, 1, 0, &attr_size);
    LPPROC_THREAD_ATTRIBUTE_LIST attr_list = attr_size > 0 ? (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_size) : NULL;
    bool attr_inited = attr_list != NULL && InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size);
    bool attr_ok = attr_inited && UpdateProcThreadAttribute(
        attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
        inherit_list, sizeof(inherit_list), NULL, NULL
    );

    STARTUPINFOEXW siex;
    memset(&siex, 0, sizeof(siex));
    siex.StartupInfo.cb = sizeof(siex);
    siex.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    siex.StartupInfo.wShowWindow = SW_HIDE;
    siex.StartupInfo.hStdInput = stdin_r;
    siex.StartupInfo.hStdOutput = hlog;
    siex.StartupInfo.hStdError = hlog;
    siex.lpAttributeList = attr_list;

    PROCESS_INFORMATION pi;
    memset(&pi, 0, sizeof(pi));
    BOOL ok = (attr_ok && wcmd && wdir && wenv) && CreateProcessW(
        wprog, wcmd, NULL, NULL, TRUE,
        CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT,
        wenv, wdir, &siex.StartupInfo, &pi
    );
    DWORD spawn_err = ok ? 0 : GetLastError();

    if (attr_inited) DeleteProcThreadAttributeList(attr_list);
    free(attr_list);

    CloseHandle(stdin_r);
    CloseHandle(ready_w);
    CloseHandle(hlog);
    free(wprog);
    free(wcmd);
    free(wdir);
    free(wenv);

    if (!ok) {
        CloseHandle(stdin_w);
        CloseHandle(ready_r);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "CreateProcessW failed (err %lu)", (unsigned long)spawn_err);
        return true;
    }
    CloseHandle(pi.hThread);

    mw_child_t child;
    memset(&child, 0, sizeof(child));
    child.pid = (int)pi.dwProcessId;
    child.port = port;
    snprintf(child.token, sizeof(child.token), "%s", token);
    snprintf(child.home, sizeof(child.home), "%s", mk_home);

    proc_state_t *ps = proc_state_new(child.pid, 3);
    if (!ps || sc->proc_count >= MAX_PROCS) {
        CloseHandle(stdin_w);
        CloseHandle(ready_r);
        TerminateProcess(pi.hProcess, 1);
        WaitForSingleObject(pi.hProcess, 5000);
        CloseHandle(pi.hProcess);
        if (ps) {
            proc_state_release(ps);
            proc_state_release(ps);
            proc_state_release(ps);
        }
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "out of process slots");
        return true;
    }
    ps->hproc = pi.hProcess;

    size_t proc_idx = sc->proc_count++;
    sc->procs[proc_idx].pid = child.pid;
    sc->procs[proc_idx].stdin_w = stdin_w;
    sc->procs[proc_idx].ps = ps;

    await_ctx_t *actx = (await_ctx_t *)malloc(sizeof(*actx));
    bool ready_started = false;
    if (actx) {
        actx->sc = sc;
        actx->child = child;
        actx->log_from = log_from;
        actx->ready_r = ready_r;
        actx->ps = ps;
        sidecar_worker_enter(sc);
        uintptr_t th = _beginthreadex(NULL, 0, await_ready_thread_win, actx, 0, NULL);
        if (th != 0) {
            CloseHandle((HANDLE)th);
            ready_started = true;
        } else {
            sidecar_worker_exit(sc);
            free(actx);
        }
    }
    if (!ready_started) {
        CloseHandle(ready_r);
        TerminateProcess(ps->hproc, 1);
        WaitForSingleObject(ps->hproc, 5000);
        CloseHandle(sc->procs[proc_idx].stdin_w);
        sc->proc_count--;
        proc_state_release(ps);
        proc_state_release(ps);
        proc_state_release(ps);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to start readiness worker");
        return true;
    }

    wait_ctx_t *wctx = (wait_ctx_t *)malloc(sizeof(*wctx));
    bool wait_started = false;
    if (wctx) {
        wctx->sc = sc;
        wctx->child = child;
        wctx->log_from = log_from;
        wctx->ps = ps;
        sidecar_worker_enter(sc);
        uintptr_t th = _beginthreadex(NULL, 0, wait_child_thread_win, wctx, 0, NULL);
        if (th != 0) {
            CloseHandle((HANDLE)th);
            wait_started = true;
        } else {
            sidecar_worker_exit(sc);
            free(wctx);
        }
    }
    if (!wait_started) {
        mw_atomic_store(&ps->cancelled, 1);
        mw_mutex_lock(&ps->mu);
        ps->reaped = true;
        TerminateProcess(ps->hproc, 1);
        WaitForSingleObject(ps->hproc, 5000);
        mw_mutex_unlock(&ps->mu);
        CloseHandle(sc->procs[proc_idx].stdin_w);
        sc->proc_count--;
        proc_state_release(ps);
        proc_state_release(ps);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to start wait thread");
        return true;
    }

    out_ev->kind = MW_EV_SPAWNED;
    out_ev->child = child;
    return true;
}

static void sidecar_stop_pid(mw_sidecar_t *sc, int pid, mw_stop_mode_t mode) {
    for (size_t i = 0; i < sc->proc_count; i++) {
        if (sc->procs[i].pid == pid) {
            if (sc->procs[i].ps) {
                mw_atomic_store(&sc->procs[i].ps->cancelled, 1);
            }
            HANDLE hw = sc->procs[i].stdin_w;
            if (hw != INVALID_HANDLE_VALUE) {
                const char *line = (mode == MW_STOP_WHEN_DONE) ? "drain\n" : "now\n";
                DWORD wr = 0;
                (void)WriteFile(hw, line, (DWORD)strlen(line), &wr, NULL);
            }
            if (mode == MW_STOP_NOW && sc->procs[i].ps) {
                bool timer_started = false;
                kill_timer_ctx_t *k = (kill_timer_ctx_t *)malloc(sizeof(*k));
                if (k) {
                    proc_state_retain(sc->procs[i].ps);
                    k->ps = sc->procs[i].ps;
                    uintptr_t th = _beginthreadex(NULL, 0, kill_grace_thread_win, k, 0, NULL);
                    if (th != 0) {
                        CloseHandle((HANDLE)th);
                        timer_started = true;
                    } else {
                        proc_state_release(k->ps);
                        free(k);
                    }
                }
                if (!timer_started) {
                    proc_state_t *ps = sc->procs[i].ps;
                    mw_mutex_lock(&ps->mu);
                    if (!ps->reaped && ps->hproc) {
                        TerminateProcess(ps->hproc, 1);
                    }
                    mw_mutex_unlock(&ps->mu);
                }
            }
            return;
        }
    }
}

static void sidecar_remove_pid(mw_sidecar_t *sc, int pid) {
    for (size_t i = 0; i < sc->proc_count; i++) {
        if (sc->procs[i].pid == pid) {
            if (sc->procs[i].stdin_w != INVALID_HANDLE_VALUE) {
                CloseHandle(sc->procs[i].stdin_w);
            }
            if (sc->procs[i].ps) {
                mw_atomic_store(&sc->procs[i].ps->cancelled, 1);
                proc_state_release(sc->procs[i].ps);
            }
            sc->procs[i] = sc->procs[sc->proc_count - 1];
            sc->proc_count--;
            return;
        }
    }
}

#else /* POSIX */

static void sidecar_read_tail(mw_sidecar_t *sc, const char *token, off_t from, char *out, size_t cap) {
    out[0] = '\0';
    int fd = open(sc->log_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return;
    }
    off_t start = st.st_size > MW_TAIL_BYTES ? st.st_size - MW_TAIL_BYTES : 0;
    if (start < from) start = from;
    if (lseek(fd, start, SEEK_SET) < 0) {
        close(fd);
        return;
    }
    char buf[MW_TAIL_BYTES + 1];
    ssize_t n = read(fd, buf, MW_TAIL_BYTES);
    close(fd);
    if (n <= 0) return;
    buf[n] = '\0';
    mw_log_tail_format(buf, (size_t)n, start > from, token, out, cap);
}

typedef struct {
    mw_sidecar_t *sc;
    mw_child_t child;
    off_t log_from;
    int ready_r;
    proc_state_t *ps;
} await_ctx_t;

static void *await_ready_thread(void *arg) {
    await_ctx_t *a = (await_ctx_t *)arg;
    mw_sidecar_t *sc = a->sc;
    int64_t deadline = sidecar_now_ms() + (int64_t)sc->ready_timeout_sec * 1000;
    int delay_ms = 2;
    char ready_buf[64];
    size_t ready_len = 0;
    bool child_ready = false;
    bool pipe_done = false;

    while (!mw_atomic_load(&a->ps->cancelled)) {
        int64_t now = sidecar_now_ms();
        if (now >= deadline) {
            mw_event_t ev;
            memset(&ev, 0, sizeof(ev));
            ev.kind = MW_EV_NOT_READY;
            ev.pid = a->child.pid;
            sidecar_read_tail(sc, a->child.token, a->log_from, ev.tail, sizeof(ev.tail));
            sidecar_post(sc, &ev);
            break;
        }

        if (!child_ready && !pipe_done && a->ready_r >= 0) {
            int wait_ms = 50;
            if (deadline - now < wait_ms) wait_ms = (int)(deadline - now);
            if (wait_ms < 1) wait_ms = 1;
            struct pollfd pfd = { .fd = a->ready_r, .events = POLLIN, .revents = 0 };
            int pr = poll(&pfd, 1, wait_ms);
            if (pr > 0) {
                size_t cap = sizeof(ready_buf) - 1 - ready_len;
                ssize_t r = cap > 0 ? read(a->ready_r, ready_buf + ready_len, cap) : 0;
                if (r > 0) {
                    ready_len += (size_t)r;
                    ready_buf[ready_len] = '\0';
                    if (mw_parse_ready_signal(ready_buf, ready_len, a->child.port)) {
                        child_ready = true;
                        close(a->ready_r);
                        a->ready_r = -1;
                        delay_ms = 2;
                    } else if (memchr(ready_buf, '\n', ready_len) != NULL ||
                               ready_len >= sizeof(ready_buf) - 1) {
                        close(a->ready_r);
                        a->ready_r = -1;
                        pipe_done = true;
                    }
                } else if (r == 0 || (r < 0 && errno != EINTR)) {
                    close(a->ready_r);
                    a->ready_r = -1;
                    pipe_done = true;
                }
            }
            if (!child_ready) continue;
        }

        if (child_ready) {
            if (!child_is_alive(a->ps)) break;
            if (probe_ready(&a->child, a->ps)) {
                mw_event_t ev;
                memset(&ev, 0, sizeof(ev));
                ev.kind = MW_EV_READY;
                ev.pid = a->child.pid;
                sidecar_post(sc, &ev);
                break;
            }
            if (!child_is_alive(a->ps)) break;
            now = sidecar_now_ms();
            if (now >= deadline) continue;
            int wait_ms = delay_ms;
            if (deadline - now < wait_ms) wait_ms = (int)(deadline - now);
            if (wait_ms < 1) wait_ms = 1;
            usleep((useconds_t)wait_ms * 1000);
            delay_ms *= 2;
            if (delay_ms > 100) delay_ms = 100;
        } else {
            /* Child closed ready_pipe without confirming bind; never probe or leak token. */
            int wait_ms = 20;
            if (deadline - now < wait_ms) wait_ms = (int)(deadline - now);
            if (wait_ms < 1) wait_ms = 1;
            usleep((useconds_t)wait_ms * 1000);
        }
    }

    if (a->ready_r >= 0) close(a->ready_r);
    proc_state_release(a->ps);
    free(a);
    sidecar_worker_exit(sc);
    return NULL;
}

typedef struct {
    mw_sidecar_t *sc;
    mw_child_t child;
    off_t log_from;
    proc_state_t *ps;
} wait_ctx_t;

static void *wait_child_thread(void *arg) {
    wait_ctx_t *w = (wait_ctx_t *)arg;
    mw_sidecar_t *sc = w->sc;
    proc_state_t *ps = w->ps;

    siginfo_t si;
    memset(&si, 0, sizeof(si));
    int wrc;
    do {
        wrc = waitid(P_PID, (id_t)w->child.pid, &si, WEXITED | WNOWAIT);
    } while (wrc < 0 && errno == EINTR);

    int status = 0;
    mw_mutex_lock(&ps->mu);
    ps->reaped = true;
    while (waitpid(w->child.pid, &status, 0) < 0 && errno == EINTR) {}
    mw_mutex_unlock(&ps->mu);

    mw_atomic_store(&ps->cancelled, 1);

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_EXITED;
    ev.pid = w->child.pid;
    ev.cause.kind = MW_CAUSE_EXITED;
    if (WIFSIGNALED(status)) {
        ev.cause.exit_code = -1;
        signal_name_of(WTERMSIG(status), ev.cause.signal_name, sizeof(ev.cause.signal_name));
    } else if (WIFEXITED(status)) {
        ev.cause.exit_code = WEXITSTATUS(status);
    } else {
        ev.cause.exit_code = -1;
    }
    sidecar_read_tail(sc, w->child.token, w->log_from, ev.tail, sizeof(ev.tail));
    sidecar_post(sc, &ev);
    proc_state_release(ps);
    free(w);
    sidecar_worker_exit(sc);
    return NULL;
}

typedef struct {
    proc_state_t *ps;
} kill_timer_ctx_t;

static void *kill_grace_thread(void *arg) {
    kill_timer_ctx_t *k = (kill_timer_ctx_t *)arg;
    proc_state_t *ps = k->ps;
    free(k);

    int64_t deadline = sidecar_now_ms() + MW_KILL_GRACE_MS;
    for (;;) {
        mw_mutex_lock(&ps->mu);
        if (ps->reaped) {
            mw_mutex_unlock(&ps->mu);
            break;
        }
        int64_t rem = deadline - sidecar_now_ms();
        if (rem <= 0) {
            if (ps->pid > 0) {
                (void)kill(-ps->pid, SIGKILL);
                (void)kill(ps->pid, SIGKILL);
            }
            mw_mutex_unlock(&ps->mu);
            break;
        }
        mw_mutex_unlock(&ps->mu);
        int64_t slice = rem > 50 ? 50 : rem;
        struct timespec ts = {
            .tv_sec = (time_t)(slice / 1000),
            .tv_nsec = (long)((slice % 1000) * 1000000LL)
        };
        nanosleep(&ts, NULL);
    }
    proc_state_release(ps);
    return NULL;
}

static void *prepare_thread(void *arg) {
    mw_sidecar_t *sc = (mw_sidecar_t *)arg;
    mw_env_t env;
    char err[512];
    err[0] = '\0';
    (void)mw_resolve_cached_login_env(&sc->base_env, sc->env_cache_path, &sc->cancel_prepare, &env, err, sizeof(err));
    sc->env = env;
    snprintf(sc->env_err, sizeof(sc->env_err), "%s", err);

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_PREPARED;
    sidecar_post(sc, &ev);
    sidecar_worker_exit(sc);
    return NULL;
}

static int open_serve_log(mw_sidecar_t *sc) {
    char dir[1024];
    snprintf(dir, sizeof(dir), "%s", sc->log_path);
    char *slash = strrchr(dir, '/');
    if (slash) {
        *slash = '\0';
        if (mw_mkdir_p(dir, 0700) != 0) return -1;
    }
    if (!sc->rotated) {
        sc->rotated = true;
        char prev[1048];
        size_t len = strlen(sc->log_path);
        if (len > 4 && strcmp(sc->log_path + len - 4, ".log") == 0) {
            snprintf(prev, sizeof(prev), "%.*s.previous.log", (int)(len - 4), sc->log_path);
        } else {
            snprintf(prev, sizeof(prev), "%s.previous.log", sc->log_path);
        }
        (void)rename(sc->log_path, prev);
    }
    return open(sc->log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
}

static bool sidecar_spawn(mw_sidecar_t *sc, mw_event_t *out_ev) {
    memset(out_ev, 0, sizeof(*out_ev));
    struct stat st;
    if (stat(sc->program, &st) != 0) {
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_NO_PROGRAM;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "%s", sc->program);
        return true;
    }

    const char *user_home = mw_env_get(&sc->env, "HOME");
    if (!user_home || !user_home[0]) {
        user_home = sc->base_home;
    }
    char mk_home[1024];
    mw_markitai_home(&sc->env, user_home, mk_home, sizeof(mk_home));
    if (mw_mkdir_p(mk_home, 0700) != 0) {
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "mkdir %.900s: %.96s", mk_home, strerror(errno));
        return true;
    }

    uint16_t port = mw_pick_port(mw_memory_get(sc->memory).port);
    if (port == 0) {
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "no free loopback port");
        return true;
    }

    int log_fd = open_serve_log(sc);
    if (log_fd < 0) {
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "open log: %s", strerror(errno));
        return true;
    }
    struct stat lst;
    off_t log_from = (fstat(log_fd, &lst) == 0) ? lst.st_size : 0;

    const mw_texts_t *texts = sc->texts_fn ? sc->texts_fn(sc->texts_ctx) : mw_texts_for(MW_LANG_EN);
    if (sc->env_err[0] != '\0') {
        char note[1024];
        mw_fmt_login_env_failed(texts, sc->env_err, note, sizeof(note));
        if (write(log_fd, note, strlen(note)) < 0) {}
        if (write(log_fd, "\n", 1) < 0) {}
    }

    char token[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(token)) {
        close(log_fd);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to generate random token");
        return true;
    }

    mw_env_t cenv;
    mw_build_child_env(&sc->env, token, texts->lang_code, mk_home, &cenv);

    char **envp = (char **)malloc((cenv.count + 2) * sizeof(char *));
    if (!envp) {
        close(log_fd);
        mw_env_free(&cenv);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "out of memory");
        return true;
    }
    for (size_t i = 0; i < cenv.count; i++) envp[i] = cenv.items[i];
    envp[cenv.count] = (char *)"MARKITAI_READY_FD=3";
    envp[cenv.count + 1] = NULL;

    int stdin_pipe[2], ready_pipe[2];
    if (pipe(stdin_pipe) != 0) {
        free(envp);
        close(log_fd);
        mw_env_free(&cenv);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "pipe: %s", strerror(errno));
        return true;
    }
    if (pipe(ready_pipe) != 0) {
        close(stdin_pipe[0]); close(stdin_pipe[1]);
        free(envp);
        close(log_fd);
        mw_env_free(&cenv);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "pipe: %s", strerror(errno));
        return true;
    }
    if (fcntl(stdin_pipe[0], F_SETFD, FD_CLOEXEC) != 0 ||
        fcntl(stdin_pipe[1], F_SETFD, FD_CLOEXEC) != 0 ||
        fcntl(ready_pipe[0], F_SETFD, FD_CLOEXEC) != 0 ||
        fcntl(ready_pipe[1], F_SETFD, FD_CLOEXEC) != 0) {
        int err = errno;
        close(stdin_pipe[0]); close(stdin_pipe[1]);
        close(ready_pipe[0]); close(ready_pipe[1]);
        free(envp);
        close(log_fd);
        mw_env_free(&cenv);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "fcntl FD_CLOEXEC: %s", strerror(err));
        return true;
    }
#ifdef F_SETNOSIGPIPE
    (void)fcntl(stdin_pipe[1], F_SETNOSIGPIPE, 1);
#endif

    long maxfd = sysconf(_SC_OPEN_MAX);
    struct rlimit rl;
    if (getrlimit(RLIMIT_NOFILE, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (long)rl.rlim_cur > maxfd) {
        maxfd = (long)rl.rlim_cur;
    }
    if (maxfd < 4) maxfd = 4096;
    if (maxfd > 65536) maxfd = 65536;

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);

    pid_t pid = fork();
    if (pid < 0) {
        close(stdin_pipe[0]); close(stdin_pipe[1]);
        close(ready_pipe[0]); close(ready_pipe[1]);
        free(envp);
        close(log_fd);
        mw_env_free(&cenv);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "fork: %s", strerror(errno));
        return true;
    }

    if (pid == 0) {
        setpgid(0, 0);
        if (chdir(mk_home) != 0) _exit(126);
        int r_in = dup(stdin_pipe[0]);
        int r_log = dup(log_fd);
        int r_rdy = dup(ready_pipe[1]);
        if (r_in < 0 || r_log < 0 || r_rdy < 0) _exit(126);
        while (r_in <= 3) { r_in = dup(r_in); if (r_in < 0) _exit(126); }
        while (r_log <= 3) { r_log = dup(r_log); if (r_log < 0) _exit(126); }
        while (r_rdy <= 3) { r_rdy = dup(r_rdy); if (r_rdy < 0) _exit(126); }
        if (dup2(r_in, STDIN_FILENO) < 0 ||
            dup2(r_log, STDOUT_FILENO) < 0 ||
            dup2(r_log, STDERR_FILENO) < 0 ||
            dup2(r_rdy, 3) < 0) {
            _exit(126);
        }
        if (fcntl(STDIN_FILENO, F_SETFD, 0) != 0 ||
            fcntl(STDOUT_FILENO, F_SETFD, 0) != 0 ||
            fcntl(STDERR_FILENO, F_SETFD, 0) != 0 ||
            fcntl(3, F_SETFD, 0) != 0) {
            _exit(126);
        }
        bool closed_range = false;
#if defined(__linux__) && defined(SYS_close_range)
        if (syscall(SYS_close_range, 4u, ~0u, 0u) == 0) {
            closed_range = true;
        }
#endif
        if (!closed_range) {
            for (int fd = 4; fd < (int)maxfd; fd++) close(fd);
        }
        char *argv[] = {
            sc->program,
            (char *)"serve",
            (char *)"--supervised",
            (char *)"--host",
            (char *)"127.0.0.1",
            (char *)"--port",
            port_str,
            NULL
        };
        execve(sc->program, argv, envp);
        _exit(127);
    }

    (void)setpgid(pid, pid);
    close(stdin_pipe[0]);
    close(ready_pipe[1]);
    close(log_fd);
    free(envp);
    mw_env_free(&cenv);

    mw_child_t child;
    memset(&child, 0, sizeof(child));
    child.pid = (int)pid;
    child.port = port;
    snprintf(child.token, sizeof(child.token), "%s", token);
    snprintf(child.home, sizeof(child.home), "%s", mk_home);

    proc_state_t *ps = proc_state_new(child.pid, 3);
    if (!ps || sc->proc_count >= MAX_PROCS) {
        close(stdin_pipe[1]);
        close(ready_pipe[0]);
        (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
        int st_reap = 0;
        while (waitpid(pid, &st_reap, 0) < 0 && errno == EINTR) {}
        if (ps) {
            proc_state_release(ps);
            proc_state_release(ps);
            proc_state_release(ps);
        }
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail),
                 ps ? "too many active sidecar processes" : "out of memory");
        return true;
    }

    size_t proc_idx = sc->proc_count++;
    sc->procs[proc_idx].pid = child.pid;
    sc->procs[proc_idx].stdin_w = stdin_pipe[1];
    sc->procs[proc_idx].ps = ps;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);

    await_ctx_t *actx = (await_ctx_t *)malloc(sizeof(*actx));
    bool ready_started = false;
    if (actx) {
        actx->sc = sc;
        actx->child = child;
        actx->log_from = log_from;
        actx->ready_r = ready_pipe[0];
        actx->ps = ps;
        sidecar_worker_enter(sc);
        pthread_t th_ready;
        if (pthread_create(&th_ready, &attr, await_ready_thread, actx) == 0) {
            ready_started = true;
        } else {
            sidecar_worker_exit(sc);
            free(actx);
        }
    }
    if (!ready_started) {
        close(ready_pipe[0]);
        mw_mutex_lock(&ps->mu);
        ps->reaped = true;
        (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
        int st_reap = 0;
        while (waitpid(pid, &st_reap, 0) < 0 && errno == EINTR) {}
        mw_mutex_unlock(&ps->mu);
        close(sc->procs[proc_idx].stdin_w);
        sc->proc_count--;
        proc_state_release(ps);
        proc_state_release(ps);
        proc_state_release(ps);
        pthread_attr_destroy(&attr);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to start readiness worker");
        return true;
    }

    wait_ctx_t *wctx = (wait_ctx_t *)malloc(sizeof(*wctx));
    bool wait_started = false;
    if (wctx) {
        wctx->sc = sc;
        wctx->child = child;
        wctx->log_from = log_from;
        wctx->ps = ps;
        sidecar_worker_enter(sc);
        pthread_t th_wait;
        if (pthread_create(&th_wait, &attr, wait_child_thread, wctx) == 0) {
            wait_started = true;
        } else {
            sidecar_worker_exit(sc);
            free(wctx);
        }
    }
    pthread_attr_destroy(&attr);

    if (!wait_started) {
        mw_atomic_store(&ps->cancelled, 1);
        mw_mutex_lock(&ps->mu);
        ps->reaped = true;
        (void)kill(-pid, SIGKILL);
        (void)kill(pid, SIGKILL);
        int st_reap = 0;
        while (waitpid(pid, &st_reap, 0) < 0 && errno == EINTR) {}
        mw_mutex_unlock(&ps->mu);
        close(sc->procs[proc_idx].stdin_w);
        sc->proc_count--;
        proc_state_release(ps);
        proc_state_release(ps);
        out_ev->kind = MW_EV_SPAWN_FAILED;
        out_ev->cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(out_ev->cause.detail, sizeof(out_ev->cause.detail), "failed to start wait thread");
        return true;
    }

    out_ev->kind = MW_EV_SPAWNED;
    out_ev->child = child;
    return true;
}

static void sidecar_stop_pid(mw_sidecar_t *sc, int pid, mw_stop_mode_t mode) {
    for (size_t i = 0; i < sc->proc_count; i++) {
        if (sc->procs[i].pid == pid) {
            if (sc->procs[i].ps) {
                mw_atomic_store(&sc->procs[i].ps->cancelled, 1);
            }
            int fd = sc->procs[i].stdin_w;
            if (fd >= 0) {
                const char *line = (mode == MW_STOP_WHEN_DONE) ? "drain\n" : "now\n";
                ssize_t wr = write(fd, line, strlen(line));
                if (wr < 0 && errno == EPIPE) {
                    close(fd);
                    sc->procs[i].stdin_w = -1;
                }
            }
            if (mode == MW_STOP_NOW && sc->procs[i].ps) {
                bool timer_started = false;
                kill_timer_ctx_t *k = (kill_timer_ctx_t *)malloc(sizeof(*k));
                if (k) {
                    proc_state_retain(sc->procs[i].ps);
                    k->ps = sc->procs[i].ps;
                    pthread_attr_t attr;
                    pthread_attr_init(&attr);
                    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                    pthread_t th;
                    if (pthread_create(&th, &attr, kill_grace_thread, k) == 0) {
                        timer_started = true;
                    } else {
                        proc_state_release(k->ps);
                        free(k);
                    }
                    pthread_attr_destroy(&attr);
                }
                if (!timer_started) {
                    proc_state_t *ps = sc->procs[i].ps;
                    mw_mutex_lock(&ps->mu);
                    if (!ps->reaped && ps->pid > 0) {
                        (void)kill(-ps->pid, SIGKILL);
                        (void)kill(ps->pid, SIGKILL);
                    }
                    mw_mutex_unlock(&ps->mu);
                }
            }
            return;
        }
    }
}

static void sidecar_remove_pid(mw_sidecar_t *sc, int pid) {
    for (size_t i = 0; i < sc->proc_count; i++) {
        if (sc->procs[i].pid == pid) {
            if (sc->procs[i].stdin_w >= 0) {
                close(sc->procs[i].stdin_w);
            }
            if (sc->procs[i].ps) {
                mw_atomic_store(&sc->procs[i].ps->cancelled, 1);
                proc_state_release(sc->procs[i].ps);
            }
            sc->procs[i] = sc->procs[sc->proc_count - 1];
            sc->proc_count--;
            return;
        }
    }
}

#endif

static void sidecar_apply(mw_sidecar_t *sc, const mw_phase_t *next_p, const mw_effect_t *eff,
                          mw_event_t *follow_ev, bool *has_follow) {
    *has_follow = false;
    bool changed = false;
    mw_mutex_lock(&sc->mu);
    if (!mw_phase_equal(&sc->phase, next_p)) {
        sc->phase = *next_p;
        changed = true;
    }
    mw_mutex_unlock(&sc->mu);

    if (changed && sc->show_fn) {
        sc->show_fn(next_p, sc->show_ctx);
    }

    switch (eff->kind) {
        case MW_EFF_PREPARE: {
            bool spawned = false;
            sidecar_worker_enter(sc);
#ifdef _WIN32
            uintptr_t th = _beginthreadex(NULL, 0, prepare_thread_win, sc, 0, NULL);
            if (th != 0) {
                CloseHandle((HANDLE)th);
                spawned = true;
            } else {
                sidecar_worker_exit(sc);
            }
#else
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            pthread_t th;
            if (pthread_create(&th, &attr, prepare_thread, sc) == 0) {
                spawned = true;
            } else {
                sidecar_worker_exit(sc);
            }
            pthread_attr_destroy(&attr);
#endif
            if (!spawned) {
                mw_env_free(&sc->env);
                mw_build_fallback_env_from(&sc->base_env, &sc->env);
                snprintf(sc->env_err, sizeof(sc->env_err), "failed to start environment worker");
                memset(follow_ev, 0, sizeof(*follow_ev));
                follow_ev->kind = MW_EV_PREPARED;
                *has_follow = true;
            }
            break;
        }
        case MW_EFF_SPAWN:
            *has_follow = sidecar_spawn(sc, follow_ev);
            break;
        case MW_EFF_STOP:
            sidecar_stop_pid(sc, eff->pid, eff->mode);
            break;
        case MW_EFF_REMEMBER:
            mw_memory_set_port(sc->memory, eff->port);
            (void)mw_memory_save(sc->memory);
            break;
        case MW_EFF_NONE:
        default:
            break;
    }
}

static void sidecar_run_loop(mw_sidecar_t *sc) {
    mw_phase_t p;
    mw_effect_t eff;
    mw_phase_start(&p, &eff);
    if (sc->show_fn) {
        sc->show_fn(&p, sc->show_ctx);
    }
    mw_event_t follow;
    bool has_follow = false;
    sidecar_apply(sc, &p, &eff, &follow, &has_follow);

    for (;;) {
        mw_event_t ev;
        if (has_follow) {
            ev = follow;
            has_follow = false;
        } else {
            mw_mutex_lock(&sc->mu);
            if (sc->phase.kind == MW_PHASE_STOPPED) {
                mw_atomic_store(&sc->cancel_prepare, 1);
                sc->done = true;
                mw_cond_broadcast(&sc->done_cond);
                mw_mutex_unlock(&sc->mu);
                return;
            }
            while (sc->q_count == 0) {
                mw_cond_wait(&sc->ev_cond, &sc->mu);
            }
            ev = sc->queue[sc->q_head];
            sc->q_head = (sc->q_head + 1) % EV_QUEUE_CAP;
            sc->q_count--;
            mw_mutex_unlock(&sc->mu);
        }

        if (ev.kind == MW_EV_EXITED) {
            sidecar_remove_pid(sc, ev.pid);
        }

        mw_mutex_lock(&sc->mu);
        mw_phase_t cur = sc->phase;
        mw_mutex_unlock(&sc->mu);

        mw_phase_t np;
        mw_effect_t neff;
        mw_phase_next(&cur, &ev, &np, &neff);
        sidecar_apply(sc, &np, &neff, &follow, &has_follow);
    }
}

#ifdef _WIN32
static unsigned __stdcall sidecar_run_thread_win(void *arg) {
    sidecar_run_loop((mw_sidecar_t *)arg);
    return 0;
}
#else
static void *sidecar_run_thread(void *arg) {
    sidecar_run_loop((mw_sidecar_t *)arg);
    return NULL;
}
#endif

mw_sidecar_t *mw_sidecar_new(const mw_sidecar_cfg_t *cfg) {
    if (!cfg || !mw_is_abs_path(cfg->program)) {
        return NULL;
    }
    mw_sidecar_t *sc = (mw_sidecar_t *)calloc(1, sizeof(*sc));
    if (!sc) return NULL;
    snprintf(sc->program, sizeof(sc->program), "%s", cfg->program);
    snprintf(sc->log_path, sizeof(sc->log_path), "%s", cfg->log_path ? cfg->log_path : "");
    snprintf(sc->env_cache_path, sizeof(sc->env_cache_path), "%s", cfg->env_cache_path ? cfg->env_cache_path : "");
    if (cfg->base_env) {
        mw_env_clone(cfg->base_env, &sc->base_env);
    } else {
        mw_env_snapshot(&sc->base_env);
    }
    mw_user_home(sc->base_home, sizeof(sc->base_home));
    sc->memory = cfg->memory;
    sc->texts_fn = cfg->texts_fn;
    sc->texts_ctx = cfg->texts_ctx;
    sc->show_fn = cfg->show_fn;
    sc->show_ctx = cfg->show_ctx;
    sc->ready_timeout_sec = cfg->ready_timeout_sec > 0 ? cfg->ready_timeout_sec : MW_READY_TIMEOUT_SEC;
    sc->phase.kind = MW_PHASE_PREPARING;

    mw_mutex_init(&sc->mu);
    mw_cond_init(&sc->ev_cond);
    mw_cond_init(&sc->done_cond);
    mw_cond_init(&sc->workers_cond);
    mw_atomic_init(&sc->cancel_prepare, 0);
    return sc;
}

void mw_sidecar_start(mw_sidecar_t *sc) {
    if (!sc || sc->started) return;
    sc->started = true;
#ifdef _WIN32
    uintptr_t th = _beginthreadex(NULL, 0, sidecar_run_thread_win, sc, 0, NULL);
    if (th == 0) {
        sc->started = false;
        mw_mutex_lock(&sc->mu);
        memset(&sc->phase, 0, sizeof(sc->phase));
        sc->phase.kind = MW_PHASE_FAILED;
        sc->phase.cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(sc->phase.cause.detail, sizeof(sc->phase.cause.detail), "failed to start supervisor thread");
        sc->done = true;
        mw_cond_broadcast(&sc->done_cond);
        mw_phase_t failed = sc->phase;
        mw_mutex_unlock(&sc->mu);
        if (sc->show_fn) sc->show_fn(&failed, sc->show_ctx);
        return;
    }
    sc->run_thread = (HANDLE)th;
#else
    int rc = pthread_create(&sc->run_thread, NULL, sidecar_run_thread, sc);
    if (rc != 0) {
        sc->started = false;
        mw_mutex_lock(&sc->mu);
        memset(&sc->phase, 0, sizeof(sc->phase));
        sc->phase.kind = MW_PHASE_FAILED;
        sc->phase.cause.kind = MW_CAUSE_SPAWN_FAILED;
        snprintf(sc->phase.cause.detail, sizeof(sc->phase.cause.detail), "failed to start supervisor thread: %s", strerror(rc));
        sc->done = true;
        mw_cond_broadcast(&sc->done_cond);
        mw_phase_t failed = sc->phase;
        mw_mutex_unlock(&sc->mu);
        if (sc->show_fn) sc->show_fn(&failed, sc->show_ctx);
        return;
    }
#endif
}

void mw_sidecar_retry(mw_sidecar_t *sc) {
    if (!sc) return;
    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_RETRY;
    sidecar_post(sc, &ev);
}

void mw_sidecar_stop(mw_sidecar_t *sc, mw_stop_mode_t mode) {
    if (!sc) return;
    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_STOP;
    ev.mode = mode;
    sidecar_post(sc, &ev);
}

mw_phase_t mw_sidecar_phase(mw_sidecar_t *sc) {
    mw_phase_t p;
    memset(&p, 0, sizeof(p));
    if (!sc) return p;
    mw_mutex_lock(&sc->mu);
    p = sc->phase;
    mw_mutex_unlock(&sc->mu);
    return p;
}

bool mw_sidecar_wait_done(mw_sidecar_t *sc, int timeout_ms) {
    if (!sc) return true;
    mw_mutex_lock(&sc->mu);
    if (sc->done) {
        mw_mutex_unlock(&sc->mu);
        return true;
    }
    if (timeout_ms < 0) {
        while (!sc->done) {
            mw_cond_wait(&sc->done_cond, &sc->mu);
        }
        mw_mutex_unlock(&sc->mu);
        return true;
    }
#ifdef _WIN32
    int64_t deadline = sidecar_now_ms() + timeout_ms;
    while (!sc->done) {
        int64_t rem = deadline - sidecar_now_ms();
        if (rem <= 0) break;
        if (!mw_cond_timedwait_ms(&sc->done_cond, &sc->mu, (int)rem)) break;
    }
#else
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += timeout_ms / 1000;
    ts.tv_nsec += (long)(timeout_ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    while (!sc->done) {
        int rc = pthread_cond_timedwait(&sc->done_cond, &sc->mu, &ts);
        if (rc == ETIMEDOUT) break;
    }
#endif
    bool done = sc->done;
    mw_mutex_unlock(&sc->mu);
    return done;
}

int mw_sidecar_unfinished(mw_sidecar_t *sc, int *out_n) {
    if (out_n) *out_n = 0;
    mw_phase_t p = mw_sidecar_phase(sc);
    if (p.kind != MW_PHASE_READY) {
        return 0;
    }
    char ctl_path[1100];
#ifdef _WIN32
    snprintf(ctl_path, sizeof(ctl_path), "%s\\serve\\control", p.child.home);
    FILE *f = NULL;
    wchar_t *wctl = mw_utf8_to_wide(ctl_path);
    if (wctl) {
        f = _wfsopen(wctl, L"rb", _SH_DENYNO);
        free(wctl);
    }
#else
    snprintf(ctl_path, sizeof(ctl_path), "%s/serve/control", p.child.home);
    FILE *f = fopen(ctl_path, "rb");
#endif
    if (!f) return -1;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';

    int fmt = 0, pid = 0;
    char secret[256];
    if (!mw_json_get_int(buf, "format", &fmt) || fmt != 1 ||
        !mw_json_get_int(buf, "pid", &pid) || pid != p.child.pid ||
        !mw_json_get_string(buf, "secret", secret, sizeof(secret))) {
        return -1;
    }

    mw_buf_t resp;
    mw_buf_init(&resp);
    int rc = mw_http_get_json(p.child.port, "/api/update/control", "X-Markitai-Control", secret, 1000, &resp);
    int waiting = 0;
    bool ok = (rc == 0 && resp.data && mw_json_get_int(resp.data, "waiting_jobs", &waiting) && waiting >= 0);
    mw_buf_free(&resp);
    if (!ok) return -1;
    if (out_n) *out_n = waiting;
    return 0;
}

void mw_sidecar_destroy(mw_sidecar_t *sc) {
    if (!sc) return;
    mw_atomic_store(&sc->cancel_prepare, 1);
    if (sc->started) {
        mw_sidecar_stop(sc, MW_STOP_NOW);
        if (!mw_sidecar_wait_done(sc, MW_KILL_GRACE_MS + 1000)) {
            /* Force-kill any tracked children so wait threads unblock and the
             * supervisor loop can finish cleanly without hanging on join. */
            mw_mutex_lock(&sc->mu);
            mw_phase_t cur = sc->phase;
            mw_mutex_unlock(&sc->mu);
            int pids[2] = { cur.stopping_pid, cur.child.pid };
            for (int i = 0; i < 2; i++) {
                if (pids[i] > 0) {
#ifdef _WIN32
                    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)pids[i]);
                    if (h) {
                        TerminateProcess(h, 1);
                        CloseHandle(h);
                    }
#else
                    (void)kill(-pids[i], SIGKILL);
                    (void)kill(pids[i], SIGKILL);
#endif
                }
            }
            (void)mw_sidecar_wait_done(sc, 2000);
        }
#ifdef _WIN32
        if (sc->run_thread) {
            /* Confirm the supervisor thread has fully exited before touching
             * sc->procs or destroying synchronization primitives / freeing sc. */
            if (WaitForSingleObject(sc->run_thread, 5000) != WAIT_OBJECT_0) {
                mw_sidecar_stop(sc, MW_STOP_NOW);
                WaitForSingleObject(sc->run_thread, INFINITE);
            }
            CloseHandle(sc->run_thread);
            sc->run_thread = NULL;
        }
#else
        pthread_join(sc->run_thread, NULL);
#endif
    }
    for (size_t i = 0; i < sc->proc_count; i++) {
#ifdef _WIN32
        if (sc->procs[i].stdin_w != INVALID_HANDLE_VALUE) CloseHandle(sc->procs[i].stdin_w);
        if (sc->procs[i].ps) {
            proc_state_t *ps = sc->procs[i].ps;
            mw_atomic_store(&ps->cancelled, 1);
            mw_mutex_lock(&ps->mu);
            if (!ps->reaped && ps->hproc) {
                TerminateProcess(ps->hproc, 1);
            }
            mw_mutex_unlock(&ps->mu);
            proc_state_release(ps);
            sc->procs[i].ps = NULL;
        }
#else
        if (sc->procs[i].stdin_w >= 0) close(sc->procs[i].stdin_w);
        if (sc->procs[i].ps) {
            proc_state_t *ps = sc->procs[i].ps;
            mw_atomic_store(&ps->cancelled, 1);
            mw_mutex_lock(&ps->mu);
            if (!ps->reaped && ps->pid > 0) {
                (void)kill(-ps->pid, SIGKILL);
                (void)kill(ps->pid, SIGKILL);
            }
            mw_mutex_unlock(&ps->mu);
            proc_state_release(ps);
            sc->procs[i].ps = NULL;
        }
#endif
    }
    sc->proc_count = 0;

    mw_mutex_lock(&sc->mu);
    while (sc->active_workers > 0) {
        mw_cond_wait(&sc->workers_cond, &sc->mu);
    }
    mw_mutex_unlock(&sc->mu);

    mw_env_free(&sc->base_env);
    mw_env_free(&sc->env);
    mw_mutex_destroy(&sc->mu);
    mw_cond_destroy(&sc->ev_cond);
    mw_cond_destroy(&sc->done_cond);
    mw_cond_destroy(&sc->workers_cond);
    free(sc);
}

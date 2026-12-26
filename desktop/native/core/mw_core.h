#ifndef MW_CORE_H
#define MW_CORE_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef _CRT_NONSTDC_NO_DEPRECATE
#define _CRT_NONSTDC_NO_DEPRECATE
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <process.h>
#else
#include <pthread.h>
#include <stdatomic.h>
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define MW_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define MW_PRINTF_FMT(fmt_idx, arg_idx)
#endif

/* ---- Cross-platform synchronization, atomics, threads & paths ---- */
#ifdef _WIN32
typedef CRITICAL_SECTION mw_mutex_t;
typedef CONDITION_VARIABLE mw_cond_t;
typedef HANDLE mw_thread_t;
typedef volatile LONG mw_atomic_int_t;

static inline void mw_mutex_init(mw_mutex_t *m) { InitializeCriticalSection(m); }
static inline void mw_mutex_destroy(mw_mutex_t *m) { DeleteCriticalSection(m); }
static inline void mw_mutex_lock(mw_mutex_t *m) { EnterCriticalSection(m); }
static inline void mw_mutex_unlock(mw_mutex_t *m) { LeaveCriticalSection(m); }

static inline void mw_cond_init(mw_cond_t *c) { InitializeConditionVariable(c); }
static inline void mw_cond_destroy(mw_cond_t *c) { (void)c; }
static inline void mw_cond_signal(mw_cond_t *c) { WakeConditionVariable(c); }
static inline void mw_cond_broadcast(mw_cond_t *c) { WakeAllConditionVariable(c); }
static inline void mw_cond_wait(mw_cond_t *c, mw_mutex_t *m) {
    (void)SleepConditionVariableCS(c, m, INFINITE);
}
static inline bool mw_cond_timedwait_ms(mw_cond_t *c, mw_mutex_t *m, int timeout_ms) {
    DWORD ms = timeout_ms > 0 ? (DWORD)timeout_ms : 1;
    return SleepConditionVariableCS(c, m, ms) != 0;
}

static inline void mw_atomic_init(mw_atomic_int_t *a, int v) { InterlockedExchange(a, (LONG)v); }
static inline int mw_atomic_load(const mw_atomic_int_t *a) {
    return (int)InterlockedCompareExchange((volatile LONG *)a, 0, 0);
}
static inline void mw_atomic_store(mw_atomic_int_t *a, int v) { InterlockedExchange(a, (LONG)v); }
static inline int mw_atomic_fetch_add(mw_atomic_int_t *a, int d) {
    return (int)InterlockedExchangeAdd(a, (LONG)d);
}
static inline int mw_atomic_fetch_sub(mw_atomic_int_t *a, int d) {
    return (int)InterlockedExchangeAdd(a, -(LONG)d);
}

static inline int64_t mw_now_ms(void) { return (int64_t)GetTickCount64(); }
static inline void mw_sleep_ms(int ms) { if (ms > 0) Sleep((DWORD)ms); }

/* UTF-8 <-> UTF-16 helpers (implemented in mw_memory.c). */
wchar_t *mw_utf8_to_wide(const char *s);
char *mw_wide_to_utf8(const wchar_t *w);
void mw_winsock_init(void);
#else
typedef pthread_mutex_t mw_mutex_t;
typedef pthread_cond_t mw_cond_t;
typedef pthread_t mw_thread_t;
typedef _Atomic int mw_atomic_int_t;

static inline void mw_mutex_init(mw_mutex_t *m) { pthread_mutex_init(m, NULL); }
static inline void mw_mutex_destroy(mw_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void mw_mutex_lock(mw_mutex_t *m) { pthread_mutex_lock(m); }
static inline void mw_mutex_unlock(mw_mutex_t *m) { pthread_mutex_unlock(m); }

static inline void mw_cond_init(mw_cond_t *c) { pthread_cond_init(c, NULL); }
static inline void mw_cond_destroy(mw_cond_t *c) { pthread_cond_destroy(c); }
static inline void mw_cond_signal(mw_cond_t *c) { pthread_cond_signal(c); }
static inline void mw_cond_broadcast(mw_cond_t *c) { pthread_cond_broadcast(c); }
static inline void mw_cond_wait(mw_cond_t *c, mw_mutex_t *m) { pthread_cond_wait(c, m); }

static inline void mw_atomic_init(mw_atomic_int_t *a, int v) { atomic_init(a, v); }
static inline int mw_atomic_load(const mw_atomic_int_t *a) { return atomic_load(a); }
static inline void mw_atomic_store(mw_atomic_int_t *a, int v) { atomic_store(a, v); }
static inline int mw_atomic_fetch_add(mw_atomic_int_t *a, int d) { return atomic_fetch_add(a, d); }
static inline int mw_atomic_fetch_sub(mw_atomic_int_t *a, int d) { return atomic_fetch_sub(a, d); }
#endif

static inline bool mw_is_abs_path(const char *p) {
    if (!p || !p[0]) return false;
#ifdef _WIN32
    if (((p[0] >= 'A' && p[0] <= 'Z') || (p[0] >= 'a' && p[0] <= 'z')) && p[1] == ':' &&
        (p[2] == '\\' || p[2] == '/')) {
        return true;
    }
    if ((p[0] == '\\' && p[1] == '\\') || p[0] == '/') return true;
    return false;
#else
    return p[0] == '/';
#endif
}

/* ---- Dynamic string/byte buffer ---- */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} mw_buf_t;

void mw_buf_init(mw_buf_t *b);
void mw_buf_free(mw_buf_t *b);
bool mw_buf_reserve(mw_buf_t *b, size_t extra);
bool mw_buf_append(mw_buf_t *b, const char *s, size_t n);
bool mw_buf_append_str(mw_buf_t *b, const char *s);
bool mw_buf_append_char(mw_buf_t *b, char c);
bool mw_buf_append_fmt(mw_buf_t *b, const char *fmt, ...) MW_PRINTF_FMT(2, 3);
bool mw_buf_append_html_escaped(mw_buf_t *b, const char *s);
bool mw_buf_append_json_escaped(mw_buf_t *b, const char *s);
char *mw_buf_detach(mw_buf_t *b);

/* ---- Constants ---- */
#define MW_CLI_PORT 3600
#define MW_FIRST_PORT 23600
#define MW_FIRST_PORTS 100
#define MW_READY_TIMEOUT_SEC 60
#define MW_IDLE_STOP_MS 5000
#define MW_KILL_GRACE_MS 5000
#define MW_STARTING_GRACE_MS 150
#define MW_LOGIN_TIMEOUT_SEC 10
#define MW_TAIL_BYTES 4096
#define MW_MIN_WIDTH 480
#define MW_MIN_HEIGHT 300
#define MW_START_WIDTH 1280
#define MW_START_HEIGHT 860
#define MW_EXIT_RUNNING 2
#define MW_TOKEN_HEX_LEN 64

#define MW_OPEN_RETRY "markitai-web:retry"
#define MW_OPEN_STOP_NOW "markitai-web:stop-now"
#define MW_OPEN_SHOW_LOG "markitai-web:show-log"
#define MW_OPEN_PRINT_PREFIX "markitai-web:print?"

/* ---- Lifecycle FSM (exact parity with desktop/web/lifecycle.go) ---- */
typedef enum {
    MW_PHASE_PREPARING = 0,
    MW_PHASE_STARTING,
    MW_PHASE_READY,
    MW_PHASE_FAILED,
    MW_PHASE_STOPPING,
    MW_PHASE_STOPPED
} mw_phase_kind_t;

typedef enum {
    MW_CAUSE_NONE = 0,
    MW_CAUSE_EXITED,
    MW_CAUSE_NOT_READY,
    MW_CAUSE_NO_PROGRAM,
    MW_CAUSE_SPAWN_FAILED
} mw_cause_kind_t;

typedef enum {
    MW_STOP_WHEN_DONE = 0,
    MW_STOP_NOW
} mw_stop_mode_t;

typedef struct {
    int pid;
    uint16_t port;
    char token[MW_TOKEN_HEX_LEN + 1];
    char home[1024];
} mw_child_t;

typedef struct {
    mw_cause_kind_t kind;
    int exit_code;
    char signal_name[32];
    char detail[1024]; /* path for NoProgram, err for SpawnFailed */
} mw_cause_t;

typedef struct {
    mw_phase_kind_t kind;
    int dying_pid;       /* Preparing / Failed */
    int stopping_pid;    /* Stopping */
    mw_stop_mode_t mode; /* Stopping */
    mw_child_t child;    /* Starting / Ready */
    mw_cause_t cause;    /* Failed */
    char tail[MW_TAIL_BYTES + 1]; /* Failed */
} mw_phase_t;

typedef enum {
    MW_EV_PREPARED = 0,
    MW_EV_SPAWNED,
    MW_EV_SPAWN_FAILED,
    MW_EV_READY,
    MW_EV_NOT_READY,
    MW_EV_EXITED,
    MW_EV_RETRY,
    MW_EV_STOP
} mw_event_kind_t;

typedef struct {
    mw_event_kind_t kind;
    int pid;
    mw_child_t child;
    mw_cause_t cause;
    mw_stop_mode_t mode;
    char tail[MW_TAIL_BYTES + 1];
} mw_event_t;

typedef enum {
    MW_EFF_NONE = 0,
    MW_EFF_PREPARE,
    MW_EFF_SPAWN,
    MW_EFF_STOP,
    MW_EFF_REMEMBER
} mw_effect_kind_t;

typedef struct {
    mw_effect_kind_t kind;
    int pid;
    mw_stop_mode_t mode;
    uint16_t port;
} mw_effect_t;

void mw_phase_start(mw_phase_t *out_phase, mw_effect_t *out_effect);
void mw_phase_next(const mw_phase_t *cur, const mw_event_t *ev, mw_phase_t *out_phase, mw_effect_t *out_effect);
bool mw_phase_equal(const mw_phase_t *a, const mw_phase_t *b);
void mw_child_origin(const mw_child_t *c, char *buf, size_t cap);
void mw_ready_url(const mw_child_t *c, char *buf, size_t cap);

/* ---- Quit Gate (exact parity with desktop/web/main.go) ---- */
typedef enum {
    MW_GATE_LEAVE = 0,
    MW_GATE_DRAIN,
    MW_GATE_ASK,
    MW_GATE_FOCUS,
    MW_GATE_WAIT
} mw_gate_t;

typedef struct {
    int n;
    bool known;
} mw_busy_t;

typedef int (*mw_unfinished_fn)(void *ctx, int *out_n);

mw_gate_t mw_quit_gate(const mw_phase_t *p, bool asking, bool ending,
                       mw_unfinished_fn unfinished, void *ctx, mw_busy_t *out_busy);

/* ---- Routing & Requests (exact parity with desktop/web/window.go & view.go) ---- */
typedef enum {
    MW_REQ_DENIED = 0,
    MW_REQ_EXTERNAL,
    MW_REQ_PRINT,
    MW_REQ_RETRY,
    MW_REQ_STOP_NOW,
    MW_REQ_SHOW_LOG
} mw_req_t;

mw_req_t mw_route(const char *raw, const char *open_print);
bool mw_stays(const mw_phase_t *p, const char *raw);
bool mw_origin(const char *raw, char *out, size_t cap);
size_t mw_offers(const mw_phase_t *p, mw_req_t out[4]);
bool mw_phase_offers(const mw_phase_t *p, mw_req_t req);
void mw_window_title(const char *page_title, char *out, size_t cap);
void mw_file_name(const char *title, char *out, size_t cap);
void mw_fit_size(int width, int height, int area_w, int area_h, int *out_w, int *out_h);
bool mw_format_ext_matches(const char *suggested_ext, const char *chosen_ext);
const char *mw_format_label(const char *ext_no_dot);

/* ---- Release updater helpers (SHA256SUMS & version safety) ---- */
bool mw_safe_version_str(const char *ver);
bool mw_sha256sums_find(const char *sums, const char *asset_name, char out_hex[65]);
bool mw_sha256_hex_equal(const char *a, const char *b);

/* ---- Localization (en, zh, ja) ---- */
typedef enum {
    MW_LANG_EN = 0,
    MW_LANG_ZH,
    MW_LANG_JA
} mw_lang_t;

typedef struct {
    mw_lang_t id;
    const char *lang_code; /* "en", "zh", "ja" */
    const char *html_tag;  /* "en", "zh-CN", "ja" */
    const char *locale_tag; /* "en", "zh-Hans", "ja" */

    const char *starting;
    const char *exited_title;
    const char *exited_hint;
    const char *not_ready_title;
    const char *no_program_title;
    const char *spawn_title;
    const char *stopping_title;
    const char *stopping_body;
    const char *stopping_now;
    const char *retry;
    const char *show_log;
    const char *stop_now;

    const char *quit_detail;
    const char *quit_when_done;
    const char *stop_and_quit;
    const char *cancel;

    const char *save_failed;
    const char *download_failed;
    const char *exists_detail;
    const char *replace;

    /* Context menu item labels */
    const char *ctx_undo;
    const char *ctx_redo;
    const char *ctx_cut;
    const char *ctx_copy;
    const char *ctx_paste;
    const char *ctx_paste_match;
    const char *ctx_delete;
    const char *ctx_select_all;
    const char *ctx_emoji;

    /* macOS Menu Bar labels */
    const char *menu_about_fmt;      /* "About %s" */
    const char *menu_check_updates;  /* "Check for Updates…" */
    const char *menu_services;
    const char *menu_hide_fmt;       /* "Hide %s" */
    const char *menu_hide_others;
    const char *menu_show_all;
    const char *menu_quit_fmt;       /* "Quit %s" */
    const char *menu_edit;
    const char *menu_find;
    const char *menu_find_next;
    const char *menu_find_prev;
    const char *menu_view;
    const char *menu_actual_size;
    const char *menu_zoom_in;
    const char *menu_zoom_out;
    const char *menu_fullscreen;
    const char *menu_window;
    const char *menu_minimize;
    const char *menu_zoom;
    const char *menu_close_window;
    const char *menu_bring_all;

    /* Native fallback update alerts & updater errors */
    const char *update_available_fmt; /* "New version %s" */
    const char *update_latest_fmt;    /* "Already on the latest version %s" */
    const char *update_offline_fmt;   /* "Can't reach %s" */
    const char *update_release_notes;
    const char *update_ok;
    const char *update_now;
    const char *update_download;
    const char *update_ready_fmt;
    const char *update_ready_detail;
    const char *update_restart_now;
    const char *update_later;
    const char *update_downloaded_fmt;
    const char *update_downloaded_detail;
    const char *update_failed_title;
    const char *update_err_download;
    const char *update_err_checksum;
    const char *update_err_mount;
    const char *update_err_verify;
    const char *update_err_install;

    /* Interactive browser relay pane */
    const char *relay_title;
    const char *relay_extract;
    const char *relay_extract_short;
    const char *relay_extracting;
    const char *relay_import_cookies;
    const char *relay_close;
    const char *relay_back;
    const char *relay_forward;
    const char *relay_reload;
    const char *relay_more;
    const char *relay_open_external;
    const char *relay_verify_hint;
    const char *relay_invalid_url;
    const char *relay_extract_failed;
    const char *relay_extract_empty;
    const char *relay_extract_too_large;
} mw_texts_t;

const mw_texts_t *mw_texts_for(mw_lang_t lang);
mw_lang_t mw_workbench_lang(const char *tag);
bool mw_parse_lang_exact(const char *s, mw_lang_t *out);

void mw_fmt_exited_body(const mw_texts_t *t, const mw_cause_t *c, char *out, size_t cap);
void mw_fmt_not_ready_body(const mw_texts_t *t, int seconds, char *out, size_t cap);
void mw_fmt_no_program_body(const mw_texts_t *t, const char *path, char *out, size_t cap);
void mw_fmt_unfinished(const mw_texts_t *t, mw_busy_t b, char *out, size_t cap);
void mw_fmt_exists(const mw_texts_t *t, const char *name, char *out, size_t cap);
void mw_fmt_login_env_failed(const mw_texts_t *t, const char *reason, char *out, size_t cap);

/* ---- View / Status HTML Renderer ---- */
typedef struct {
    char *url;  /* heap-allocated if Ready, else NULL */
    char *html; /* heap-allocated if status page, else NULL */
} mw_page_t;

void mw_render_page(const mw_phase_t *p, const mw_texts_t *t, int paint, mw_page_t *out);
void mw_page_free(mw_page_t *p);

/* ---- Look & Zoom & Preload ---- */
typedef enum {
    MW_THEME_SYSTEM = 0,
    MW_THEME_LIGHT,
    MW_THEME_DARK
} mw_theme_t;

typedef struct {
    bool has_lang;
    mw_lang_t lang;
    mw_theme_t theme;
} mw_look_t;

typedef struct {
    char doc[64];
    int n;
    char retired[32][64];
    size_t retired_count;
} mw_reports_t;

mw_look_t mw_look_of(const char *lang, const char *theme);
const char *mw_theme_name(mw_theme_t theme);
mw_theme_t mw_theme_parse(const char *s);
void mw_reports_init(mw_reports_t *r);
bool mw_reports_newer(mw_reports_t *r, const char *doc, int n);
double mw_next_zoom(double f, bool up);
typedef struct {
    double n;
} mw_wheel_t;
int mw_wheel_add_linux(mw_wheel_t *w, double delta);
const char *mw_toolkit_language(const char *locale_tag);
char *mw_build_preload_script(const char *open_print);
char *mw_build_preload_script_linux(const char *open_print);
char *mw_build_preload_script_windows(const char *open_print);

/* ---- Minimal JSON helpers ---- */
bool mw_json_get_string(const char *json, const char *key, char *out, size_t cap);
bool mw_json_get_int(const char *json, const char *key, int *out);
bool mw_json_get_bool(const char *json, const char *key, bool *out);
bool mw_json_parse_string_array(const char *json, const char *key, char ***out_items, size_t *out_count);
void mw_strv_free(char **items, size_t count);

/* ---- Memory (web.json) ---- */
typedef struct {
    uint16_t port;
    mw_theme_t theme;
} mw_mem_data_t;

typedef struct {
    char path[1024];
    mw_mutex_t mu;
    mw_mutex_t saving;
    mw_mem_data_t cur;
    mw_mem_data_t saved;
} mw_memory_t;

void mw_memory_open(mw_memory_t *m, const char *path);
void mw_memory_destroy(mw_memory_t *m);
mw_mem_data_t mw_memory_get(mw_memory_t *m);
void mw_memory_set_port(mw_memory_t *m, uint16_t port);
void mw_memory_set_theme(mw_memory_t *m, mw_theme_t theme);
int mw_memory_save(mw_memory_t *m);

/* ---- Port & Crypto Token ---- */
bool mw_new_token(char out[MW_TOKEN_HEX_LEN + 1]);
bool mw_port_free(uint16_t port);
uint16_t mw_pick_port(uint16_t remembered);

/* ---- Environment (Unix login shell + env-cache.json + childEnv) ---- */
typedef struct {
    char **items;
    size_t count;
} mw_env_t;

void mw_env_free(mw_env_t *e);
void mw_env_snapshot(mw_env_t *out);
void mw_env_clone(const mw_env_t *src, mw_env_t *out);
const char *mw_env_get(const mw_env_t *e, const char *key);
bool mw_has_terminal(void);
void mw_markitai_home(const mw_env_t *env, const char *user_home, char *out, size_t cap);
bool mw_parse_login_env(const char *data, size_t len, const char *marker, mw_env_t *out, char *err_buf, size_t err_cap);
void mw_build_child_env(const mw_env_t *login, const char *token, const char *lang_code,
                        const char *home, mw_env_t *out);
void mw_build_fallback_env(mw_env_t *out);
void mw_build_fallback_env_from(const mw_env_t *base_env, mw_env_t *out);
typedef void (*mw_app_env_cb)(const char *key, const char *orig_value, bool had_orig, void *ctx);
void mw_app_env_note(const char *key);
void mw_app_env_set(const char *key, const char *value);
void mw_app_env_for_each(mw_app_env_cb cb, void *ctx);

bool mw_resolve_cached_login_env(const mw_env_t *base_env, const char *cache_path,
                                 const mw_atomic_int_t *cancel_flag,
                                 mw_env_t *out, char *err_buf, size_t err_cap);

/* ---- Loopback HTTP/1.1 client & readiness proof ---- */
int mw_http_get_json(uint16_t port, const char *path, const char *header_name,
                     const char *header_val, int timeout_ms, mw_buf_t *out_body);
int mw_http_get_header(uint16_t port, const char *path, const char *req_header_name,
                       const char *req_header_val, const char *resp_header_name,
                       int timeout_ms, int *out_status, char *out_val, size_t out_cap);
void mw_sha256_hex(const uint8_t *data, size_t len, char out_hex[65]);
void mw_ready_proof(const char *token, const char *challenge, char out_hex[65]);

/* ---- Log tail & redaction ---- */
void mw_log_tail_format(const char *data, size_t len, bool cut, const char *token, char *out, size_t cap);

/* ---- Sidecar readiness protocol ---- */
bool mw_parse_ready_signal(const char *buf, size_t len, uint16_t expected_port);

/* ---- Sidecar supervisor ---- */
typedef struct mw_sidecar mw_sidecar_t;
typedef void (*mw_phase_cb)(const mw_phase_t *phase, void *ctx);
typedef const mw_texts_t *(*mw_texts_cb)(void *ctx);

typedef struct {
    const char *program;
    const char *log_path;
    const char *env_cache_path;
    const mw_env_t *base_env; /* optional main-thread env snapshot; snapshotted in mw_sidecar_new if NULL */
    mw_memory_t *memory;
    mw_texts_cb texts_fn;
    void *texts_ctx;
    mw_phase_cb show_fn;
    void *show_ctx;
    int ready_timeout_sec; /* 0 -> MW_READY_TIMEOUT_SEC */
} mw_sidecar_cfg_t;

mw_sidecar_t *mw_sidecar_new(const mw_sidecar_cfg_t *cfg);
void mw_sidecar_start(mw_sidecar_t *sc);
void mw_sidecar_retry(mw_sidecar_t *sc);
void mw_sidecar_stop(mw_sidecar_t *sc, mw_stop_mode_t mode);
mw_phase_t mw_sidecar_phase(mw_sidecar_t *sc);
bool mw_sidecar_wait_done(mw_sidecar_t *sc, int timeout_ms);
int mw_sidecar_unfinished(mw_sidecar_t *sc, int *out_n);
void mw_sidecar_destroy(mw_sidecar_t *sc);

/* ---- Single-instance lock & IPC (--is-running / --quit-now / focus) ---- */
typedef enum {
    MW_INST_FOCUS = 0,
    MW_INST_QUIT_NOW,
    MW_INST_IS_RUNNING
} mw_inst_cmd_t;

typedef void (*mw_inst_cb)(mw_inst_cmd_t cmd, void *ctx);

typedef struct mw_instance mw_instance_t;

/* Tries to acquire the single-instance lock under lock_dir.
 * If already held by another instance: sends cmd to it and returns NULL (setting *out_already_running = true).
 * If acquired: returns handle (and starts listener thread once mw_instance_listen is called). */
mw_instance_t *mw_instance_acquire(const char *lock_dir, mw_inst_cmd_t cmd_if_held, bool *out_already_running);
void mw_instance_listen(mw_instance_t *inst, mw_inst_cb cb, void *ctx);
void mw_instance_release(mw_instance_t *inst);

/* ---- Filesystem utilities ---- */
int mw_mkdir_p(const char *path, uint32_t mode);
void mw_user_home(char *out, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* MW_CORE_H */

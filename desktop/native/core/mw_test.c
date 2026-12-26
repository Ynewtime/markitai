#include "mw_core.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
static void test_make_temp_dir(const char *tag, char *out, size_t cap) {
    char base[512];
    DWORD n = GetTempPathA((DWORD)sizeof(base), base);
    assert(n > 0 && n < sizeof(base));
    snprintf(out, cap, "%s%s-%lu-%llu", base, tag, (unsigned long)GetCurrentProcessId(),
             (unsigned long long)GetTickCount64());
    assert(mw_mkdir_p(out, 0700) == 0);
}
static void test_rm_file(const char *p) { DeleteFileA(p); }
static void test_rm_dir(const char *p) { RemoveDirectoryA(p); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
static void test_make_temp_dir(const char *tag, char *out, size_t cap) {
    char tmpl[256];
    snprintf(tmpl, sizeof(tmpl), "/tmp/%s-XXXXXX", tag);
    char *d = mkdtemp(tmpl);
    assert(d != NULL);
    snprintf(out, cap, "%s", d);
}
static void test_rm_file(const char *p) { unlink(p); }
static void test_rm_dir(const char *p) { rmdir(p); }
#endif

static int tests_run = 0;

#define TEST(name) static void test_##name(void)
#define RUN(name) do { test_##name(); tests_run++; } while (0)

static int fake_unfinished_0(void *ctx, int *out_n) { (void)ctx; *out_n = 0; return 0; }
static int fake_unfinished_3(void *ctx, int *out_n) { (void)ctx; *out_n = 3; return 0; }
static int fake_unfinished_err(void *ctx, int *out_n) { (void)ctx; *out_n = 0; return -1; }

TEST(lifecycle_happy_and_retry) {
    mw_phase_t p, np;
    mw_effect_t eff;
    mw_phase_start(&p, &eff);
    assert(p.kind == MW_PHASE_PREPARING && p.dying_pid == 0);
    assert(eff.kind == MW_EFF_PREPARE);

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_PREPARED;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_PREPARING);
    assert(eff.kind == MW_EFF_SPAWN);
    p = np;

    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_SPAWNED;
    ev.child.pid = 42;
    ev.child.port = 23601;
    snprintf(ev.child.token, sizeof(ev.child.token), "abc");
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_STARTING && np.child.pid == 42);
    assert(eff.kind == MW_EFF_NONE);
    p = np;

    /* Stale PID ignored */
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_READY;
    ev.pid = 99;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_STARTING);

    /* Matching PID ready */
    ev.pid = 42;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_READY && np.child.port == 23601);
    assert(eff.kind == MW_EFF_REMEMBER && eff.port == 23601);
    p = np;

    /* Stop WhenDone -> escalate to Now -> Exited -> Stopped */
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_STOP;
    ev.mode = MW_STOP_WHEN_DONE;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_STOPPING && np.mode == MW_STOP_WHEN_DONE && np.stopping_pid == 42);
    assert(eff.kind == MW_EFF_STOP && eff.pid == 42 && eff.mode == MW_STOP_WHEN_DONE);
    p = np;

    ev.mode = MW_STOP_NOW;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_STOPPING && np.mode == MW_STOP_NOW);
    assert(eff.kind == MW_EFF_STOP && eff.mode == MW_STOP_NOW);
    p = np;

    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_EXITED;
    ev.pid = 42;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_STOPPED);
}

TEST(lifecycle_not_ready_and_dying_retry) {
    mw_phase_t p, np;
    mw_effect_t eff;
    memset(&p, 0, sizeof(p));
    p.kind = MW_PHASE_STARTING;
    p.child.pid = 100;

    mw_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_NOT_READY;
    ev.pid = 100;
    snprintf(ev.tail, sizeof(ev.tail), "timeout log");
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_FAILED && np.cause.kind == MW_CAUSE_NOT_READY && np.dying_pid == 100);
    assert(eff.kind == MW_EFF_STOP && eff.pid == 100 && eff.mode == MW_STOP_NOW);
    p = np;

    /* Retry while dying waits for dying to exit */
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_RETRY;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_PREPARING && np.dying_pid == 100);
    assert(eff.kind == MW_EFF_NONE);
    p = np;

    /* Stop during STARTING must escalate to bounded MW_STOP_NOW so a hung child never stalls quit */
    {
        mw_phase_t sp, snp;
        mw_effect_t seff;
        memset(&sp, 0, sizeof(sp));
        sp.kind = MW_PHASE_STARTING;
        sp.child.pid = 77;
        mw_event_t sev;
        memset(&sev, 0, sizeof(sev));
        sev.kind = MW_EV_STOP;
        sev.mode = MW_STOP_WHEN_DONE;
        mw_phase_next(&sp, &sev, &snp, &seff);
        assert(snp.kind == MW_PHASE_STOPPING && snp.mode == MW_STOP_NOW && snp.stopping_pid == 77);
        assert(seff.kind == MW_EFF_STOP && seff.pid == 77 && seff.mode == MW_STOP_NOW);
    }

    /* Dying exits -> spawns immediately */
    memset(&ev, 0, sizeof(ev));
    ev.kind = MW_EV_EXITED;
    ev.pid = 100;
    mw_phase_next(&p, &ev, &np, &eff);
    assert(np.kind == MW_PHASE_PREPARING && np.dying_pid == 0);
    assert(eff.kind == MW_EFF_SPAWN);
}

TEST(quit_gate) {
    mw_phase_t p;
    mw_busy_t b;
    memset(&p, 0, sizeof(p));
    p.kind = MW_PHASE_STOPPED;
    assert(mw_quit_gate(&p, false, false, fake_unfinished_3, NULL, &b) == MW_GATE_LEAVE);

    p.kind = MW_PHASE_STOPPING;
    assert(mw_quit_gate(&p, false, false, fake_unfinished_0, NULL, &b) == MW_GATE_FOCUS);
    assert(mw_quit_gate(&p, false, true, fake_unfinished_0, NULL, &b) == MW_GATE_WAIT);

    p.kind = MW_PHASE_READY;
    assert(mw_quit_gate(&p, false, false, fake_unfinished_0, NULL, &b) == MW_GATE_DRAIN);
    assert(mw_quit_gate(&p, false, false, fake_unfinished_3, NULL, &b) == MW_GATE_ASK);
    assert(b.known && b.n == 3);
    assert(mw_quit_gate(&p, false, false, fake_unfinished_err, NULL, &b) == MW_GATE_ASK);
    assert(!b.known);
    assert(mw_quit_gate(&p, true, false, fake_unfinished_0, NULL, &b) == MW_GATE_FOCUS);
}

TEST(routing_and_titles_and_filenames) {
    const char *print_url = "markitai-web:print?secret123";
    assert(mw_route(print_url, print_url) == MW_REQ_PRINT);
    assert(mw_route("markitai-web:print?wrong", print_url) == MW_REQ_DENIED);
    assert(mw_route(MW_OPEN_RETRY, print_url) == MW_REQ_RETRY);
    assert(mw_route(MW_OPEN_STOP_NOW, print_url) == MW_REQ_STOP_NOW);
    assert(mw_route(MW_OPEN_SHOW_LOG, print_url) == MW_REQ_SHOW_LOG);
    assert(mw_route("https://example.com/a", print_url) == MW_REQ_EXTERNAL);
    assert(mw_route("http://127.0.0.1:9999/x", print_url) == MW_REQ_EXTERNAL);
    assert(mw_route("mailto:hi@example.com", print_url) == MW_REQ_EXTERNAL);
    assert(mw_route("javascript:alert(1)", print_url) == MW_REQ_DENIED);
    assert(mw_route("file:///etc/passwd", print_url) == MW_REQ_DENIED);

    char orig[128];
    assert(mw_origin("http://127.0.0.1:23600/jobs?a=1#b", orig, sizeof(orig)));
    assert(strcmp(orig, "http://127.0.0.1:23600") == 0);
    assert(mw_origin("blob:http://127.0.0.1:23600/uuid-1", orig, sizeof(orig)));
    assert(strcmp(orig, "http://127.0.0.1:23600") == 0);

    mw_phase_t p;
    memset(&p, 0, sizeof(p));
    p.kind = MW_PHASE_READY;
    p.child.port = 23600;
    assert(mw_stays(&p, "http://127.0.0.1:23600/settings"));
    assert(mw_stays(&p, "blob:http://127.0.0.1:23600/123"));
    assert(!mw_stays(&p, "http://127.0.0.1:23601/"));
    assert(!mw_stays(&p, "about:blank"));
    p.kind = MW_PHASE_STARTING;
    assert(mw_stays(&p, "about:blank"));
    assert(!mw_stays(&p, "http://127.0.0.1:23600/"));

    char title[128];
    mw_window_title("", title, sizeof(title));
    assert(strcmp(title, "Markitai") == 0);
    mw_window_title("Convert \xC2\xB7 Markitai", title, sizeof(title));
    assert(strcmp(title, "Convert \xC2\xB7 Markitai") == 0);
    mw_window_title("Doc", title, sizeof(title));
    assert(strcmp(title, "Doc \xC2\xB7 Markitai") == 0);

    char fn[256];
    mw_file_name("a/b:c*d?e\"f<g>h|i", fn, sizeof(fn));
    assert(strcmp(fn, "a-b-c-d-e-f-g-h-i") == 0);
    mw_file_name("  ...  ", fn, sizeof(fn));
    assert(strcmp(fn, "Markitai") == 0);

    int w = 0, h = 0;
    mw_fit_size(1280, 860, 1280, 800, &w, &h);
    assert(w == 1280 && h == 800);
    mw_fit_size(1280, 860, 300, 200, &w, &h);
    assert(w == MW_MIN_WIDTH && h == MW_MIN_HEIGHT);

    assert(mw_format_ext_matches(".md", ".markdown"));
    assert(mw_format_ext_matches(".md", ".MD"));
    assert(!mw_format_ext_matches(".pdf", ".txt"));
}

TEST(render_status_and_escaping) {
    mw_phase_t p;
    memset(&p, 0, sizeof(p));
    p.kind = MW_PHASE_FAILED;
    p.cause.kind = MW_CAUSE_EXITED;
    p.cause.exit_code = 1;
    snprintf(p.tail, sizeof(p.tail), "<script>alert(\"x\")</script>");

    mw_page_t pg;
    mw_render_page(&p, mw_texts_for(MW_LANG_EN), 7, &pg);
    assert(pg.url == NULL && pg.html != NULL);
    assert(strstr(pg.html, "data-phase=\"failed\"") != NULL);
    assert(strstr(pg.html, "data-cause=\"exited\"") != NULL);
    assert(strstr(pg.html, "data-paint=\"7\"") != NULL);
    assert(strstr(pg.html, "&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt;") != NULL);
    assert(strstr(pg.html, MW_OPEN_RETRY) != NULL);
    assert(strstr(pg.html, MW_OPEN_SHOW_LOG) != NULL);
    mw_page_free(&pg);

    memset(&p, 0, sizeof(p));
    p.kind = MW_PHASE_READY;
    p.child.port = 23605;
    snprintf(p.child.token, sizeof(p.child.token), "deadbeef");
    mw_render_page(&p, mw_texts_for(MW_LANG_ZH), 8, &pg);
    assert(pg.html == NULL && pg.url != NULL);
    assert(strcmp(pg.url, "http://127.0.0.1:23605/#token=deadbeef") == 0);
    mw_page_free(&pg);
}

TEST(look_reports_and_zoom) {
    mw_reports_t r;
    mw_reports_init(&r);
    assert(mw_reports_newer(&r, "doc1", 1));
    assert(!mw_reports_newer(&r, "doc1", 1));
    assert(mw_reports_newer(&r, "doc1", 3));
    assert(!mw_reports_newer(&r, "doc1", 2));
    assert(mw_reports_newer(&r, "doc2", 1));
    assert(!mw_reports_newer(&r, "doc1", 99));

    assert(mw_workbench_lang("zh-Hans-CN") == MW_LANG_ZH);
    assert(mw_workbench_lang("ja-JP") == MW_LANG_JA);
    assert(mw_workbench_lang("fr-FR") == MW_LANG_EN);

    assert(fabs(mw_next_zoom(1.0, true) - 1.1) < 1e-6);
    assert(fabs(mw_next_zoom(1.0, false) - 0.9) < 1e-6);
    assert(fabs(mw_next_zoom(5.0, true) - 5.0) < 1e-6);
    assert(fabs(mw_next_zoom(0.25, false) - 0.25) < 1e-6);

    char *preload = mw_build_preload_script("markitai-web:print?tok");
    assert(preload != NULL);
    assert(strstr(preload, "markitai-web:print?tok") != NULL);
    assert(strstr(preload, "markitai.service-token") != NULL);
    assert(strstr(preload, "dataset.shell = \"macos\"") != NULL);
    assert(strstr(preload, "window.__mwPost") != NULL);
    free(preload);

    char *preload_lin = mw_build_preload_script_linux("markitai-web:print?tok2");
    assert(preload_lin != NULL);
    assert(strstr(preload_lin, "markitai-web:print?tok2") != NULL);
    assert(strstr(preload_lin, "markitai:drag") != NULL);
    assert(strstr(preload_lin, "full-screen") != NULL);
    assert(strstr(preload_lin, "dataset.shell = \"linux\"") != NULL);
    assert(strstr(preload_lin, "window.__mwPost") != NULL);
    assert(strstr(preload_lin, "data-zoom-owner") != NULL);
    free(preload_lin);

    char *preload_win = mw_build_preload_script_windows("markitai-web:print?tok3");
    assert(preload_win != NULL);
    assert(strstr(preload_win, "markitai-web:print?tok3") != NULL);
    assert(strstr(preload_win, "window.chrome.webview.postMessage") != NULL);
    assert(strstr(preload_win, "full-screen") != NULL);
    assert(strstr(preload_win, "dataset.shell = \"windows\"") != NULL);
    assert(strstr(preload_win, "window.__mwPost") != NULL);
    assert(strstr(preload_win, "data-zoom-owner") != NULL);
    assert(strstr(preload_win, "\"q\"") == NULL);
    free(preload_win);

    mw_wheel_t wh = {0};
    assert(mw_wheel_add_linux(&wh, 60.0) == 0);
    assert(mw_wheel_add_linux(&wh, 60.0) == 1);
    assert(mw_wheel_add_linux(&wh, -180.0) == -1);
    assert(mw_wheel_add_linux(&wh, -60.0) == 0);
    assert(mw_wheel_add_linux(&wh, 120.0) == 1);

    assert(strcmp(mw_toolkit_language("zh-Hans"), "zh_CN") == 0);
    assert(strcmp(mw_toolkit_language("zh-Hant"), "zh_TW") == 0);
    assert(strcmp(mw_toolkit_language("zh_HK"), "zh_TW") == 0);
    assert(strcmp(mw_toolkit_language("ja-JP"), "ja") == 0);
    assert(strcmp(mw_toolkit_language("en_US"), "en") == 0);
}

#ifdef _WIN32
typedef struct {
    wchar_t *wpath;
    HANDLE ready_ev;
} win_hold_ctx_t;

static unsigned __stdcall win_hold_reader_thread(void *arg) {
    win_hold_ctx_t *ctx = (win_hold_ctx_t *)arg;
    /* Open without FILE_SHARE_DELETE, matching MSVCRT/Python open("r"). */
    HANDLE h = CreateFileW(ctx->wpath, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    SetEvent(ctx->ready_ev);
    if (h != INVALID_HANDLE_VALUE) {
        Sleep(80);
        CloseHandle(h);
    }
    return 0;
}
#endif

TEST(json_and_memory) {
    const char *sample = "{\"format\":1,\"nested\":{\"port\":9999},\"port\":23601,\"supervised\":true,\"secret\":\"a\\\"b\\\\c\",\"env\":[\"A=1\",\"B=2\"]}";
    int fmt = 0, port = 0;
    bool sup = false;
    char secret[64];
    assert(mw_json_get_int(sample, "format", &fmt) && fmt == 1);
    assert(mw_json_get_int(sample, "port", &port) && port == 23601);
    /* Strict integer parsing rejects floats, trailing garbage, leading '+', and overflow. */
    assert(!mw_json_get_int("{\"n\":12abc}", "n", &fmt));
    assert(!mw_json_get_int("{\"n\":1.5}", "n", &fmt));
    assert(!mw_json_get_int("{\"n\":+5}", "n", &fmt));
    assert(!mw_json_get_int("{\"n\":-}", "n", &fmt));
    assert(!mw_json_get_int("{\"n\":99999999999999999999}", "n", &fmt));
    assert(mw_json_get_int("{\"n\":-42}", "n", &fmt) && fmt == -42);
    assert(mw_json_get_bool(sample, "supervised", &sup) && sup);
    assert(mw_json_get_string(sample, "secret", secret, sizeof(secret)));
    assert(strcmp(secret, "a\"b\\c") == 0);
    char **items = NULL;
    size_t count = 0;
    assert(mw_json_parse_string_array(sample, "env", &items, &count));
    assert(count == 2 && strcmp(items[0], "A=1") == 0 && strcmp(items[1], "B=2") == 0);
    mw_strv_free(items, count);

    char dir[512];
    test_make_temp_dir("mw-test-mem", dir, sizeof(dir));
    char path[600];
    snprintf(path, sizeof(path), "%s/web.json", dir);

    mw_memory_t m;
    mw_memory_open(&m, path);
    assert(mw_memory_get(&m).port == 0 && mw_memory_get(&m).theme == MW_THEME_SYSTEM);
    mw_memory_set_port(&m, 23611);
    mw_memory_set_theme(&m, MW_THEME_DARK);
    assert(mw_memory_save(&m) == 0);
    mw_memory_destroy(&m);

    mw_memory_open(&m, path);
    assert(mw_memory_get(&m).port == 23611 && mw_memory_get(&m).theme == MW_THEME_DARK);
    mw_memory_set_theme(&m, MW_THEME_SYSTEM);
    assert(mw_memory_save(&m) == 0);
    mw_memory_destroy(&m);

    mw_memory_open(&m, path);
    assert(mw_memory_get(&m).port == 23611 && mw_memory_get(&m).theme == MW_THEME_SYSTEM);
#ifdef _WIN32
    /* Replacing web.json while another reader briefly holds it without FILE_SHARE_DELETE must succeed. */
    {
        wchar_t *wpath = mw_utf8_to_wide(path);
        assert(wpath != NULL);
        HANDLE ev = CreateEventW(NULL, TRUE, FALSE, NULL);
        assert(ev != NULL);
        win_hold_ctx_t hctx = { .wpath = wpath, .ready_ev = ev };
        HANDLE th = (HANDLE)_beginthreadex(NULL, 0, win_hold_reader_thread, &hctx, 0, NULL);
        assert(th != NULL);
        WaitForSingleObject(ev, 2000);
        mw_memory_set_theme(&m, MW_THEME_LIGHT);
        assert(mw_memory_save(&m) == 0);
        WaitForSingleObject(th, 2000);
        CloseHandle(th);
        CloseHandle(ev);
        free(wpath);
    }
    mw_memory_destroy(&m);

    mw_memory_open(&m, path);
    assert(mw_memory_get(&m).port == 23611 && mw_memory_get(&m).theme == MW_THEME_LIGHT);
#endif
    mw_memory_destroy(&m);

    test_rm_file(path);
    test_rm_dir(dir);
}

TEST(env_and_log_tail) {
    char raw[] = "noise\nMARK1PATH=/usr/bin\0FOO=bar\0MARK1trailing";
    mw_env_t env;
    char err[128];
    assert(mw_parse_login_env(raw, sizeof(raw) - 1, "MARK1", &env, err, sizeof(err)));
    assert(strcmp(mw_env_get(&env, "PATH"), "/usr/bin") == 0);
    assert(strcmp(mw_env_get(&env, "FOO"), "bar") == 0);

    char mkhome[256];
#ifdef _WIN32
    mw_markitai_home(&env, "C:\\Users\\test", mkhome, sizeof(mkhome));
    assert(strcmp(mkhome, "C:\\Users\\test\\.markitai") == 0);
#else
    mw_markitai_home(&env, "/Users/test", mkhome, sizeof(mkhome));
    assert(strcmp(mkhome, "/Users/test/.markitai") == 0);
#endif

    mw_env_t child;
    mw_build_child_env(&env, "tok999", "zh", mkhome, &child);
    assert(strcmp(mw_env_get(&child, "MARKITAI_SERVE_TOKEN"), "tok999") == 0);
    assert(strcmp(mw_env_get(&child, "LANG"), "zh_CN.UTF-8") == 0);
    mw_env_free(&child);
    mw_env_free(&env);

    /* Deduplication: mw_build_fallback_env_from replaces PATH (single entry, extended wins) */
    char *base_items[] = { (char *)"PATH=/usr/bin:/bin", (char *)"HOME=/Users/test", (char *)"FOO=old", (char *)"FOO=new", NULL };
    mw_env_t base = { .items = base_items, .count = 4 };
    mw_env_t fb;
    mw_build_fallback_env_from(&base, &fb);
    int path_count = 0;
    int foo_count = 0;
    const char *first_path = NULL;
    for (size_t i = 0; i < fb.count; i++) {
        if (strncmp(fb.items[i], "PATH=", 5) == 0) {
            if (!first_path) first_path = fb.items[i] + 5;
            path_count++;
        } else if (strncmp(fb.items[i], "FOO=", 4) == 0) {
            foo_count++;
        }
    }
    assert(path_count == 1);
#ifndef _WIN32
    assert(first_path != NULL && strstr(first_path, "/opt/homebrew/bin") != NULL);
    assert(strstr(first_path, "/Users/test/.local/bin") != NULL);
#else
    assert(first_path != NULL && strcmp(first_path, "/usr/bin:/bin") == 0);
#endif
    assert(foo_count == 1 && strcmp(mw_env_get(&fb, "FOO"), "new") == 0);

    /* mw_build_child_env also deduplicates duplicate keys (last wins) and strips ready-pipe vars */
    char *dup_items[] = {
        (char *)"PATH=/usr/bin",
        (char *)"PATH=/opt/homebrew/bin:/usr/bin",
        (char *)"LANG=en_US.UTF-8",
        (char *)"MARKITAI_READY_FD=9",
        (char *)"MARKITAI_READY_HANDLE=1234",
        NULL
    };
    mw_env_t dup_login = { .items = dup_items, .count = 5 };
    mw_env_t dedup_child;
    mw_build_child_env(&dup_login, "tok1", "en", mkhome, &dedup_child);
    assert(mw_env_get(&dedup_child, "MARKITAI_READY_FD") == NULL);
    assert(mw_env_get(&dedup_child, "MARKITAI_READY_HANDLE") == NULL);
    int child_path_count = 0;
    const char *child_first_path = NULL;
    for (size_t i = 0; i < dedup_child.count; i++) {
        if (strncmp(dedup_child.items[i], "PATH=", 5) == 0) {
            if (!child_first_path) child_first_path = dedup_child.items[i] + 5;
            child_path_count++;
        }
    }
    assert(child_path_count == 1);
    assert(child_first_path != NULL && strcmp(child_first_path, "/opt/homebrew/bin:/usr/bin") == 0);
    mw_env_free(&dedup_child);
    mw_env_free(&fb);

    char tail[256];
    const char *raw_log = "partial\nline with secret123456 inside\n  ";
    mw_log_tail_format(raw_log, strlen(raw_log), true, "secret123456", tail, sizeof(tail));
    assert(strcmp(tail, "line with [redacted] inside") == 0);

    /* Sidecar ready-pipe protocol validation (strict port-bearing line, no trailing bytes) */
    assert(!mw_parse_ready_signal("ready\n", 6, 23601));
    assert(!mw_parse_ready_signal("ready\r\n", 7, 23601));
    assert(mw_parse_ready_signal("ready 23601\n", 12, 23601));
    assert(mw_parse_ready_signal("ready 23601\r\n", 13, 23601));
    assert(!mw_parse_ready_signal("ready 23601\nextra", 17, 23601));
    assert(!mw_parse_ready_signal("ready 023601\n", 13, 23601));
    assert(!mw_parse_ready_signal("ready 23602\n", 12, 23601));
    assert(!mw_parse_ready_signal("ready 23601", 11, 23601));
    assert(!mw_parse_ready_signal("ready \n", 7, 23601));
    assert(!mw_parse_ready_signal("ready 99999\n", 12, 23601));
    assert(!mw_parse_ready_signal("ready 23601x\n", 13, 23601));
    assert(!mw_parse_ready_signal("nope\n", 5, 23601));
    assert(!mw_parse_ready_signal("ready 23601\n", 12, 0));

    /* SHA-256 and readiness challenge proof */
    char hex[65];
    mw_sha256_hex((const uint8_t *)"", 0, hex);
    assert(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
    mw_sha256_hex((const uint8_t *)"abc", 3, hex);
    assert(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    const char *blk56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    mw_sha256_hex((const uint8_t *)blk56, strlen(blk56), hex);
    assert(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0);
    char proof1[65], proof2[65];
    mw_ready_proof("tok-a", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", proof1);
    mw_ready_proof("tok-b", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", proof2);
    assert(strlen(proof1) == 64 && strcmp(proof1, proof2) != 0);
}

typedef struct {
#ifdef _WIN32
    SOCKET srv_fd;
#else
    int srv_fd;
#endif
    const char *response;
} http_srv_t;

#ifdef _WIN32
static unsigned __stdcall mini_http_server(void *arg) {
    http_srv_t *s = (http_srv_t *)arg;
    SOCKET cfd = accept(s->srv_fd, NULL, NULL);
    if (cfd != INVALID_SOCKET) {
        char req[1024];
        (void)recv(cfd, req, (int)sizeof(req), 0);
        (void)send(cfd, s->response, (int)strlen(s->response), 0);
        closesocket(cfd);
    }
    return 0;
}
#else
static void *mini_http_server(void *arg) {
    http_srv_t *s = (http_srv_t *)arg;
    int cfd = accept(s->srv_fd, NULL, NULL);
    if (cfd >= 0) {
        char req[1024];
        if (read(cfd, req, sizeof(req)) < 0) {}
        if (write(cfd, s->response, strlen(s->response)) < 0) {}
        close(cfd);
    }
    return NULL;
}
#endif

TEST(http_loopback_content_length_and_chunked) {
#ifdef _WIN32
    mw_winsock_init();
#endif
    const char *responses[2] = {
        "HTTP/1.1 200 OK\r\nContent-Length: 21\r\n\r\n{\"supervised\": true }",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"wai\r\n10\r\nting_jobs\": 42 }\r\n0\r\n\r\n"
    };
    for (int i = 0; i < 2; i++) {
#ifdef _WIN32
        SOCKET sfd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        assert(sfd != INVALID_SOCKET);
#else
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(sfd >= 0);
#endif
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(bind(sfd, (struct sockaddr *)&addr, (int)sizeof(addr)) == 0);
        assert(listen(sfd, 1) == 0);
#ifdef _WIN32
        int slen = (int)sizeof(addr);
#else
        socklen_t slen = sizeof(addr);
#endif
        assert(getsockname(sfd, (struct sockaddr *)&addr, &slen) == 0);
        uint16_t port = ntohs(addr.sin_port);

        http_srv_t ctx = { .srv_fd = sfd, .response = responses[i] };
#ifdef _WIN32
        HANDLE th = (HANDLE)_beginthreadex(NULL, 0, mini_http_server, &ctx, 0, NULL);
        assert(th != NULL);
#else
        pthread_t th;
        assert(pthread_create(&th, NULL, mini_http_server, &ctx) == 0);
#endif

        mw_buf_t body;
        mw_buf_init(&body);
        assert(mw_http_get_json(port, "/api/test", "Authorization", "Bearer x", 2000, &body) == 0);
        if (i == 0) {
            bool sup = false;
            assert(mw_json_get_bool(body.data, "supervised", &sup) && sup);
        } else {
            int w = 0;
            assert(mw_json_get_int(body.data, "waiting_jobs", &w) && w == 42);
        }
        mw_buf_free(&body);
#ifdef _WIN32
        WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
        closesocket(sfd);
#else
        pthread_join(th, NULL);
        close(sfd);
#endif
    }

    /* Verify mw_http_get_header parses status and case-insensitive response header on 401 */
    {
        char expected_proof[65];
        mw_ready_proof("tok1", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", expected_proof);
        char resp[512];
        snprintf(resp, sizeof(resp),
                 "HTTP/1.1 401 Unauthorized\r\nx-markitai-proof: %s\r\nContent-Length: 2\r\n\r\n{}",
                 expected_proof);
#ifdef _WIN32
        SOCKET sfd = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        assert(sfd != INVALID_SOCKET);
#else
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(sfd >= 0);
#endif
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(bind(sfd, (struct sockaddr *)&addr, (int)sizeof(addr)) == 0);
        assert(listen(sfd, 1) == 0);
#ifdef _WIN32
        int slen = (int)sizeof(addr);
#else
        socklen_t slen = sizeof(addr);
#endif
        assert(getsockname(sfd, (struct sockaddr *)&addr, &slen) == 0);
        uint16_t port = ntohs(addr.sin_port);

        http_srv_t ctx = { .srv_fd = sfd, .response = resp };
#ifdef _WIN32
        HANDLE th = (HANDLE)_beginthreadex(NULL, 0, mini_http_server, &ctx, 0, NULL);
        assert(th != NULL);
#else
        pthread_t th;
        assert(pthread_create(&th, NULL, mini_http_server, &ctx) == 0);
#endif
        int status = 0;
        char got[128];
        assert(mw_http_get_header(port, "/api/capabilities", "X-Markitai-Challenge",
                                  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                                  "X-Markitai-Proof", 2000, &status, got, sizeof(got)) == 0);
        assert(status == 401);
        assert(strcmp(got, expected_proof) == 0);
#ifdef _WIN32
        WaitForSingleObject(th, INFINITE);
        CloseHandle(th);
        closesocket(sfd);
#else
        pthread_join(th, NULL);
        close(sfd);
#endif
    }
}

static volatile int inst_received = -1;
static void on_inst_cmd(mw_inst_cmd_t cmd, void *ctx) {
    (void)ctx;
    inst_received = (int)cmd;
}

TEST(port_and_single_instance) {
    char tok[MW_TOKEN_HEX_LEN + 1];
    assert(mw_new_token(tok));
    assert(strlen(tok) == MW_TOKEN_HEX_LEN);
    assert(!mw_new_token(NULL));

    /* Sidecar rejects relative / missing program paths */
    mw_sidecar_cfg_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.program = "resources/linux-amd64/bin/markitai";
    assert(mw_sidecar_new(&scfg) == NULL);
    scfg.program = "";
    assert(mw_sidecar_new(&scfg) == NULL);
#ifdef _WIN32
    scfg.program = "C:\\Windows\\System32\\cmd.exe";
#else
    scfg.program = "/usr/bin/true";
#endif
    mw_sidecar_t *sc_ok = mw_sidecar_new(&scfg);
    assert(sc_ok != NULL);
    mw_sidecar_destroy(sc_ok);

    uint16_t port = mw_pick_port(0);
    assert(port >= MW_FIRST_PORT && port < MW_FIRST_PORT + MW_FIRST_PORTS);

    char dir[512];
    test_make_temp_dir("mw-test-inst", dir, sizeof(dir));

    bool already = false;
    mw_instance_t *inst = mw_instance_acquire(dir, MW_INST_FOCUS, &already);
    assert(inst != NULL && !already);
    inst_received = -1;
    mw_instance_listen(inst, on_inst_cmd, NULL);

#ifndef _WIN32
    /* Partial/unrecognized command must not dispatch MW_INST_FOCUS */
    char sock_path[600];
    snprintf(sock_path, sizeof(sock_path), "%s/instance.sock", dir);
    {
        int sfd = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(sfd >= 0);
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        assert(strlen(sock_path) < sizeof(addr.sun_path));
        memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);
        assert(connect(sfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        if (write(sfd, "quit", 4) < 0) {}
        close(sfd);
        usleep(50000);
        assert(inst_received == -1);
    }
#endif

    mw_instance_t *second = mw_instance_acquire(dir, MW_INST_QUIT_NOW, &already);
    assert(second == NULL && already);

#ifdef _WIN32
    for (int i = 0; i < 50 && inst_received < 0; i++) Sleep(10);
    assert(inst_received == (int)MW_INST_QUIT_NOW);
    int64_t t0 = mw_now_ms();
    mw_instance_release(inst);
    int64_t elapsed_ms = mw_now_ms() - t0;
    assert(elapsed_ms < 1000);
    test_rm_dir(dir);
#else
    for (int i = 0; i < 50 && inst_received < 0; i++) usleep(10000);
    assert(inst_received == (int)MW_INST_QUIT_NOW);

    /* Stalled client that connects without sending data must not wedge mw_instance_release */
    int stalled = socket(AF_UNIX, SOCK_STREAM, 0);
    assert(stalled >= 0);
    {
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);
        assert(connect(stalled, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        usleep(30000);
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    mw_instance_release(inst);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    close(stalled);
    int64_t elapsed_ms = (int64_t)(t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000;
    assert(elapsed_ms < 1000);

    char lockf[600];
    snprintf(lockf, sizeof(lockf), "%s/instance.lock", dir);
    test_rm_file(lockf);
    test_rm_dir(dir);
#endif
}

TEST(update_sums_and_version_validation) {
    assert(mw_safe_version_str("9.8.7"));
    assert(mw_safe_version_str("9.8.7-rc.1"));
    assert(!mw_safe_version_str(""));
    assert(!mw_safe_version_str("v9.8.7"));
    assert(!mw_safe_version_str("9.8..7"));
    assert(!mw_safe_version_str("9.8.7/evil"));
    assert(!mw_safe_version_str("9.8.7 evil"));
    assert(!mw_safe_version_str("987"));

    const char *good_a = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *good_A = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const char *diff_a = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdee";
    assert(mw_sha256_hex_equal(good_a, good_a));
    assert(mw_sha256_hex_equal(good_a, good_A));
    assert(!mw_sha256_hex_equal(good_a, diff_a));
    assert(!mw_sha256_hex_equal(good_a, "short"));
    assert(!mw_sha256_hex_equal(good_a, "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"));

    const char *sums =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  markitai-cli-v9.8.7-aarch64-apple-darwin.tar.gz\n"
        "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF  markitai-9.8.7-arm64.dmg\r\n"
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb *markitai-9.8.7-amd64.dmg\n"
        "not-a-valid-hash  markitai-9.8.7-bad.dmg\n"
        "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc  markitai-9.8.7-arm64.dmg.sig\n";
    char hex[65];
    assert(mw_sha256sums_find(sums, "markitai-9.8.7-arm64.dmg", hex));
    assert(strcmp(hex, good_a) == 0);
    assert(mw_sha256sums_find(sums, "markitai-9.8.7-amd64.dmg", hex));
    assert(strcmp(hex, "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb") == 0);
    assert(!mw_sha256sums_find(sums, "markitai-9.8.7-bad.dmg", hex));
    assert(hex[0] == '\0');
    assert(!mw_sha256sums_find(sums, "markitai-9.8.7-missing.dmg", hex));
    assert(!mw_sha256sums_find(sums, "../markitai-9.8.7-arm64.dmg", hex));

    /* All update text fields must be populated for EN, ZH, and JA. */
    mw_lang_t langs[3] = { MW_LANG_EN, MW_LANG_ZH, MW_LANG_JA };
    for (int i = 0; i < 3; i++) {
        const mw_texts_t *t = mw_texts_for(langs[i]);
        assert(t->menu_find && t->menu_find[0]);
        assert(t->menu_find_next && t->menu_find_next[0]);
        assert(t->menu_find_prev && t->menu_find_prev[0]);
        assert(t->update_now && t->update_now[0]);
        assert(t->update_download && t->update_download[0]);
        assert(t->update_ready_fmt && t->update_ready_fmt[0]);
        assert(t->update_ready_detail && t->update_ready_detail[0]);
        assert(t->update_restart_now && t->update_restart_now[0]);
        assert(t->update_later && t->update_later[0]);
        assert(t->update_downloaded_fmt && t->update_downloaded_fmt[0]);
        assert(t->update_downloaded_detail && t->update_downloaded_detail[0]);
        assert(t->update_failed_title && t->update_failed_title[0]);
        assert(t->update_err_download && t->update_err_download[0]);
        assert(t->update_err_checksum && t->update_err_checksum[0]);
        assert(t->update_err_mount && t->update_err_mount[0]);
        assert(t->update_err_verify && t->update_err_verify[0]);
        assert(t->update_err_install && t->update_err_install[0]);
        assert(t->relay_extract && t->relay_extract[0]);
        assert(t->relay_extract_short && t->relay_extract_short[0]);
        assert(t->relay_extracting && t->relay_extracting[0]);
        assert(t->relay_import_cookies && t->relay_import_cookies[0]);
        assert(t->relay_close && t->relay_close[0]);
        assert(t->relay_back && t->relay_back[0]);
        assert(t->relay_forward && t->relay_forward[0]);
        assert(t->relay_reload && t->relay_reload[0]);
        assert(t->relay_more && t->relay_more[0]);
        assert(t->relay_open_external && t->relay_open_external[0]);
        assert(t->relay_verify_hint && t->relay_verify_hint[0]);
        assert(t->relay_invalid_url && t->relay_invalid_url[0]);
        assert(t->relay_extract_failed && t->relay_extract_failed[0]);
        assert(t->relay_extract_empty && t->relay_extract_empty[0]);
        assert(t->relay_extract_too_large && t->relay_extract_too_large[0]);
        /* No en-dash (U+2013) or em-dash (U+2014) in localized relay banner strings. */
        const char *banner_texts[5] = {
            t->relay_verify_hint,
            t->relay_invalid_url,
            t->relay_extract_failed,
            t->relay_extract_empty,
            t->relay_extract_too_large,
        };
        for (int b = 0; b < 5; b++) {
            assert(strstr(banner_texts[b], "\xE2\x80\x93") == NULL);
            assert(strstr(banner_texts[b], "\xE2\x80\x94") == NULL);
        }
    }
}

int main(void) {
    RUN(lifecycle_happy_and_retry);
    RUN(lifecycle_not_ready_and_dying_retry);
    RUN(quit_gate);
    RUN(routing_and_titles_and_filenames);
    RUN(render_status_and_escaping);
    RUN(look_reports_and_zoom);
    RUN(json_and_memory);
    RUN(env_and_log_tail);
    RUN(http_loopback_content_length_and_chunked);
    RUN(port_and_single_instance);
    RUN(update_sums_and_version_validation);
    printf("mw_test: %d/%d passed\n", tests_run, tests_run);
    return 0;
}

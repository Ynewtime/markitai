#include "mw_core.h"

#include <arpa/inet.h>
#include <assert.h>
#include <math.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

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
    assert(strcmp(title, "Markitai Web") == 0);
    mw_window_title("Convert \xC2\xB7 Markitai", title, sizeof(title));
    assert(strcmp(title, "Convert \xC2\xB7 Markitai Web") == 0);
    mw_window_title("Doc", title, sizeof(title));
    assert(strcmp(title, "Doc \xC2\xB7 Markitai Web") == 0);

    char fn[256];
    mw_file_name("a/b:c*d?e\"f<g>h|i", fn, sizeof(fn));
    assert(strcmp(fn, "a-b-c-d-e-f-g-h-i") == 0);
    mw_file_name("  ...  ", fn, sizeof(fn));
    assert(strcmp(fn, "Markitai Web") == 0);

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
    free(preload);

    char *preload_lin = mw_build_preload_script_linux("markitai-web:print?tok2");
    assert(preload_lin != NULL);
    assert(strstr(preload_lin, "markitai-web:print?tok2") != NULL);
    assert(strstr(preload_lin, "markitai:drag") != NULL);
    assert(strstr(preload_lin, "full-screen") != NULL);
    free(preload_lin);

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

TEST(json_and_memory) {
    const char *sample = "{\"format\":1,\"nested\":{\"port\":9999},\"port\":23601,\"supervised\":true,\"secret\":\"a\\\"b\\\\c\",\"env\":[\"A=1\",\"B=2\"]}";
    int fmt = 0, port = 0;
    bool sup = false;
    char secret[64];
    assert(mw_json_get_int(sample, "format", &fmt) && fmt == 1);
    assert(mw_json_get_int(sample, "port", &port) && port == 23601);
    assert(mw_json_get_bool(sample, "supervised", &sup) && sup);
    assert(mw_json_get_string(sample, "secret", secret, sizeof(secret)));
    assert(strcmp(secret, "a\"b\\c") == 0);
    char **items = NULL;
    size_t count = 0;
    assert(mw_json_parse_string_array(sample, "env", &items, &count));
    assert(count == 2 && strcmp(items[0], "A=1") == 0 && strcmp(items[1], "B=2") == 0);
    mw_strv_free(items, count);

    char dir_tmpl[] = "/tmp/mw-test-mem-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir != NULL);
    char path[256];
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
    mw_memory_destroy(&m);

    unlink(path);
    rmdir(dir);
}

TEST(env_and_log_tail) {
    char raw[] = "noise\nMARK1PATH=/usr/bin\0FOO=bar\0MARK1trailing";
    mw_env_t env;
    char err[128];
    assert(mw_parse_login_env(raw, sizeof(raw) - 1, "MARK1", &env, err, sizeof(err)));
    assert(strcmp(mw_env_get(&env, "PATH"), "/usr/bin") == 0);
    assert(strcmp(mw_env_get(&env, "FOO"), "bar") == 0);

    char mkhome[256];
    mw_markitai_home(&env, "/Users/test", mkhome, sizeof(mkhome));
    assert(strcmp(mkhome, "/Users/test/.markitai") == 0);

    mw_env_t child;
    mw_build_child_env(&env, "tok999", "zh", mkhome, &child);
    assert(strcmp(mw_env_get(&child, "MARKITAI_SERVE_TOKEN"), "tok999") == 0);
    assert(strcmp(mw_env_get(&child, "LANG"), "zh_CN.UTF-8") == 0);
    mw_env_free(&child);
    mw_env_free(&env);

    char tail[256];
    const char *raw_log = "partial\nline with secret123456 inside\n  ";
    mw_log_tail_format(raw_log, strlen(raw_log), true, "secret123456", tail, sizeof(tail));
    assert(strcmp(tail, "line with [redacted] inside") == 0);
}

typedef struct {
    int srv_fd;
    const char *response;
} http_srv_t;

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

TEST(http_loopback_content_length_and_chunked) {
    const char *responses[2] = {
        "HTTP/1.1 200 OK\r\nContent-Length: 21\r\n\r\n{\"supervised\": true }",
        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{\"wai\r\n10\r\nting_jobs\": 42 }\r\n0\r\n\r\n"
    };
    for (int i = 0; i < 2; i++) {
        int sfd = socket(AF_INET, SOCK_STREAM, 0);
        assert(sfd >= 0);
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        assert(bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) == 0);
        assert(listen(sfd, 1) == 0);
        socklen_t slen = sizeof(addr);
        assert(getsockname(sfd, (struct sockaddr *)&addr, &slen) == 0);
        uint16_t port = ntohs(addr.sin_port);

        http_srv_t ctx = { .srv_fd = sfd, .response = responses[i] };
        pthread_t th;
        assert(pthread_create(&th, NULL, mini_http_server, &ctx) == 0);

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
        pthread_join(th, NULL);
        close(sfd);
    }
}

static volatile int inst_received = -1;
static void on_inst_cmd(mw_inst_cmd_t cmd, void *ctx) {
    (void)ctx;
    inst_received = (int)cmd;
}

TEST(port_and_single_instance) {
    char tok[MW_TOKEN_HEX_LEN + 1];
    mw_new_token(tok);
    assert(strlen(tok) == MW_TOKEN_HEX_LEN);

    uint16_t port = mw_pick_port(0);
    assert(port >= MW_FIRST_PORT && port < MW_FIRST_PORT + MW_FIRST_PORTS);

    char dir_tmpl[] = "/tmp/mw-test-inst-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir != NULL);

    bool already = false;
    mw_instance_t *inst = mw_instance_acquire(dir, MW_INST_FOCUS, &already);
    assert(inst != NULL && !already);
    inst_received = -1;
    mw_instance_listen(inst, on_inst_cmd, NULL);

    mw_instance_t *second = mw_instance_acquire(dir, MW_INST_QUIT_NOW, &already);
    assert(second == NULL && already);

    for (int i = 0; i < 50 && inst_received < 0; i++) usleep(10000);
    assert(inst_received == (int)MW_INST_QUIT_NOW);

    mw_instance_release(inst);
    char lockf[256];
    snprintf(lockf, sizeof(lockf), "%s/instance.lock", dir);
    unlink(lockf);
    rmdir(dir);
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
    printf("mw_test: %d/%d passed\n", tests_run, tests_run);
    return 0;
}

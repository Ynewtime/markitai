#include "mw_linux.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void resolve_exe_dir(char *out, size_t cap) {
    char raw[1024];
    ssize_t n = readlink("/proc/self/exe", raw, sizeof(raw) - 1);
    if (n > 0) {
        raw[n] = '\0';
        char real[PATH_MAX];
        const char *p = realpath(raw, real) ? real : raw;
        const char *slash = strrchr(p, '/');
        if (slash) {
            size_t len = (size_t)(slash - p);
            if (len >= cap) len = cap - 1;
            memcpy(out, p, len);
            out[len] = '\0';
            return;
        }
    }
    if (getcwd(out, cap) != NULL) {
        return;
    }
    snprintf(out, cap, "/");
}

static void resolve_xdg_dir(const char *env_name, const char *home, const char *fallback_rel,
                            const char *app_id, char *out, size_t cap) {
    const char *v = getenv(env_name);
    if (v && v[0]) {
        snprintf(out, cap, "%s/%s", v, app_id);
    } else {
        snprintf(out, cap, "%s/%s/%s", home, fallback_rel, app_id);
    }
}

int main(int argc, const char *argv[]) {
    bool arg_is_running = false;
    bool arg_quit_now = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--is-running") == 0) arg_is_running = true;
        else if (strcmp(argv[i], "--quit-now") == 0) arg_quit_now = true;
    }

    mw_linux_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.app_id, sizeof(cfg.app_id), "dev.markitai.app");
    snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai");

    char home[1024];
    mw_user_home(home, sizeof(home));

#ifdef MARKITAI_E2E
    const char *e2e_env = getenv("MARKITAI_WEB_E2E");
    if (e2e_env && e2e_env[0]) {
        cfg.is_e2e = true;
        snprintf(cfg.app_id, sizeof(cfg.app_id), "dev.markitai.app.e2e");
        snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai E2E");
        snprintf(cfg.e2e_dir, sizeof(cfg.e2e_dir), "%s", e2e_env);
        snprintf(cfg.user_data_dir, sizeof(cfg.user_data_dir), "%s/data", e2e_env);
        snprintf(cfg.web_data_dir, sizeof(cfg.web_data_dir), "%s/web-data.%d", e2e_env, (int)getpid());
        snprintf(cfg.cache_dir, sizeof(cfg.cache_dir), "%s/cache.%d", e2e_env, (int)getpid());
        snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%s/logs", e2e_env);
        snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%s/downloads", e2e_env);
    }
#endif

    if (!cfg.is_e2e) {
        /* Matches desktop_web_install.py & docs/desktop-web.md:
         * settings & logs under ${XDG_CONFIG_HOME:-~/.config}/dev.markitai.app
         */
        resolve_xdg_dir("XDG_CONFIG_HOME", home, ".config", cfg.app_id, cfg.user_data_dir, sizeof(cfg.user_data_dir));
        resolve_xdg_dir("XDG_DATA_HOME", home, ".local/share", cfg.app_id, cfg.web_data_dir, sizeof(cfg.web_data_dir));
        resolve_xdg_dir("XDG_CACHE_HOME", home, ".cache", cfg.app_id, cfg.cache_dir, sizeof(cfg.cache_dir));
        snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%.960s/logs", cfg.user_data_dir);
        snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%.960s/Downloads", home);
    }

    char exe_dir[1024];
    resolve_exe_dir(exe_dir, sizeof(exe_dir));
    snprintf(cfg.program_path, sizeof(cfg.program_path), "%.960s/bin/markitai", exe_dir);
    struct stat st;
    if (stat(cfg.program_path, &st) != 0) {
#if defined(__aarch64__)
        const char *fallback = "resources/linux-arm64/bin/markitai";
#else
        const char *fallback = "resources/linux-amd64/bin/markitai";
#endif
        char real[PATH_MAX];
        if (realpath(fallback, real) != NULL) {
            size_t rlen = strlen(real);
            if (rlen < sizeof(cfg.program_path)) {
                memcpy(cfg.program_path, real, rlen + 1);
            }
        }
    }
    snprintf(cfg.icon_path, sizeof(cfg.icon_path), "%.960s/markitai.png", exe_dir);

    mw_inst_cmd_t cmd = arg_quit_now ? MW_INST_QUIT_NOW
                      : (arg_is_running ? MW_INST_IS_RUNNING : MW_INST_FOCUS);
    bool already_running = false;
    mw_instance_t *inst = mw_instance_acquire(cfg.user_data_dir, cmd, &already_running);
    if (!inst) {
        if (already_running && arg_is_running) {
            return MW_EXIT_RUNNING;
        }
        return 0;
    }
    if (arg_is_running || arg_quit_now) {
        mw_instance_release(inst);
        return 0;
    }

    return mw_linux_run(&cfg, inst);
}

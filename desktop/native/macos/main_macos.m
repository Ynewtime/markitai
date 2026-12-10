#import "mw_macos.h"
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void resolve_program_path(char *out, size_t cap) {
    char exe[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(exe);
    if (_NSGetExecutablePath(exe, &sz) == 0) {
        char real[PATH_MAX];
        const char *p = realpath(exe, real) ? real : exe;
        /* Packaged layout: <App>.app/Contents/MacOS/<Exe> -> <App>.app/Contents/Resources/bin/markitai */
        char *macos = strstr(p, "/Contents/MacOS/");
        if (macos) {
            size_t prefix = (size_t)(macos - p);
            snprintf(out, cap, "%.*s/Contents/Resources/bin/markitai", (int)prefix, p);
            return;
        }
    }
#if defined(__x86_64__)
    const char *fallback = "resources/darwin-amd64/bin/markitai";
#else
    const char *fallback = "resources/darwin-arm64/bin/markitai";
#endif
    char real[PATH_MAX];
    if (realpath(fallback, real) != NULL) {
        snprintf(out, cap, "%s", real);
        return;
    }
    char cwd[PATH_MAX];
    if (getcwd(cwd, sizeof(cwd)) != NULL) {
        snprintf(out, cap, "%s/%s", cwd, fallback);
        return;
    }
    snprintf(out, cap, "/%s", fallback);
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        bool arg_is_running = false;
        bool arg_quit_now = false;
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--is-running") == 0) arg_is_running = true;
            else if (strcmp(argv[i], "--quit-now") == 0) arg_quit_now = true;
        }

        mw_macos_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai");
        NSString *bid = NSBundle.mainBundle.bundleIdentifier ?: @"";
        snprintf(cfg.bundle_id, sizeof(cfg.bundle_id), "%s", bid.UTF8String ?: "");

        char home[1024];
        mw_user_home(home, sizeof(home));

#ifdef MARKITAI_E2E
        const char *e2e_env = getenv("MARKITAI_WEB_E2E");
        if (e2e_env && e2e_env[0]) {
            if (![bid hasSuffix:@".e2e"]) {
                fprintf(stderr, "markitai e2e: the identifier \"%s\" is not an e2e build's, whose web data it would clear\n",
                        cfg.bundle_id);
                return 1;
            }
            cfg.is_e2e = true;
            snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai E2E");
            snprintf(cfg.e2e_dir, sizeof(cfg.e2e_dir), "%s", e2e_env);
            snprintf(cfg.user_data_dir, sizeof(cfg.user_data_dir), "%s/data", e2e_env);
            snprintf(cfg.cache_dir, sizeof(cfg.cache_dir), "%s/cache", e2e_env);
            snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%s/logs", e2e_env);
            snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%s/downloads", e2e_env);
        }
#endif
        if (!cfg.is_e2e) {
            snprintf(cfg.user_data_dir, sizeof(cfg.user_data_dir), "%s/Library/Application Support/%s", home, cfg.app_name);
            snprintf(cfg.cache_dir, sizeof(cfg.cache_dir), "%s/Library/Caches/%s", home, cfg.app_name);
            snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%s/Library/Logs/%s", home, cfg.app_name);
            snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%s/Downloads", home);
        }
        resolve_program_path(cfg.program_path, sizeof(cfg.program_path));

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

        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        MWAppController *controller = [[MWAppController alloc] initWithConfig:&cfg instance:inst];
        if (!controller) {
            mw_instance_release(inst);
            return 1;
        }
        app.delegate = controller;
        [app run];
    }
    return 0;
}

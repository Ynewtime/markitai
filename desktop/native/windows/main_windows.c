#include "mw_windows.h"

#include <ole2.h>
#include <shellapi.h>
#include <shlobj.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool win_get_env_utf8(const wchar_t *name, char *out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
    wchar_t wbuf[1024];
    DWORD n = GetEnvironmentVariableW(name, wbuf, (DWORD)(sizeof(wbuf) / sizeof(wbuf[0])));
    if (n == 0 || n >= sizeof(wbuf) / sizeof(wbuf[0])) return false;
    char *u = mw_wide_to_utf8(wbuf);
    if (!u) return false;
    snprintf(out, cap, "%s", u);
    free(u);
    return out[0] != '\0';
}

static bool win_known_folder(const KNOWNFOLDERID *rfid, char *out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
    PWSTR wpath = NULL;
    HRESULT hr = SHGetKnownFolderPath(rfid, 0, NULL, &wpath);
    if (FAILED(hr) || !wpath) {
        if (wpath) CoTaskMemFree(wpath);
        return false;
    }
    char *u = mw_wide_to_utf8(wpath);
    CoTaskMemFree(wpath);
    if (!u) return false;
    snprintf(out, cap, "%s", u);
    free(u);
    return out[0] != '\0';
}

static bool resolve_exe_dir(char *out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
    DWORD wcap = 1024;
    while (wcap <= 32768) {
        wchar_t *wexe = (wchar_t *)malloc((size_t)wcap * sizeof(wchar_t));
        if (!wexe) return false;
        DWORD n = GetModuleFileNameW(NULL, wexe, wcap);
        if (n == 0) {
            free(wexe);
            return false;
        }
        if (n < wcap) {
            wchar_t *slash = wcsrchr(wexe, L'\\');
            if (!slash) slash = wcsrchr(wexe, L'/');
            if (!slash) {
                free(wexe);
                return false;
            }
            *slash = L'\0';
            char *u = mw_wide_to_utf8(wexe);
            free(wexe);
            if (!u) return false;
            int nw = snprintf(out, cap, "%s", u);
            free(u);
            return nw > 0 && (size_t)nw < cap;
        }
        free(wexe);
        wcap *= 2;
    }
    return false;
}

static void enable_dpi_awareness(void) {
    HMODULE u32 = GetModuleHandleW(L"user32.dll");
    if (u32) {
        typedef BOOL (WINAPI *set_ctx_fn)(DPI_AWARENESS_CONTEXT);
        set_ctx_fn fn = (set_ctx_fn)GetProcAddress(u32, "SetProcessDpiAwarenessContext");
        if (fn && fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) {
            return;
        }
    }
    SetProcessDPIAware();
}

static bool paths_equal_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    size_t la = strlen(a), lb = strlen(b);
    while (la > 1 && (a[la - 1] == '\\' || a[la - 1] == '/')) la--;
    while (lb > 1 && (b[lb - 1] == '\\' || b[lb - 1] == '/')) lb--;
    if (la != lb) return false;
    for (size_t i = 0; i < la; i++) {
        char ca = (a[i] == '/') ? '\\' : a[i];
        char cb = (b[i] == '/') ? '\\' : b[i];
        if (tolower((unsigned char)ca) != tolower((unsigned char)cb)) return false;
    }
    return true;
}

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, PWSTR pCmdLine, int nCmdShow) {
    (void)hInstance;
    (void)hPrevInstance;
    (void)pCmdLine;
    (void)nCmdShow;

    enable_dpi_awareness();
    (void)OleInitialize(NULL);

    bool arg_is_running = false;
    bool arg_quit_now = false;
    int argc = 0;
    LPWSTR *argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    if (argv) {
        for (int i = 1; i < argc; i++) {
            if (wcscmp(argv[i], L"--is-running") == 0) arg_is_running = true;
            else if (wcscmp(argv[i], L"--quit-now") == 0) arg_quit_now = true;
        }
        LocalFree(argv);
    }

    mw_win_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.app_id, sizeof(cfg.app_id), "dev.markitai.app");
    snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai");

    char home[1024];
    mw_user_home(home, sizeof(home));

#ifdef MARKITAI_E2E
    char e2e_env[1024];
    if (win_get_env_utf8(L"MARKITAI_WEB_E2E", e2e_env, sizeof(e2e_env))) {
        cfg.is_e2e = true;
        snprintf(cfg.app_id, sizeof(cfg.app_id), "dev.markitai.app.e2e");
        snprintf(cfg.app_name, sizeof(cfg.app_name), "Markitai E2E");
        snprintf(cfg.e2e_dir, sizeof(cfg.e2e_dir), "%s", e2e_env);
        snprintf(cfg.user_data_dir, sizeof(cfg.user_data_dir), "%.960s\\data", e2e_env);
        snprintf(cfg.web_data_dir, sizeof(cfg.web_data_dir), "%.960s\\web-data", e2e_env);
        snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%.960s\\logs", e2e_env);
        snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%.960s\\downloads", e2e_env);
    }
#endif

    if (!cfg.is_e2e) {
        char appdata[1024], localappdata[1024];
        if (!win_get_env_utf8(L"APPDATA", appdata, sizeof(appdata))) {
            snprintf(appdata, sizeof(appdata), "%.960s\\AppData\\Roaming", home);
        }
        if (!win_get_env_utf8(L"LOCALAPPDATA", localappdata, sizeof(localappdata))) {
            snprintf(localappdata, sizeof(localappdata), "%.960s\\AppData\\Local", home);
        }
        snprintf(cfg.user_data_dir, sizeof(cfg.user_data_dir), "%.960s\\%s", appdata, cfg.app_name);
        snprintf(cfg.web_data_dir, sizeof(cfg.web_data_dir), "%.940s\\%s\\WebView2", localappdata, cfg.app_name);
        snprintf(cfg.logs_dir, sizeof(cfg.logs_dir), "%.960s\\logs", cfg.user_data_dir);

        /* Follow FOLDERID_Downloads redirection when USERPROFILE is the account's real profile;
         * keep downloads under isolated USERPROFILE in sandboxed runs (mirrors downloads_windows.go). */
        char real_profile[1024], real_downloads[1024];
        if (win_known_folder(&FOLDERID_Profile, real_profile, sizeof(real_profile)) &&
            paths_equal_ci(real_profile, home) &&
            win_known_folder(&FOLDERID_Downloads, real_downloads, sizeof(real_downloads))) {
            snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%s", real_downloads);
        } else {
            snprintf(cfg.downloads_dir, sizeof(cfg.downloads_dir), "%.960s\\Downloads", home);
        }
    }

    char exe_dir[1024];
    if (!resolve_exe_dir(exe_dir, sizeof(exe_dir))) {
        OleUninitialize();
        return 1;
    }
    int prog_n = snprintf(cfg.program_path, sizeof(cfg.program_path), "%s\\bin\\markitai.exe", exe_dir);
    if (prog_n <= 0 || (size_t)prog_n >= sizeof(cfg.program_path)) {
        OleUninitialize();
        return 1;
    }

    mw_inst_cmd_t cmd = arg_quit_now ? MW_INST_QUIT_NOW
                      : (arg_is_running ? MW_INST_IS_RUNNING : MW_INST_FOCUS);
    bool already_running = false;
    mw_instance_t *inst = mw_instance_acquire(cfg.user_data_dir, cmd, &already_running);
    if (!inst) {
        bool quit_exited = !already_running;
        if (already_running && arg_quit_now) {
            /* Wait up to 10 s for the running instance (and its sidecar) to finish exiting. */
            for (int i = 0; i < 100; i++) {
                Sleep(100);
                bool still_running = false;
                mw_instance_t *probe = mw_instance_acquire(cfg.user_data_dir, MW_INST_IS_RUNNING, &still_running);
                if (probe) {
                    mw_instance_release(probe);
                    quit_exited = true;
                    break;
                }
                if (!still_running) {
                    quit_exited = true;
                    break;
                }
            }
        }
        OleUninitialize();
        if (already_running && arg_is_running) {
            return MW_EXIT_RUNNING;
        }
        if (already_running && arg_quit_now && !quit_exited) {
            return MW_EXIT_RUNNING;
        }
        return 0;
    }
    if (arg_is_running || arg_quit_now) {
        mw_instance_release(inst);
        OleUninitialize();
        return 0;
    }

    int rc = mw_win_run(&cfg, inst);
    OleUninitialize();
    return rc;
}

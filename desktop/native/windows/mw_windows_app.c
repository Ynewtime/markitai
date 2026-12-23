#include "mw_windows.h"
#include "mw_wv2_com.h"

#include <commctrl.h>
#include <ctype.h>
#include <dwmapi.h>
#include <math.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Base64 encode/decode ---- */

static const char B64_ENC[65] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

char *mw_base64_encode(const unsigned char *data, size_t len) {
    if (!data && len > 0) return NULL;
    size_t out_len = 4 * ((len + 2) / 3);
    char *out = (char *)malloc(out_len + 1);
    if (!out) return NULL;
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)data[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)data[i + 1]) << 8;
        if (i + 2 < len) v |= (uint32_t)data[i + 2];
        out[j++] = B64_ENC[(v >> 18) & 0x3F];
        out[j++] = B64_ENC[(v >> 12) & 0x3F];
        out[j++] = (i + 1 < len) ? B64_ENC[(v >> 6) & 0x3F] : '=';
        out[j++] = (i + 2 < len) ? B64_ENC[v & 0x3F] : '=';
    }
    out[j] = '\0';
    return out;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

unsigned char *mw_base64_decode(const char *src, size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!src) return NULL;
    size_t slen = strlen(src);
    unsigned char *out = (unsigned char *)malloc((slen / 4) * 3 + 4);
    if (!out) return NULL;
    size_t j = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < slen; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '=') break;
        int v = b64_val(c);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[j++] = (unsigned char)((acc >> bits) & 0xFF);
        }
    }
    if (out_len) *out_len = j;
    return out;
}

/* ---- Helpers ---- */

static char *take_cotask_utf8(LPWSTR w) {
    if (!w) return NULL;
    char *u = mw_wide_to_utf8(w);
    CoTaskMemFree(w);
    return u;
}

static const char *path_basename_win(const char *p) {
    if (!p) return "";
    const char *s1 = strrchr(p, '\\');
    const char *s2 = strrchr(p, '/');
    const char *s = (s1 && s2) ? (s1 > s2 ? s1 : s2) : (s1 ? s1 : s2);
    return s ? s + 1 : p;
}

static const char *path_extension_win(const char *p) {
    const char *base = path_basename_win(p);
    const char *dot = strrchr(base, '.');
    return (dot && dot != base) ? dot : "";
}

static void delete_tree_wide(const wchar_t *dir) {
    size_t len = wcslen(dir);
    wchar_t *pattern = (wchar_t *)malloc((len + 4) * sizeof(wchar_t));
    if (!pattern) return;
    swprintf(pattern, len + 4, L"%s\\*", dir);
    WIN32_FIND_DATAW fd;
    HANDLE hf = FindFirstFileW(pattern, &fd);
    free(pattern);
    if (hf != INVALID_HANDLE_VALUE) {
        do {
            if (wcscmp(fd.cFileName, L".") == 0 || wcscmp(fd.cFileName, L"..") == 0) continue;
            size_t clen = len + 1 + wcslen(fd.cFileName) + 1;
            wchar_t *child = (wchar_t *)malloc(clen * sizeof(wchar_t));
            if (!child) continue;
            swprintf(child, clen, L"%s\\%s", dir, fd.cFileName);
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) {
                delete_tree_wide(child);
            } else {
                SetFileAttributesW(child, FILE_ATTRIBUTE_NORMAL);
                DeleteFileW(child);
            }
            free(child);
        } while (FindNextFileW(hf, &fd));
        FindClose(hf);
    }
    RemoveDirectoryW(dir);
}

static bool win_system_is_dark(void) {
    HKEY key = NULL;
    if (RegOpenKeyExW(HKEY_CURRENT_USER,
                      L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                      0, KEY_QUERY_VALUE, &key) != ERROR_SUCCESS) {
        return false;
    }
    DWORD val = 1, sz = sizeof(val), typ = 0;
    LONG rc = RegQueryValueExW(key, L"AppsUseLightTheme", NULL, &typ, (LPBYTE)&val, &sz);
    RegCloseKey(key);
    return rc == ERROR_SUCCESS && typ == REG_DWORD && val == 0;
}

static mw_lang_t win_system_lang(void) {
    ULONG nlangs = 0, cch = 0;
    if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &nlangs, NULL, &cch) && cch > 0) {
        wchar_t *buf = (wchar_t *)malloc((size_t)cch * sizeof(wchar_t));
        if (buf) {
            if (GetUserPreferredUILanguages(MUI_LANGUAGE_NAME, &nlangs, buf, &cch) && nlangs > 0) {
                char *u = mw_wide_to_utf8(buf);
                free(buf);
                if (u) {
                    mw_lang_t l = mw_workbench_lang(u);
                    free(u);
                    return l;
                }
            } else {
                free(buf);
            }
        }
    }
    return MW_LANG_EN;
}

static const wchar_t *bcp47_for_lang(mw_lang_t lang) {
    switch (lang) {
        case MW_LANG_ZH: return L"zh-CN";
        case MW_LANG_JA: return L"ja-JP";
        default:         return L"en-US";
    }
}

static void localize_win_dialogs(mw_lang_t lang) {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    if (!k32) return;
    typedef BOOL (WINAPI *set_uilang_fn)(DWORD, PCZZWSTR, PULONG);
    set_uilang_fn fn = (set_uilang_fn)GetProcAddress(k32, "SetProcessPreferredUILanguages");
    if (!fn) return;
    wchar_t list[32];
    memset(list, 0, sizeof(list));
    const wchar_t *tag = bcp47_for_lang(lang);
    wcsncpy(list, tag, 15);
    ULONG n = 0;
    (void)fn(MUI_LANGUAGE_NAME, list, &n);
}

/* ---- WebView2 Runtime discovery (mirrors mygo/internal/webview2/webview2.go) ---- */

static bool reg_read_str32(HKEY root, const wchar_t *subkey, const wchar_t *name, wchar_t *out, size_t cap) {
    HKEY key = NULL;
    if (RegOpenKeyExW(root, subkey, 0, KEY_QUERY_VALUE | KEY_WOW64_32KEY, &key) != ERROR_SUCCESS) {
        return false;
    }
    DWORD typ = 0, bytes = (DWORD)(cap * sizeof(wchar_t));
    LONG rc = RegQueryValueExW(key, name, NULL, &typ, (LPBYTE)out, &bytes);
    RegCloseKey(key);
    if (rc != ERROR_SUCCESS || (typ != REG_SZ && typ != REG_EXPAND_SZ) || bytes < sizeof(wchar_t)) {
        return false;
    }
    out[cap - 1] = L'\0';
    return out[0] != L'\0';
}

static bool wv2_client_dll_in(const wchar_t *dir, wchar_t *out_dll, size_t cap) {
    wchar_t browser[1024];
    swprintf(browser, sizeof(browser) / sizeof(browser[0]), L"%s\\msedgewebview2.exe", dir);
    if (GetFileAttributesW(browser) == INVALID_FILE_ATTRIBUTES) return false;
#if defined(_M_ARM64) || defined(__aarch64__)
    const wchar_t *arch = L"arm64";
#else
    const wchar_t *arch = L"x64";
#endif
    swprintf(out_dll, cap, L"%s\\EBWebView\\%s\\EmbeddedBrowserWebView.dll", dir, arch);
    return GetFileAttributesW(out_dll) != INVALID_FILE_ATTRIBUTES;
}

static int compare_dotted_versions(const wchar_t *a, const wchar_t *b) {
    const wchar_t *pa = wcsrchr(a, L'\\');
    const wchar_t *pb = wcsrchr(b, L'\\');
    pa = pa ? pa + 1 : a;
    pb = pb ? pb + 1 : b;
    for (int i = 0; i < 4; i++) {
        long va = wcstol(pa, (wchar_t **)&pa, 10);
        long vb = wcstol(pb, (wchar_t **)&pb, 10);
        if (va != vb) return va < vb ? -1 : 1;
        if (*pa == L'.') pa++;
        if (*pb == L'.') pb++;
    }
    return 0;
}

static bool find_webview2_client(wchar_t *out_dll, size_t cap, bool *out_fixed) {
    *out_fixed = false;
    wchar_t fixed_dir[1024];
    DWORD n = GetEnvironmentVariableW(L"WEBVIEW2_BROWSER_EXECUTABLE_FOLDER", fixed_dir,
                                      (DWORD)(sizeof(fixed_dir) / sizeof(fixed_dir[0])));
    if (n > 0 && n < sizeof(fixed_dir) / sizeof(fixed_dir[0])) {
        if (wv2_client_dll_in(fixed_dir, out_dll, cap)) {
            *out_fixed = true;
            return true;
        }
        return false;
    }

    static const wchar_t *CHANNELS[4] = {
        L"{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}", /* Stable (Evergreen) */
        L"{2CD8A007-E189-409D-A2C8-9AF4EF3C72AA}", /* Beta */
        L"{0D50BFEC-CD6A-4F9A-964C-C7416E3ACB10}", /* Dev */
        L"{65C35B14-6C1D-4122-AC46-7148CC9D6497}"  /* Canary */
    };
    HKEY roots[2] = { HKEY_LOCAL_MACHINE, HKEY_CURRENT_USER };
    for (int c = 0; c < 4; c++) {
        wchar_t best_dir[1024] = {0};
        wchar_t best_dll[1024] = {0};
        for (int r = 0; r < 2; r++) {
            wchar_t subkey[256];
            swprintf(subkey, sizeof(subkey) / sizeof(subkey[0]),
                     L"SOFTWARE\\Microsoft\\EdgeUpdate\\ClientState\\%s", CHANNELS[c]);
            wchar_t dir[1024];
            wchar_t dll[1024];
            if (!reg_read_str32(roots[r], subkey, L"EBWebView", dir, sizeof(dir) / sizeof(dir[0]))) {
                continue;
            }
            if (!wv2_client_dll_in(dir, dll, sizeof(dll) / sizeof(dll[0]))) {
                continue;
            }
            if (!best_dir[0] || compare_dotted_versions(dir, best_dir) > 0) {
                wcsncpy(best_dir, dir, sizeof(best_dir) / sizeof(best_dir[0]) - 1);
                wcsncpy(best_dll, dll, sizeof(best_dll) / sizeof(best_dll[0]) - 1);
            }
        }
        if (best_dll[0]) {
            wcsncpy(out_dll, best_dll, cap - 1);
            out_dll[cap - 1] = L'\0';
            return true;
        }
    }
    return false;
}

/* ---- Main App Struct ---- */

struct mw_win_app {
    mw_win_config_t cfg;
    mw_instance_t *inst;
    mw_memory_t memory;
    mw_sidecar_t *sc;

    char log_path[1100];
    char locale_path[1100];
    char open_print[128];

    HWND hwnd;
    HMODULE wv2_dll;
    void *wv2_env;
    void *wv2_ctl;
    void *wv2_wv;
    bool wv2_ready;
    int wv2_retries;
    bool wv2_tried_no_opts;

    mw_phase_t phase;
    int paints;
    int latest_paint;
    char latest_token[MW_TOKEN_HEX_LEN + 1];
    bool settled;
    bool has_pending_phase;

    mw_atomic_int_t lang;
    bool has_explicit_lang;
    mw_theme_t theme;
    mw_reports_t looks;
    mw_wheel_t wheel;
    double zoom;

    bool fullscreen;
    WINDOWPLACEMENT saved_placement;
    DWORD saved_style;

    bool printing;
    bool leaving;
    mw_atomic_int_t asking;
    mw_atomic_int_t ending;

    HANDLE quit_gate_th;
    HANDLE quit_wait_th;

    HANDLE save_ev;
    HANDLE save_thread;
    mw_atomic_int_t save_stop;

#ifdef MARKITAI_E2E
    mw_win_e2e_t *e2e_srv;
#endif
};

static const mw_texts_t *app_texts(mw_win_app_t *app) {
    return mw_texts_for(app ? (mw_lang_t)mw_atomic_load(&app->lang) : MW_LANG_EN);
}

static const mw_texts_t *sidecar_texts_cb(void *ctx) {
    return app_texts((mw_win_app_t *)ctx);
}

static bool app_is_dark(const mw_win_app_t *app) {
    if (app->theme == MW_THEME_DARK) return true;
    if (app->theme == MW_THEME_LIGHT) return false;
    return win_system_is_dark();
}

static void apply_window_theme(mw_win_app_t *app) {
    bool dark = app_is_dark(app);
    if (app->hwnd) {
        BOOL v = dark ? TRUE : FALSE;
        /* DWMWA_USE_IMMERSIVE_DARK_MODE = 20 (Win10 20H1+ & Win11) */
        (void)DwmSetWindowAttribute(app->hwnd, 20, &v, sizeof(v));
    }
    if (app->wv2_ctl) {
        void *ctl2 = mw_com_qi(app->wv2_ctl, &MW_IID_ICoreWebView2Controller2);
        if (ctl2) {
            typedef HRESULT (STDMETHODCALLTYPE *put_bg_fn)(void *, mw_wv2_color_t);
            mw_wv2_color_t col = dark ? (mw_wv2_color_t){255, 0x09, 0x09, 0x0b}
                                      : (mw_wv2_color_t){255, 0xfa, 0xfa, 0xfa};
            ((put_bg_fn)mw_vtbl(ctl2)[WV2_CTL2_PUT_DEFAULT_BG_COLOR])(ctl2, col);
            mw_com_release(ctl2);
        }
    }
}

static void load_saved_locale(mw_win_app_t *app) {
    mw_atomic_store(&app->lang, (int)win_system_lang());
    app->has_explicit_lang = false;

    wchar_t *wpath = mw_utf8_to_wide(app->locale_path);
    if (wpath) {
        FILE *f = _wfopen(wpath, L"rb");
        free(wpath);
        if (f) {
            char buf[32];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            fclose(f);
            buf[n] = '\0';
            while (n > 0 && isspace((unsigned char)buf[n - 1])) buf[--n] = '\0';
            mw_lang_t parsed = MW_LANG_EN;
            if (mw_parse_lang_exact(buf, &parsed)) {
                mw_atomic_store(&app->lang, (int)parsed);
                app->has_explicit_lang = true;
            }
        }
    }
}

static void save_locale(mw_win_app_t *app, mw_lang_t lang) {
    wchar_t *wpath = mw_utf8_to_wide(app->locale_path);
    if (!wpath) return;
    (void)mw_mkdir_p(app->cfg.user_data_dir, 0700);
    const char *code = mw_texts_for(lang)->lang_code;
    DWORD len = (DWORD)strlen(code);
    for (int attempt = 0; attempt < 10; attempt++) {
        HANDLE h = CreateFileW(wpath, GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                               NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            (void)WriteFile(h, code, len, &written, NULL);
            CloseHandle(h);
            break;
        }
        DWORD err = GetLastError();
        if (err != ERROR_SHARING_VIOLATION && err != ERROR_ACCESS_DENIED) break;
        Sleep((DWORD)(20 * (attempt + 1)));
    }
    free(wpath);
}

static unsigned __stdcall memory_save_thread(void *arg) {
    mw_win_app_t *app = (mw_win_app_t *)arg;
    for (;;) {
        WaitForSingleObject(app->save_ev, INFINITE);
        bool stopping = mw_atomic_load(&app->save_stop) != 0;
        if (mw_memory_save(&app->memory) != 0) {
            fprintf(stderr, "markitai: failed to save web.json\n");
        }
        if (stopping) {
            break;
        }
    }
    return 0;
}

static void trigger_memory_save(mw_win_app_t *app) {
    if (app->save_thread && app->save_ev) {
        SetEvent(app->save_ev);
    } else if (mw_memory_save(&app->memory) != 0) {
        fprintf(stderr, "markitai: failed to save web.json\n");
    }
}

static void show_warning_win(mw_win_app_t *app, const char *title, const char *detail) {
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        fprintf(stderr, "markitai warning: %s: %s\n", title ? title : "", detail ? detail : "");
        return;
    }
#endif
    mw_buf_t msg;
    mw_buf_init(&msg);
    if (title && title[0]) mw_buf_append_str(&msg, title);
    if (detail && detail[0]) {
        if (msg.len > 0) mw_buf_append_str(&msg, "\n\n");
        mw_buf_append_str(&msg, detail);
    }
    wchar_t *wmsg = mw_utf8_to_wide(msg.data ? msg.data : "");
    wchar_t *wcap = mw_utf8_to_wide(app->cfg.app_name);
    if (wmsg && wcap) {
        MessageBoxW(app->hwnd, wmsg, wcap, MB_OK | MB_ICONWARNING);
    }
    free(wmsg);
    free(wcap);
    mw_buf_free(&msg);
}

static void open_external_url(mw_win_app_t *app, const char *url) {
    if (!url || !url[0]) return;
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        char path[1100];
        snprintf(path, sizeof(path), "%s\\external", app->cfg.e2e_dir);
        wchar_t *wp = mw_utf8_to_wide(path);
        if (wp) {
            FILE *f = _wfopen(wp, L"ab");
            if (f) {
                fprintf(f, "%s\n", url);
                fclose(f);
            }
            free(wp);
        }
        return;
    }
#endif
    wchar_t *wurl = mw_utf8_to_wide(url);
    if (wurl) {
        ShellExecuteW(app->hwnd, L"open", wurl, NULL, NULL, SW_SHOWNORMAL);
        free(wurl);
    }
}

static void open_log_in_explorer(mw_win_app_t *app) {
    wchar_t *wlog = mw_utf8_to_wide(app->log_path);
    if (!wlog) return;
    if (GetFileAttributesW(wlog) != INVALID_FILE_ATTRIBUTES) {
        wchar_t arg[1200];
        swprintf(arg, sizeof(arg) / sizeof(arg[0]), L"/select,\"%s\"", wlog);
        ShellExecuteW(app->hwnd, L"open", L"explorer.exe", arg, NULL, SW_SHOWNORMAL);
    } else {
        wchar_t *wdir = mw_utf8_to_wide(app->cfg.logs_dir);
        if (wdir) {
            ShellExecuteW(app->hwnd, L"open", wdir, NULL, NULL, SW_SHOWNORMAL);
            free(wdir);
        }
    }
    free(wlog);
}

static bool save_as_suggested(mw_win_app_t *app, const char *suggested, char *out, size_t cap) {
    if (!out || cap == 0) return false;
    out[0] = '\0';
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        char mode[64];
        wchar_t wmode[64];
        DWORD n = GetEnvironmentVariableW(L"MARKITAI_WEB_E2E_SAVE", wmode, 64);
        if (n > 0 && n < 64) {
            char *u = mw_wide_to_utf8(wmode);
            if (u) {
                snprintf(mode, sizeof(mode), "%s", u);
                free(u);
                if (strcmp(mode, "cancel") == 0) return false;
            }
        }
        char saved_dir[1100];
        snprintf(saved_dir, sizeof(saved_dir), "%s\\saved", app->cfg.e2e_dir);
        if (mw_mkdir_p(saved_dir, 0700) != 0) return false;
        snprintf(out, cap, "%s\\%s", saved_dir, path_basename_win(suggested));
        return true;
    }
#endif

    IFileSaveDialog *dlg = NULL;
    HRESULT hr = CoCreateInstance(&CLSID_FileSaveDialog, NULL, CLSCTX_INPROC_SERVER,
                                  &IID_IFileSaveDialog, (void **)&dlg);
    if (FAILED(hr) || !dlg) return false;

    DWORD opts = 0;
    if (SUCCEEDED(dlg->lpVtbl->GetOptions(dlg, &opts))) {
        dlg->lpVtbl->SetOptions(dlg, opts | FOS_OVERWRITEPROMPT | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM);
    }

    const char *base = path_basename_win(suggested);
    const char *dot_ext = path_extension_win(suggested);
    wchar_t *wbase = mw_utf8_to_wide(base);
    if (wbase) {
        dlg->lpVtbl->SetFileName(dlg, wbase);
        free(wbase);
    }

    /* Set default directory to downloads_dir */
    wchar_t *wdir = mw_utf8_to_wide(app->cfg.downloads_dir);
    if (wdir) {
        IShellItem *folder = NULL;
        if (SUCCEEDED(SHCreateItemFromParsingName(wdir, NULL, &IID_IShellItem, (void **)&folder)) && folder) {
            dlg->lpVtbl->SetFolder(dlg, folder);
            folder->lpVtbl->Release(folder);
        }
        free(wdir);
    }

    /* Set file type filter + default extension */
    wchar_t wspec[64] = {0};
    wchar_t wlabel[64] = {0};
    if (dot_ext[0] == '.' && dot_ext[1] != '\0') {
        const char *ext = dot_ext + 1;
        const char *label = mw_format_label(ext);
        char spec_u8[64];
        snprintf(spec_u8, sizeof(spec_u8), "*.%s", ext);
        wchar_t *ws = mw_utf8_to_wide(spec_u8);
        wchar_t *wl = mw_utf8_to_wide(label);
        wchar_t *we = mw_utf8_to_wide(ext);
        if (ws && wl) {
            wcsncpy(wspec, ws, 63);
            wcsncpy(wlabel, wl, 63);
            COMDLG_FILTERSPEC filters[2] = {
                { wlabel, wspec },
                { L"All Files (*.*)", L"*.*" }
            };
            dlg->lpVtbl->SetFileTypes(dlg, 2, filters);
            dlg->lpVtbl->SetFileTypeIndex(dlg, 1);
        }
        if (we) {
            dlg->lpVtbl->SetDefaultExtension(dlg, we);
            free(we);
        }
        free(ws);
        free(wl);
    }

    bool ok = false;
    if (SUCCEEDED(dlg->lpVtbl->Show(dlg, app->hwnd))) {
        IShellItem *item = NULL;
        if (SUCCEEDED(dlg->lpVtbl->GetResult(dlg, &item)) && item) {
            PWSTR wres = NULL;
            if (SUCCEEDED(item->lpVtbl->GetDisplayName(item, SIGDN_FILESYSPATH, &wres)) && wres) {
                char *chosen = mw_wide_to_utf8(wres);
                CoTaskMemFree(wres);
                if (chosen) {
                    const char *chosen_ext = path_extension_win(chosen);
                    bool appended = (dot_ext[0] != '\0' && !mw_format_ext_matches(dot_ext, chosen_ext));
                    int nw = 0;
                    if (appended) {
                        nw = snprintf(out, cap, "%s%s", chosen, dot_ext);
                    } else {
                        nw = snprintf(out, cap, "%s", chosen);
                    }
                    free(chosen);
                    ok = nw > 0 && (size_t)nw < cap;
                    if (ok && appended) {
                        wchar_t *wout = mw_utf8_to_wide(out);
                        if (wout && GetFileAttributesW(wout) != INVALID_FILE_ATTRIBUTES) {
                            const mw_texts_t *t = app_texts(app);
                            char head[512];
                            mw_fmt_exists(t, path_basename_win(out), head, sizeof(head));
                            mw_buf_t body;
                            mw_buf_init(&body);
                            mw_buf_append_str(&body, head);
                            if (t->exists_detail && t->exists_detail[0]) {
                                mw_buf_append_str(&body, "\n\n");
                                mw_buf_append_str(&body, t->exists_detail);
                            }
                            wchar_t *wbody = mw_utf8_to_wide(body.data ? body.data : "");
                            wchar_t *wcap = mw_utf8_to_wide(app->cfg.app_name);
                            int ans = (wbody && wcap)
                                ? MessageBoxW(app->hwnd, wbody, wcap, MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2)
                                : IDNO;
                            free(wbody);
                            free(wcap);
                            mw_buf_free(&body);
                            if (ans != IDYES) {
                                out[0] = '\0';
                                ok = false;
                            }
                        }
                        free(wout);
                    }
                }
            }
            item->lpVtbl->Release(item);
        }
    }
    dlg->lpVtbl->Release(dlg);
    return ok;
}

/* ---- WebView2 helper wrappers ---- */

static void wv2_exec_script_fire(mw_win_app_t *app, const char *js) {
    if (!app->wv2_wv || !js) return;
    wchar_t *wjs = mw_utf8_to_wide(js);
    if (!wjs) return;
    typedef HRESULT (STDMETHODCALLTYPE *exec_fn)(void *, LPCWSTR, void *);
    ((exec_fn)mw_vtbl(app->wv2_wv)[WV2_EXECUTE_SCRIPT])(app->wv2_wv, wjs, NULL);
    free(wjs);
}

static void wv2_set_zoom(mw_win_app_t *app, double factor) {
    app->zoom = factor;
    if (!app->wv2_ctl) return;
    typedef HRESULT (STDMETHODCALLTYPE *put_zoom_fn)(void *, double);
    ((put_zoom_fn)mw_vtbl(app->wv2_ctl)[WV2_CTL_PUT_ZOOM_FACTOR])(app->wv2_ctl, factor);
}

static void wv2_resize(mw_win_app_t *app) {
    if (!app->wv2_ctl || !app->hwnd) return;
    RECT rc;
    GetClientRect(app->hwnd, &rc);
    typedef HRESULT (STDMETHODCALLTYPE *put_bounds_fn)(void *, RECT);
    ((put_bounds_fn)mw_vtbl(app->wv2_ctl)[WV2_CTL_PUT_BOUNDS])(app->wv2_ctl, rc);
}

static void toggle_fullscreen(mw_win_app_t *app) {
    if (!app->hwnd) return;
    if (!app->fullscreen) {
        app->saved_style = (DWORD)GetWindowLongPtrW(app->hwnd, GWL_STYLE);
        app->saved_placement.length = sizeof(app->saved_placement);
        GetWindowPlacement(app->hwnd, &app->saved_placement);
        MONITORINFO mi;
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(MonitorFromWindow(app->hwnd, MONITOR_DEFAULTTOPRIMARY), &mi)) {
            SetWindowLongPtrW(app->hwnd, GWL_STYLE, app->saved_style & ~(DWORD)WS_OVERLAPPEDWINDOW);
            SetWindowPos(app->hwnd, HWND_TOP,
                         mi.rcMonitor.left, mi.rcMonitor.top,
                         mi.rcMonitor.right - mi.rcMonitor.left,
                         mi.rcMonitor.bottom - mi.rcMonitor.top,
                         SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
            app->fullscreen = true;
        }
    } else {
        SetWindowLongPtrW(app->hwnd, GWL_STYLE, app->saved_style);
        SetWindowPlacement(app->hwnd, &app->saved_placement);
        SetWindowPos(app->hwnd, NULL, 0, 0, 0, 0,
                     SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED);
        app->fullscreen = false;
    }
}

/* ---- DevTools generic helper (used by both PDF export and E2E eval) ---- */

typedef struct {
    void (*done)(bool ok, const char *result_json, const char *err, void *ctx);
    void *ctx;
} devtools_cb_ctx_t;

static HRESULT on_devtools_done(void *ctx, uintptr_t a1, uintptr_t a2) {
    devtools_cb_ctx_t *dc = (devtools_cb_ctx_t *)ctx;
    HRESULT hr = (HRESULT)a1;
    LPCWSTR wres = (LPCWSTR)a2;
    if (dc && dc->done) {
        if (FAILED(hr)) {
            char msg[128];
            snprintf(msg, sizeof(msg), "DevTools call failed (0x%08X)", (unsigned int)hr);
            dc->done(false, NULL, msg, dc->ctx);
        } else {
            char *res = wres ? mw_wide_to_utf8(wres) : strdup("{}");
            dc->done(true, res ? res : "{}", NULL, dc->ctx);
            free(res);
        }
        dc->done = NULL;
    }
    return S_OK;
}

static void on_devtools_destroy(void *ctx) {
    devtools_cb_ctx_t *dc = (devtools_cb_ctx_t *)ctx;
    if (dc) {
        if (dc->done) {
            dc->done(false, NULL, "devtools call cancelled", dc->ctx);
        }
        free(dc);
    }
}

bool mw_win_app_devtools(mw_win_app_t *app, const char *method, const char *params_json,
                         void (*done)(bool ok, const char *result_json, const char *err, void *ctx),
                         void *ctx) {
    if (!app || !app->wv2_wv || !method) return false;
    wchar_t *wmethod = mw_utf8_to_wide(method);
    wchar_t *wparams = mw_utf8_to_wide(params_json ? params_json : "{}");
    devtools_cb_ctx_t *dc = (devtools_cb_ctx_t *)calloc(1, sizeof(*dc));
    mw_wv2_handler_t *h = dc ? mw_wv2_handler_new(on_devtools_done, on_devtools_destroy, dc) : NULL;
    if (!wmethod || !wparams || !dc || !h) {
        free(wmethod);
        free(wparams);
        if (h) mw_com_release(h);
        else free(dc);
        return false;
    }
    dc->done = done;
    dc->ctx = ctx;
    typedef HRESULT (STDMETHODCALLTYPE *cdp_fn)(void *, LPCWSTR, LPCWSTR, void *);
    HRESULT hr = ((cdp_fn)mw_vtbl(app->wv2_wv)[WV2_CALL_DEVTOOLS_METHOD])(app->wv2_wv, wmethod, wparams, h);
    if (FAILED(hr)) {
        /* Disarm destructor callback so synchronous failure has a single owner (the caller). */
        dc->done = NULL;
    }
    mw_com_release(h);
    free(wmethod);
    free(wparams);
    return SUCCEEDED(hr);
}

/* ---- Programmatic A4 PDF export (Page.printToPDF via WebView2 CDP) ---- */

typedef struct {
    mw_win_app_t *app;
    char title[512];
} pdf_ctx_t;

static void on_pdf_cdp_done(bool ok, const char *result_json, const char *err, void *ctx) {
    pdf_ctx_t *pc = (pdf_ctx_t *)ctx;
    mw_win_app_t *app = pc->app;
    app->printing = false;

    wv2_exec_script_fire(app,
        "document.documentElement.style.removeProperty('color-scheme');"
        "dispatchEvent(new Event('afterprint'));");

    const mw_texts_t *t = app_texts(app);
    if (!ok || !result_json) {
        show_warning_win(app, t->save_failed, err ? err : "printing to PDF failed");
        free(pc);
        return;
    }

    /* Extract "data":"<base64>" directly (result_json can be multi-MB for rich PDFs). */
    const char *key = strstr(result_json, "\"data\"");
    const char *q1 = key ? strchr(key + 6, '"') : NULL;
    const char *q2 = q1 ? strchr(q1 + 1, '"') : NULL;
    if (!q1 || !q2 || q2 <= q1 + 1) {
        show_warning_win(app, t->save_failed, "missing PDF data from printToPDF");
        free(pc);
        return;
    }
    size_t b64_len = (size_t)(q2 - (q1 + 1));
    char *b64 = (char *)malloc(b64_len + 1);
    if (!b64) {
        free(pc);
        return;
    }
    memcpy(b64, q1 + 1, b64_len);
    b64[b64_len] = '\0';

    size_t pdf_len = 0;
    unsigned char *pdf_bytes = mw_base64_decode(b64, &pdf_len);
    free(b64);

    char safe_name[256];
    mw_file_name(pc->title, safe_name, sizeof(safe_name));
    free(pc);

    if (!pdf_bytes || pdf_len == 0) {
        free(pdf_bytes);
        show_warning_win(app, t->save_failed, "empty PDF data");
        return;
    }

    char suggested[1400], dest[1400];
    snprintf(suggested, sizeof(suggested), "%s\\%s.pdf", app->cfg.downloads_dir, safe_name);
    if (save_as_suggested(app, suggested, dest, sizeof(dest))) {
        wchar_t *wdst = mw_utf8_to_wide(dest);
        wchar_t *wtmp = NULL;
        HANDLE hf = INVALID_HANDLE_VALUE;
        bool wrote = false;
        if (wdst) {
            DWORD pid = GetCurrentProcessId();
            for (unsigned int seq = 0; seq < 16; seq++) {
                char tmp[1464];
                int n = snprintf(tmp, sizeof(tmp), "%s.%lu.%u.tmp", dest, (unsigned long)pid, seq);
                if (n <= 0 || (size_t)n >= sizeof(tmp)) break;
                wtmp = mw_utf8_to_wide(tmp);
                if (!wtmp) break;
                hf = CreateFileW(wtmp, GENERIC_WRITE, 0, NULL, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
                if (hf != INVALID_HANDLE_VALUE) break;
                DWORD cerr = GetLastError();
                free(wtmp);
                wtmp = NULL;
                if (cerr != ERROR_FILE_EXISTS) break;
            }
            if (hf != INVALID_HANDLE_VALUE && wtmp) {
                size_t off = 0;
                wrote = true;
                while (off < pdf_len) {
                    DWORD chunk = 0;
                    DWORD want = (pdf_len - off > 0x100000u) ? 0x100000u : (DWORD)(pdf_len - off);
                    if (!WriteFile(hf, pdf_bytes + off, want, &chunk, NULL) || chunk == 0) {
                        wrote = false;
                        break;
                    }
                    off += (size_t)chunk;
                }
                if (!CloseHandle(hf)) wrote = false;
                if (wrote) {
                    BOOL moved = FALSE;
                    for (int attempt = 0; attempt < 10; attempt++) {
                        moved = MoveFileExW(wtmp, wdst, MOVEFILE_REPLACE_EXISTING);
                        if (moved) break;
                        DWORD move_err = GetLastError();
                        if (move_err != ERROR_SHARING_VIOLATION && move_err != ERROR_ACCESS_DENIED) break;
                        Sleep((DWORD)(25 * (attempt + 1)));
                    }
                    if (!moved) wrote = false;
                }
                if (!wrote) DeleteFileW(wtmp);
            }
        }
        free(wtmp);
        free(wdst);
        if (!wrote) {
            show_warning_win(app, t->save_failed, "could not write PDF file");
        }
    }
    free(pdf_bytes);
}

static HRESULT on_pdf_prep_done(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1; (void)a2;
    pdf_ctx_t *pc = (pdf_ctx_t *)ctx;
    mw_win_app_t *app = pc->app;
    /* A4 = 210x297mm = 8.2677165 x 11.6929134 in; margins 14mm / 12mm = 0.5511811 / 0.4724409 in. */
    const char *params =
        "{\"landscape\":false,\"printBackground\":true,"
        "\"paperWidth\":8.2677165,\"paperHeight\":11.6929134,"
        "\"marginTop\":0.5511811,\"marginRight\":0.4724409,"
        "\"marginBottom\":0.5511811,\"marginLeft\":0.4724409,"
        "\"preferCSSPageSize\":false}";
    if (!mw_win_app_devtools(app, "Page.printToPDF", params, on_pdf_cdp_done, pc)) {
        app->printing = false;
        wv2_exec_script_fire(app,
            "document.documentElement.style.removeProperty('color-scheme');"
            "dispatchEvent(new Event('afterprint'));");
        free(pc);
    }
    return S_OK;
}

static void start_print_pdf(mw_win_app_t *app) {
    if (app->printing || !app->wv2_wv) return;
    app->printing = true;
    pdf_ctx_t *pc = (pdf_ctx_t *)calloc(1, sizeof(*pc));
    if (!pc) {
        app->printing = false;
        return;
    }
    pc->app = app;

    /* Grab current document title for suggested filename */
    typedef HRESULT (STDMETHODCALLTYPE *get_title_fn)(void *, LPWSTR *);
    LPWSTR wtitle = NULL;
    if (SUCCEEDED(((get_title_fn)mw_vtbl(app->wv2_wv)[WV2_GET_DOCUMENT_TITLE])(app->wv2_wv, &wtitle)) && wtitle) {
        char *u = take_cotask_utf8(wtitle);
        if (u) {
            snprintf(pc->title, sizeof(pc->title), "%s", u);
            free(u);
        }
    }

    mw_wv2_handler_t *h = mw_wv2_handler_new(on_pdf_prep_done, NULL, pc);
    if (!h) {
        app->printing = false;
        free(pc);
        return;
    }
    const wchar_t *prep_js =
        L"document.documentElement.style.setProperty('color-scheme', 'light');"
        L"dispatchEvent(new Event('beforeprint'));";
    typedef HRESULT (STDMETHODCALLTYPE *exec_fn)(void *, LPCWSTR, void *);
    HRESULT hr = ((exec_fn)mw_vtbl(app->wv2_wv)[WV2_EXECUTE_SCRIPT])(app->wv2_wv, prep_js, h);
    mw_com_release(h);
    if (FAILED(hr)) {
        app->printing = false;
        free(pc);
    }
}

/* ---- Painting phases into WebView2 ---- */

static void paint_phase(mw_win_app_t *app) {
    if (!app->wv2_ready || !app->wv2_wv) {
        app->has_pending_phase = true;
        return;
    }
    app->has_pending_phase = false;
    int paint_id = 0;
    if (app->phase.kind != MW_PHASE_READY) {
        paint_id = ++app->paints;
        app->latest_paint = paint_id;
        app->latest_token[0] = '\0';
    } else {
        app->latest_paint = 0;
        snprintf(app->latest_token, sizeof(app->latest_token), "%s", app->phase.child.token);
    }

    mw_page_t page;
    mw_render_page(&app->phase, app_texts(app), paint_id, &page);
    if (!page.url && !page.html) {
        mw_page_free(&page);
        return;
    }
    app->settled = false;
    if (page.url) {
        wchar_t *wurl = mw_utf8_to_wide(page.url);
        if (wurl) {
            typedef HRESULT (STDMETHODCALLTYPE *nav_fn)(void *, LPCWSTR);
            ((nav_fn)mw_vtbl(app->wv2_wv)[WV2_NAVIGATE])(app->wv2_wv, wurl);
            free(wurl);
        }
    } else if (page.html) {
        wchar_t *whtml = mw_utf8_to_wide(page.html);
        if (whtml) {
            typedef HRESULT (STDMETHODCALLTYPE *navstr_fn)(void *, LPCWSTR);
            ((navstr_fn)mw_vtbl(app->wv2_wv)[WV2_NAVIGATE_TO_STRING])(app->wv2_wv, whtml);
            free(whtml);
        }
    }
    mw_page_free(&page);
}

/* ---- WebMessage JSON array parser for Shown / Look / Key / Wheel ---- */

static bool json_parse_string_at(const char **pp, char *out, size_t cap) {
    const char *p = *pp;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    if (*p != '"') return false;
    p++;
    size_t len = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\' && *p) {
            char e = *p++;
            switch (e) {
                case '"': c = '"'; break;
                case '\\': c = '\\'; break;
                case '/': c = '/'; break;
                case 'n': c = '\n'; break;
                case 'r': c = '\r'; break;
                case 't': c = '\t'; break;
                default: c = e; break;
            }
        }
        if (out && len + 1 < cap) out[len++] = c;
    }
    if (*p == '"') p++;
    if (out && cap > 0) out[len] = '\0';
    *pp = p;
    return true;
}

static void focus_window_hwnd(HWND hwnd) {
    if (!hwnd) return;
    if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
    ShowWindow(hwnd, SW_SHOW);
    if (!SetForegroundWindow(hwnd)) {
        FLASHWINFO fi;
        memset(&fi, 0, sizeof(fi));
        fi.cbSize = sizeof(fi);
        fi.hwnd = hwnd;
        fi.dwFlags = FLASHW_TRAY | FLASHW_TIMERNOFG;
        fi.uCount = 3;
        FlashWindowEx(&fi);
    }
}

static void handle_web_message(mw_win_app_t *app, const char *json) {
    if (!json) return;
    char method[32];
    if (!mw_json_get_string(json, "method", method, sizeof(method))) return;
    const char *args = strstr(json, "\"args\"");
    if (!args) return;
    args = strchr(args, '[');
    if (!args) return;
    args++;

    if (strcmp(method, "Shown") == 0) {
        char *end = NULL;
        long paint = strtol(args, &end, 10);
        const char *p = end ? strchr(end, ',') : NULL;
        char token[128] = {0};
        if (p) {
            p++;
            (void)json_parse_string_at(&p, token, sizeof(token));
        }
        bool current = ((int)paint == app->latest_paint && strcmp(token, app->latest_token) == 0);
        bool stale = app->settled && !current;
        app->settled = current;
        if (stale) {
            /* History back/forward landed on a stale page: re-paint current phase! */
            paint_phase(app);
        }
    } else if (strcmp(method, "Look") == 0) {
        const char *p = args;
        char lang_s[64] = {0}, theme_s[64] = {0}, doc_s[64] = {0};
        int n = 0;
        if (!json_parse_string_at(&p, lang_s, sizeof(lang_s))) return;
        p = strchr(p, ','); if (!p) return; p++;
        if (!json_parse_string_at(&p, theme_s, sizeof(theme_s))) return;
        p = strchr(p, ','); if (!p) return; p++;
        if (!json_parse_string_at(&p, doc_s, sizeof(doc_s))) return;
        p = strchr(p, ','); if (!p) return; p++;
        n = (int)strtol(p, NULL, 10);

        if (!mw_reports_newer(&app->looks, doc_s, n)) return;
        mw_look_t lk = mw_look_of(lang_s, theme_s);
        if (lk.has_lang) {
            mw_lang_t cur_lang = (mw_lang_t)mw_atomic_load(&app->lang);
            if (!app->has_explicit_lang || cur_lang != lk.lang) {
                mw_atomic_store(&app->lang, (int)lk.lang);
                app->has_explicit_lang = true;
                save_locale(app, lk.lang);
                localize_win_dialogs(lk.lang);
            }
        }
        app->theme = lk.theme;
        mw_memory_set_theme(&app->memory, lk.theme);
        trigger_memory_save(app);
        apply_window_theme(app);
    } else if (strcmp(method, "Key") == 0) {
        const char *p = args;
        char name[32] = {0};
        if (!json_parse_string_at(&p, name, sizeof(name))) return;
        if (strcmp(name, "zoom-in") == 0) {
            wv2_set_zoom(app, mw_next_zoom(app->zoom, true));
        } else if (strcmp(name, "zoom-out") == 0) {
            wv2_set_zoom(app, mw_next_zoom(app->zoom, false));
        } else if (strcmp(name, "zoom-reset") == 0) {
            wv2_set_zoom(app, 1.0);
        } else if (strcmp(name, "full-screen") == 0) {
            toggle_fullscreen(app);
        }
    } else if (strcmp(method, "Wheel") == 0) {
        double delta = strtod(args, NULL);
        int step = mw_wheel_add_linux(&app->wheel, delta * app->zoom);
        if (step > 0) wv2_set_zoom(app, mw_next_zoom(app->zoom, true));
        else if (step < 0) wv2_set_zoom(app, mw_next_zoom(app->zoom, false));
    } else if (strcmp(method, "FocusWindow") == 0) {
        focus_window_hwnd(app->hwnd);
    }
}

/* ---- WebView2 Event Handlers ---- */

static HRESULT on_nav_starting(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *get_uri_fn)(void *, LPWSTR *);
    typedef HRESULT (STDMETHODCALLTYPE *get_bool_fn)(void *, BOOL *);
    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);
    LPWSTR wuri = NULL;
    if (SUCCEEDED(((get_uri_fn)mw_vtbl(args)[WV2_NAV_START_GET_URI])(args, &wuri)) && wuri) {
        char *uri = take_cotask_utf8(wuri);
        if (uri) {
            if (!mw_stays(&app->phase, uri)) {
                BOOL user_init = FALSE;
                (void)((get_bool_fn)mw_vtbl(args)[WV2_NAV_START_GET_USER_INIT])(args, &user_init);
                ((put_bool_fn)mw_vtbl(args)[WV2_NAV_START_PUT_CANCEL])(args, TRUE);
                if (user_init && mw_route(uri, app->open_print) == MW_REQ_EXTERNAL) {
                    open_external_url(app, uri);
                }
            }
            free(uri);
        }
    }
    return S_OK;
}

static HRESULT on_web_resource_requested(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args || !app->wv2_env) return S_OK;

    typedef HRESULT (STDMETHODCALLTYPE *get_int_fn)(void *, int *);
    typedef HRESULT (STDMETHODCALLTYPE *get_ptr_fn)(void *, void **);
    typedef HRESULT (STDMETHODCALLTYPE *get_uri_fn)(void *, LPWSTR *);
    typedef HRESULT (STDMETHODCALLTYPE *create_resp_fn)(void *, IStream *, int, LPCWSTR, LPCWSTR, void **);
    typedef HRESULT (STDMETHODCALLTYPE *put_ptr_fn)(void *, void *);

    int rctx = 0;
    if (FAILED(((get_int_fn)mw_vtbl(args)[WV2_RESREQ_GET_CONTEXT])(args, &rctx)) || rctx != 1) {
        return S_OK; /* Only guard top-level DOCUMENT requests */
    }
    void *req = NULL;
    if (FAILED(((get_ptr_fn)mw_vtbl(args)[WV2_RESREQ_GET_REQUEST])(args, &req)) || !req) {
        return S_OK;
    }
    LPWSTR wuri = NULL;
    if (SUCCEEDED(((get_uri_fn)mw_vtbl(req)[WV2_REQ_GET_URI])(req, &wuri)) && wuri) {
        char *uri = take_cotask_utf8(wuri);
        if (uri) {
            bool is_http = (_strnicmp(uri, "http://", 7) == 0 || _strnicmp(uri, "https://", 8) == 0);
            if (is_http && !mw_stays(&app->phase, uri)) {
                void *resp = NULL;
                if (SUCCEEDED(((create_resp_fn)mw_vtbl(app->wv2_env)[WV2_ENV_CREATE_WEB_RESOURCE_RESP])(
                        app->wv2_env, NULL, 403, L"Blocked", L"", &resp)) && resp) {
                    ((put_ptr_fn)mw_vtbl(args)[WV2_RESREQ_PUT_RESPONSE])(args, resp);
                    mw_com_release(resp);
                }
            }
            free(uri);
        }
    }
    mw_com_release(req);
    return S_OK;
}

static HRESULT on_new_window_requested(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args) return S_OK;

    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);
    typedef HRESULT (STDMETHODCALLTYPE *get_bool_fn)(void *, BOOL *);
    typedef HRESULT (STDMETHODCALLTYPE *get_uri_fn)(void *, LPWSTR *);

    ((put_bool_fn)mw_vtbl(args)[WV2_NEWWIN_PUT_HANDLED])(args, TRUE);

    BOOL user_init = FALSE;
    (void)((get_bool_fn)mw_vtbl(args)[WV2_NEWWIN_GET_USER_INIT])(args, &user_init);

    LPWSTR wuri = NULL;
    if (SUCCEEDED(((get_uri_fn)mw_vtbl(args)[WV2_NEWWIN_GET_URI])(args, &wuri)) && wuri) {
        char *uri = take_cotask_utf8(wuri);
        if (uri) {
            mw_req_t req = mw_route(uri, app->open_print);
            switch (req) {
                case MW_REQ_PRINT:
                    if (mw_phase_offers(&app->phase, MW_REQ_PRINT)) {
                        start_print_pdf(app);
                    }
                    break;
                case MW_REQ_RETRY:
                    if (mw_phase_offers(&app->phase, MW_REQ_RETRY)) {
                        mw_sidecar_retry(app->sc);
                    }
                    break;
                case MW_REQ_STOP_NOW:
                    if (mw_phase_offers(&app->phase, MW_REQ_STOP_NOW)) {
                        mw_sidecar_stop(app->sc, MW_STOP_NOW);
                    }
                    break;
                case MW_REQ_SHOW_LOG:
                    if (mw_phase_offers(&app->phase, MW_REQ_SHOW_LOG)) {
                        open_log_in_explorer(app);
                    }
                    break;
                case MW_REQ_EXTERNAL:
                    if (user_init) {
                        open_external_url(app, uri);
                    }
                    break;
                default:
                    break;
            }
            free(uri);
        }
    }
    return S_OK;
}

static HRESULT on_permission_requested(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)ctx; (void)a1;
    void *args = (void *)a2;
    if (!args) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *put_int_fn)(void *, int);
    ((put_int_fn)mw_vtbl(args)[WV2_PERM_PUT_STATE])(args, 2 /* DENY */);
    return S_OK;
}

static HRESULT on_web_message_received(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *try_str_fn)(void *, LPWSTR *);
    LPWSTR wmsg = NULL;
    if (SUCCEEDED(((try_str_fn)mw_vtbl(args)[WV2_MSG_TRY_GET_STRING])(args, &wmsg)) && wmsg) {
        char *msg = take_cotask_utf8(wmsg);
        if (msg) {
            handle_web_message(app, msg);
            free(msg);
        }
    }
    return S_OK;
}

static HRESULT on_document_title_changed(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1; (void)a2;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    if (!app->wv2_wv || !app->hwnd) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *get_title_fn)(void *, LPWSTR *);
    LPWSTR wtitle = NULL;
    if (SUCCEEDED(((get_title_fn)mw_vtbl(app->wv2_wv)[WV2_GET_DOCUMENT_TITLE])(app->wv2_wv, &wtitle)) && wtitle) {
        char *raw = take_cotask_utf8(wtitle);
        if (raw) {
            char full[512];
            mw_window_title(raw, full, sizeof(full));
            wchar_t *wfull = mw_utf8_to_wide(full);
            if (wfull) {
                SetWindowTextW(app->hwnd, wfull);
                free(wfull);
            }
            free(raw);
        }
    }
    return S_OK;
}

typedef struct {
    mw_win_app_t *app;
    char dest[1400];
} dl_state_ctx_t;

static HRESULT on_download_state_changed(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a2;
    dl_state_ctx_t *dc = (dl_state_ctx_t *)ctx;
    void *op = (void *)a1;
    if (!dc || !op) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *get_int_fn)(void *, int *);
    int state = 0;
    if (SUCCEEDED(((get_int_fn)mw_vtbl(op)[WV2_DL_OP_GET_STATE])(op, &state))) {
        if (state == 1 /* interrupted */) {
            int reason = 0;
            (void)((get_int_fn)mw_vtbl(op)[WV2_DL_OP_GET_INTERRUPT_REASON])(op, &reason);
            char detail[128];
            snprintf(detail, sizeof(detail), "download interrupted (reason %d)", reason);
            show_warning_win(dc->app, app_texts(dc->app)->download_failed, detail);
        }
    }
    return S_OK;
}

static void on_download_state_destroy(void *ctx) {
    free(ctx);
}

static HRESULT on_download_starting(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args) return S_OK;

    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);
    typedef HRESULT (STDMETHODCALLTYPE *get_str_fn)(void *, LPWSTR *);
    typedef HRESULT (STDMETHODCALLTYPE *put_str_fn)(void *, LPCWSTR);
    typedef HRESULT (STDMETHODCALLTYPE *get_ptr_fn)(void *, void **);
    typedef HRESULT (STDMETHODCALLTYPE *add_ev_fn)(void *, void *, mw_wv2_token_t *);

    ((put_bool_fn)mw_vtbl(args)[WV2_DL_START_PUT_HANDLED])(args, TRUE);

    LPWSTR wres = NULL;
    char suggested[1400];
    snprintf(suggested, sizeof(suggested), "%s\\download", app->cfg.downloads_dir);
    if (SUCCEEDED(((get_str_fn)mw_vtbl(args)[WV2_DL_START_GET_RESULT_PATH])(args, &wres)) && wres) {
        char *orig = take_cotask_utf8(wres);
        if (orig) {
            snprintf(suggested, sizeof(suggested), "%s\\%s",
                     app->cfg.downloads_dir, path_basename_win(orig));
            free(orig);
        }
    }

    char dest[1400];
    if (!save_as_suggested(app, suggested, dest, sizeof(dest))) {
        ((put_bool_fn)mw_vtbl(args)[WV2_DL_START_PUT_CANCEL])(args, TRUE);
        return S_OK;
    }

    wchar_t *wdest = mw_utf8_to_wide(dest);
    if (!wdest) {
        ((put_bool_fn)mw_vtbl(args)[WV2_DL_START_PUT_CANCEL])(args, TRUE);
        return S_OK;
    }
    HRESULT hr_path = ((put_str_fn)mw_vtbl(args)[WV2_DL_START_PUT_RESULT_PATH])(args, wdest);
    free(wdest);
    if (FAILED(hr_path)) {
        ((put_bool_fn)mw_vtbl(args)[WV2_DL_START_PUT_CANCEL])(args, TRUE);
        return S_OK;
    }

    void *op = NULL;
    if (SUCCEEDED(((get_ptr_fn)mw_vtbl(args)[WV2_DL_START_GET_OP])(args, &op)) && op) {
        dl_state_ctx_t *dc = (dl_state_ctx_t *)calloc(1, sizeof(*dc));
        if (dc) {
            dc->app = app;
            snprintf(dc->dest, sizeof(dc->dest), "%s", dest);
            mw_wv2_handler_t *h = mw_wv2_handler_new(on_download_state_changed, on_download_state_destroy, dc);
            if (h) {
                mw_wv2_token_t tok = 0;
                ((add_ev_fn)mw_vtbl(op)[WV2_DL_OP_ADD_STATE_CHANGED])(op, h, &tok);
                mw_com_release(h);
            } else {
                free(dc);
            }
        }
        mw_com_release(op);
    }
    return S_OK;
}

static HRESULT on_window_close_requested(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1; (void)a2;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    if (app->hwnd) PostMessageW(app->hwnd, WM_CLOSE, 0, 0);
    return S_OK;
}

static HRESULT on_process_failed(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1; (void)a2;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    if (app && !app->leaving) {
        paint_phase(app);
    }
    return S_OK;
}

static bool context_menu_keep_name(bool editable, bool has_selection, const char *name) {
    if (!name || !name[0]) return false;
    if (editable) {
        static const char *EDIT_NAMES[] = {
            "undo", "redo", "cut", "copy", "paste", "pasteAndMatchStyle",
            "delete", "selectAll", "spellcheck", "emoji"
        };
        for (size_t i = 0; i < sizeof(EDIT_NAMES) / sizeof(EDIT_NAMES[0]); i++) {
            if (strcmp(name, EDIT_NAMES[i]) == 0) return true;
        }
        return false;
    }
    if (has_selection && strcmp(name, "copy") == 0) return true;
    return false;
}

static HRESULT on_context_menu_requested(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)ctx; (void)a1;
    void *args = (void *)a2;
    if (!args) return S_OK;

    typedef HRESULT (STDMETHODCALLTYPE *get_ptr_fn)(void *, void **);
    typedef HRESULT (STDMETHODCALLTYPE *get_bool_fn)(void *, BOOL *);
    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);
    typedef HRESULT (STDMETHODCALLTYPE *get_uint_fn)(void *, UINT32 *);
    typedef HRESULT (STDMETHODCALLTYPE *get_at_fn)(void *, UINT32, void **);
    typedef HRESULT (STDMETHODCALLTYPE *rem_at_fn)(void *, UINT32);
    typedef HRESULT (STDMETHODCALLTYPE *get_str_fn)(void *, LPWSTR *);
    typedef HRESULT (STDMETHODCALLTYPE *get_int_fn)(void *, int *);

    void *target = NULL;
    void *items = NULL;
    if (FAILED(((get_ptr_fn)mw_vtbl(args)[WV2_CM_REQ_GET_TARGET])(args, &target)) || !target) return S_OK;
    if (FAILED(((get_ptr_fn)mw_vtbl(args)[WV2_CM_REQ_GET_ITEMS])(args, &items)) || !items) {
        mw_com_release(target);
        return S_OK;
    }

    BOOL editable = FALSE, has_sel = FALSE;
    (void)((get_bool_fn)mw_vtbl(target)[WV2_CM_TARGET_GET_IS_EDITABLE])(target, &editable);
    (void)((get_bool_fn)mw_vtbl(target)[WV2_CM_TARGET_GET_HAS_SELECTION])(target, &has_sel);
    mw_com_release(target);

    if (!editable && !has_sel) {
        ((put_bool_fn)mw_vtbl(args)[WV2_CM_REQ_PUT_HANDLED])(args, TRUE);
        mw_com_release(items);
        return S_OK;
    }

    UINT32 count = 0;
    (void)((get_uint_fn)mw_vtbl(items)[WV2_CM_ITEMS_GET_COUNT])(items, &count);
    for (UINT32 idx = count; idx > 0; idx--) {
        UINT32 i = idx - 1;
        void *item = NULL;
        if (FAILED(((get_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_GET_AT])(items, i, &item)) || !item) continue;
        int kind = 0;
        (void)((get_int_fn)mw_vtbl(item)[WV2_CM_ITEM_GET_KIND])(item, &kind);
        bool keep = (kind == 3 /* SEPARATOR */);
        if (!keep) {
            LPWSTR wname = NULL;
            if (SUCCEEDED(((get_str_fn)mw_vtbl(item)[WV2_CM_ITEM_GET_NAME])(item, &wname)) && wname) {
                char *name = take_cotask_utf8(wname);
                if (name) {
                    keep = context_menu_keep_name(editable != FALSE, has_sel != FALSE, name);
                    free(name);
                }
            }
        }
        mw_com_release(item);
        if (!keep) {
            ((rem_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_REMOVE_AT])(items, i);
        }
    }

    /* Tidy leading, trailing, and consecutive separators. */
    count = 0;
    (void)((get_uint_fn)mw_vtbl(items)[WV2_CM_ITEMS_GET_COUNT])(items, &count);
    bool prev_sep = true;
    UINT32 non_sep = 0;
    UINT32 i = 0;
    while (i < count) {
        void *item = NULL;
        if (FAILED(((get_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_GET_AT])(items, i, &item)) || !item) {
            i++;
            continue;
        }
        int kind = 0;
        (void)((get_int_fn)mw_vtbl(item)[WV2_CM_ITEM_GET_KIND])(item, &kind);
        mw_com_release(item);
        if (kind == 3) {
            if (prev_sep) {
                ((rem_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_REMOVE_AT])(items, i);
                count--;
                continue;
            }
            prev_sep = true;
        } else {
            prev_sep = false;
            non_sep++;
        }
        i++;
    }
    while (count > 0) {
        void *item = NULL;
        if (FAILED(((get_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_GET_AT])(items, count - 1, &item)) || !item) break;
        int kind = 0;
        (void)((get_int_fn)mw_vtbl(item)[WV2_CM_ITEM_GET_KIND])(item, &kind);
        mw_com_release(item);
        if (kind == 3) {
            ((rem_at_fn)mw_vtbl(items)[WV2_CM_ITEMS_REMOVE_AT])(items, count - 1);
            count--;
        } else {
            break;
        }
    }

    if (non_sep == 0) {
        ((put_bool_fn)mw_vtbl(args)[WV2_CM_REQ_PUT_HANDLED])(args, TRUE);
    }
    mw_com_release(items);
    return S_OK;
}

static HRESULT on_accelerator_key(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a1;
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    void *args = (void *)a2;
    if (!args) return S_OK;
    typedef HRESULT (STDMETHODCALLTYPE *get_int_fn)(void *, int *);
    typedef HRESULT (STDMETHODCALLTYPE *get_uint_fn)(void *, UINT *);
    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);
    int kind = 0;
    UINT vkey = 0;
    if (FAILED(((get_int_fn)mw_vtbl(args)[WV2_ACCEL_GET_KIND])(args, &kind)) ||
        FAILED(((get_uint_fn)mw_vtbl(args)[WV2_ACCEL_GET_VKEY])(args, &vkey))) {
        return S_OK;
    }
    /* KEY_DOWN (0) or SYSTEM_KEY_DOWN (2) */
    if (kind == 0 || kind == 2) {
        bool alt = (GetKeyState(VK_MENU) & 0x8000) != 0;
        bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
        bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
        if (vkey == VK_F11 && !alt && !ctrl && !shift) {
            ((put_bool_fn)mw_vtbl(args)[WV2_ACCEL_PUT_HANDLED])(args, TRUE);
            toggle_fullscreen(app);
        } else if (vkey == VK_F4 && alt && !ctrl && !shift) {
            ((put_bool_fn)mw_vtbl(args)[WV2_ACCEL_PUT_HANDLED])(args, TRUE);
            if (app->hwnd) PostMessageW(app->hwnd, WM_CLOSE, 0, 0);
        }
    }
    return S_OK;
}

/* ---- WebView2 Controller & Environment creation ---- */

static void start_create_controller(mw_win_app_t *app);
static void start_create_env(mw_win_app_t *app, bool with_options);

static void register_wv2_event(void *iface, int slot, mw_wv2_invoke_fn fn, mw_win_app_t *app) {
    mw_wv2_handler_t *h = mw_wv2_handler_new(fn, NULL, app);
    if (!h) return;
    mw_wv2_token_t tok = 0;
    typedef HRESULT (STDMETHODCALLTYPE *add_fn)(void *, void *, mw_wv2_token_t *);
    ((add_fn)mw_vtbl(iface)[slot])(iface, h, &tok);
    mw_com_release(h);
}

static HRESULT on_controller_created(void *ctx, uintptr_t a1, uintptr_t a2) {
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    HRESULT hr = (HRESULT)a1;
    void *ctl = (void *)a2;

    if (app->leaving || !app->hwnd) {
        if (ctl) {
            typedef HRESULT (STDMETHODCALLTYPE *close_fn)(void *);
            ((close_fn)mw_vtbl(ctl)[WV2_CTL_CLOSE])(ctl);
        }
        return S_OK;
    }
    if (FAILED(hr) || !ctl) {
        if (app->wv2_retries < 3 && hr != (HRESULT)0x8007139F) {
            app->wv2_retries++;
            SetTimer(app->hwnd, 2, (UINT)(app->wv2_retries * 1000), NULL);
        } else {
            char detail[128];
            snprintf(detail, sizeof(detail), "WebView2 controller creation failed (0x%08X)", (unsigned int)hr);
            show_warning_win(app, "WebView2 Error", detail);
        }
        return S_OK;
    }

    mw_com_addref(ctl);
    app->wv2_ctl = ctl;

    typedef HRESULT (STDMETHODCALLTYPE *get_ptr_fn)(void *, void **);
    typedef HRESULT (STDMETHODCALLTYPE *put_bool_fn)(void *, BOOL);

    if (FAILED(((get_ptr_fn)mw_vtbl(ctl)[WV2_CTL_GET_CORE_WEBVIEW2])(ctl, &app->wv2_wv)) || !app->wv2_wv) {
        return S_OK;
    }

    void *settings = NULL;
    if (SUCCEEDED(((get_ptr_fn)mw_vtbl(app->wv2_wv)[WV2_GET_SETTINGS])(app->wv2_wv, &settings)) && settings) {
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_IS_SCRIPT_ENABLED])(settings, TRUE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_IS_WEB_MSG_ENABLED])(settings, TRUE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_DEFAULT_SCRIPT_DIALOGS])(settings, TRUE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_IS_STATUS_BAR_ENABLED])(settings, FALSE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_ARE_DEVTOOLS_ENABLED])(settings, app->cfg.is_e2e ? TRUE : FALSE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_DEFAULT_CTX_MENUS])(settings, TRUE);
        ((put_bool_fn)mw_vtbl(settings)[WV2_SET_PUT_IS_ZOOM_CTL_ENABLED])(settings, TRUE);

        void *s3 = mw_com_qi(settings, &MW_IID_ICoreWebView2Settings3);
        if (s3) {
            ((put_bool_fn)mw_vtbl(s3)[WV2_SET3_PUT_BROWSER_ACCEL_KEYS])(s3, app->cfg.is_e2e ? TRUE : FALSE);
            mw_com_release(s3);
        }
        void *s5 = mw_com_qi(settings, &MW_IID_ICoreWebView2Settings5);
        if (s5) {
            ((put_bool_fn)mw_vtbl(s5)[WV2_SET5_PUT_PINCH_ZOOM])(s5, FALSE);
            mw_com_release(s5);
        }
        void *s6 = mw_com_qi(settings, &MW_IID_ICoreWebView2Settings6);
        if (s6) {
            ((put_bool_fn)mw_vtbl(s6)[WV2_SET6_PUT_SWIPE_NAV])(s6, FALSE);
            mw_com_release(s6);
        }
        mw_com_release(settings);
    }

    /* Inject Windows preload script (window.print, Shown, Look, Key, Wheel). */
    char *preload = mw_build_preload_script_windows(app->open_print);
    if (preload) {
        wchar_t *wpre = mw_utf8_to_wide(preload);
        free(preload);
        if (wpre) {
            typedef HRESULT (STDMETHODCALLTYPE *add_script_fn)(void *, LPCWSTR, void *);
            ((add_script_fn)mw_vtbl(app->wv2_wv)[WV2_ADD_SCRIPT_ON_DOC_CREATED])(app->wv2_wv, wpre, NULL);
            free(wpre);
        }
    }

    /* Register WebView2 event handlers */
    register_wv2_event(app->wv2_wv, WV2_ADD_NAV_STARTING, on_nav_starting, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_NEW_WINDOW_REQUESTED, on_new_window_requested, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_PERMISSION_REQUESTED, on_permission_requested, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_WEB_MESSAGE_RECEIVED, on_web_message_received, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_DOCUMENT_TITLE_CHANGED, on_document_title_changed, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_WINDOW_CLOSE_REQUESTED, on_window_close_requested, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_PROCESS_FAILED, on_process_failed, app);
    register_wv2_event(app->wv2_wv, WV2_ADD_WEB_RESOURCE_REQUESTED, on_web_resource_requested, app);

    typedef HRESULT (STDMETHODCALLTYPE *add_filter_fn)(void *, LPCWSTR, int);
    ((add_filter_fn)mw_vtbl(app->wv2_wv)[WV2_ADD_WEB_RESOURCE_FILTER])(app->wv2_wv, L"*", 1 /* DOCUMENT */);

    void *wv4 = mw_com_qi(app->wv2_wv, &MW_IID_ICoreWebView2_4);
    if (wv4) {
        register_wv2_event(wv4, WV2_4_ADD_DOWNLOAD_STARTING, on_download_starting, app);
        mw_com_release(wv4);
    }
    void *wv11 = mw_com_qi(app->wv2_wv, &MW_IID_ICoreWebView2_11);
    if (wv11) {
        register_wv2_event(wv11, WV2_11_ADD_CONTEXT_MENU_REQUESTED, on_context_menu_requested, app);
        mw_com_release(wv11);
    }

    register_wv2_event(ctl, WV2_CTL_ADD_ACCEL_KEY_PRESSED, on_accelerator_key, app);

    apply_window_theme(app);
    ((put_bool_fn)mw_vtbl(ctl)[WV2_CTL_PUT_IS_VISIBLE])(ctl, TRUE);
    wv2_resize(app);

    app->wv2_ready = true;
    paint_phase(app);

    if (GetForegroundWindow() == app->hwnd) {
        typedef HRESULT (STDMETHODCALLTYPE *move_focus_fn)(void *, int);
        ((move_focus_fn)mw_vtbl(ctl)[WV2_CTL_MOVE_FOCUS])(ctl, 0);
    }
    return S_OK;
}

static void start_create_controller(mw_win_app_t *app) {
    if (!app->wv2_env || !app->hwnd) return;
    mw_wv2_handler_t *h = mw_wv2_handler_new(on_controller_created, NULL, app);
    if (!h) return;
    typedef HRESULT (STDMETHODCALLTYPE *create_ctl_fn)(void *, HWND, void *);
    HRESULT hr = ((create_ctl_fn)mw_vtbl(app->wv2_env)[WV2_ENV_CREATE_CONTROLLER])(app->wv2_env, app->hwnd, h);
    mw_com_release(h);
    if (FAILED(hr) && app->wv2_retries < 3) {
        app->wv2_retries++;
        SetTimer(app->hwnd, 2, (UINT)(app->wv2_retries * 1000), NULL);
    }
}

static HRESULT on_env_created(void *ctx, uintptr_t a1, uintptr_t a2) {
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    HRESULT hr = (HRESULT)a1;
    void *env = (void *)a2;
    if (FAILED(hr) || !env) {
        if (!app->wv2_tried_no_opts) {
            app->wv2_tried_no_opts = true;
            start_create_env(app, false);
            return S_OK;
        }
        char detail[128];
        snprintf(detail, sizeof(detail), "WebView2 environment creation failed (0x%08X)", (unsigned int)hr);
        show_warning_win(app, "WebView2 Error", detail);
        return S_OK;
    }
    mw_com_addref(env);
    app->wv2_env = env;
    start_create_controller(app);
    return S_OK;
}

static void start_create_env(mw_win_app_t *app, bool with_options) {
    (void)mw_mkdir_p(app->cfg.web_data_dir, 0700);
    wchar_t *wdata = mw_utf8_to_wide(app->cfg.web_data_dir);
    if (!wdata) return;

    mw_wv2_env_opts_t *opts = NULL;
    if (with_options) {
        wchar_t extra_args[1024] = {0};
        DWORD n = GetEnvironmentVariableW(L"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", extra_args,
                                          (DWORD)(sizeof(extra_args) / sizeof(extra_args[0])));
        const wchar_t *lang_tag = app->has_explicit_lang ? bcp47_for_lang((mw_lang_t)mw_atomic_load(&app->lang)) : NULL;
        const wchar_t *args_ptr = (n > 0 && n < 1024) ? extra_args : NULL;
        if (lang_tag || args_ptr) {
            opts = mw_wv2_env_opts_new(lang_tag, args_ptr);
        }
    }

    mw_wv2_handler_t *h = mw_wv2_handler_new(on_env_created, NULL, app);
    if (!h) {
        if (opts) mw_com_release(opts);
        free(wdata);
        return;
    }

    wchar_t client_dll[1024];
    bool fixed = false;
    HRESULT hr = E_FAIL;
    if (find_webview2_client(client_dll, sizeof(client_dll) / sizeof(client_dll[0]), &fixed)) {
        if (!app->wv2_dll) {
            app->wv2_dll = LoadLibraryW(client_dll);
        }
        if (app->wv2_dll) {
            typedef HRESULT (WINAPI *create_env_internal_fn)(BOOL, int, LPCWSTR, void *, void *);
            create_env_internal_fn fn = (create_env_internal_fn)GetProcAddress(
                app->wv2_dll, "CreateWebViewEnvironmentWithOptionsInternal");
            if (fn) {
                hr = fn(TRUE, fixed ? 1 : 0, wdata, opts, h);
            }
        }
    } else {
        show_warning_win(app, "Microsoft Edge WebView2 Runtime is required",
                         "Install it from https://go.microsoft.com/fwlink/p/?LinkId=2124703");
    }

    mw_com_release(h);
    if (opts) mw_com_release(opts);
    free(wdata);

    if (FAILED(hr) && with_options && !app->wv2_tried_no_opts) {
        app->wv2_tried_no_opts = true;
        start_create_env(app, false);
    }
}

/* ---- Quit Gate, Busy Prompt & Sidecar callbacks ---- */

static void on_sidecar_phase(const mw_phase_t *phase, void *ctx) {
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    if (!app->hwnd) return;
    mw_phase_t *copy = (mw_phase_t *)malloc(sizeof(*copy));
    if (!copy) return;
    *copy = *phase;
    if (!PostMessageW(app->hwnd, WM_MW_PHASE, 0, (LPARAM)copy)) {
        free(copy);
    }
}

static void on_instance_cmd(mw_inst_cmd_t cmd, void *ctx) {
    mw_win_app_t *app = (mw_win_app_t *)ctx;
    if (app->hwnd) {
        PostMessageW(app->hwnd, WM_MW_INST_CMD, (WPARAM)cmd, 0);
    }
}

static unsigned __stdcall wait_quit_thread(void *arg) {
    mw_win_app_t *app = (mw_win_app_t *)arg;
    mw_sidecar_wait_done(app->sc, -1);
    if (app->hwnd) PostMessageW(app->hwnd, WM_MW_QUIT_DONE, 0, 0);
    return 0;
}

static void finish_quit_async(mw_win_app_t *app) {
    if (app->quit_wait_th != NULL) {
        return;
    }
    uintptr_t th = _beginthreadex(NULL, 0, wait_quit_thread, app, 0, NULL);
    if (th != 0) {
        app->quit_wait_th = (HANDLE)th;
    } else if (app->hwnd) {
        PostMessageW(app->hwnd, WM_MW_QUIT_DONE, 0, 0);
    }
}

typedef enum {
    MW_QUIT_WHEN_DONE = 0,
    MW_QUIT_STOP_NOW,
    MW_QUIT_CANCEL
} mw_quit_choice_t;

static mw_quit_choice_t ask_quit_busy_win(mw_win_app_t *app, mw_busy_t b) {
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        char asked_path[1100];
        snprintf(asked_path, sizeof(asked_path), "%s\\asked", app->cfg.e2e_dir);
        wchar_t *wp = mw_utf8_to_wide(asked_path);
        if (wp) {
            FILE *f = _wfopen(wp, L"wb");
            if (f) {
                if (b.known) fprintf(f, "%d", b.n);
                else fprintf(f, "unknown");
                fclose(f);
            }
            free(wp);
        }
        wchar_t wans[64];
        DWORD n = GetEnvironmentVariableW(L"MARKITAI_WEB_E2E_QUIT", wans, 64);
        if (n > 0 && n < 64) {
            if (wcscmp(wans, L"now") == 0) return MW_QUIT_STOP_NOW;
            if (wcscmp(wans, L"cancel") == 0) return MW_QUIT_CANCEL;
        }
        return MW_QUIT_WHEN_DONE;
    }
#endif

    const mw_texts_t *t = app_texts(app);
    char heading[512];
    mw_fmt_unfinished(t, b, heading, sizeof(heading));

    wchar_t *wtitle = mw_utf8_to_wide(app->cfg.app_name);
    wchar_t *whead = mw_utf8_to_wide(heading);
    wchar_t *wdetail = mw_utf8_to_wide(t->quit_detail);
    wchar_t *wb_done = mw_utf8_to_wide(t->quit_when_done);
    wchar_t *wb_now = mw_utf8_to_wide(t->stop_and_quit);
    wchar_t *wb_cancel = mw_utf8_to_wide(t->cancel);

    mw_quit_choice_t choice = MW_QUIT_CANCEL;
    TASKDIALOG_BUTTON buttons[3] = {
        { 100, wb_done ? wb_done : L"Quit When Done" },
        { 101, wb_now ? wb_now : L"Stop and Quit" },
        { 102, wb_cancel ? wb_cancel : L"Cancel" }
    };
    TASKDIALOGCONFIG cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.cbSize = sizeof(cfg);
    cfg.hwndParent = app->hwnd;
    cfg.dwFlags = TDF_ALLOW_DIALOG_CANCELLATION;
    cfg.pszWindowTitle = wtitle ? wtitle : L"Markitai";
    cfg.pszMainIcon = TD_WARNING_ICON;
    cfg.pszMainInstruction = whead;
    cfg.pszContent = wdetail;
    cfg.cButtons = 3;
    cfg.pButtons = buttons;
    cfg.nDefaultButton = 100;

    int pressed = 102;
    HMODULE hcc = GetModuleHandleW(L"comctl32.dll");
    if (!hcc) hcc = LoadLibraryW(L"comctl32.dll");
    typedef HRESULT (WINAPI *task_dlg_fn)(const TASKDIALOGCONFIG *, int *, int *, BOOL *);
    task_dlg_fn td_fn = hcc ? (task_dlg_fn)GetProcAddress(hcc, "TaskDialogIndirect") : NULL;
    HRESULT hr = td_fn ? td_fn(&cfg, &pressed, NULL, NULL) : E_NOTIMPL;
    if (SUCCEEDED(hr)) {
        if (pressed == 100) choice = MW_QUIT_WHEN_DONE;
        else if (pressed == 101) choice = MW_QUIT_STOP_NOW;
        else choice = MW_QUIT_CANCEL;
    } else {
        int r = MessageBoxW(app->hwnd, whead ? whead : L"Conversions are running.",
                            wtitle ? wtitle : L"Markitai", MB_YESNOCANCEL | MB_ICONWARNING);
        if (r == IDYES) choice = MW_QUIT_WHEN_DONE;
        else if (r == IDNO) choice = MW_QUIT_STOP_NOW;
        else choice = MW_QUIT_CANCEL;
    }

    free(wtitle);
    free(whead);
    free(wdetail);
    free(wb_done);
    free(wb_now);
    free(wb_cancel);
    return choice;
}

typedef struct {
    mw_win_app_t *app;
    mw_gate_t gate;
    mw_busy_t busy;
} quit_eval_res_t;

static int sidecar_unfinished_adapter(void *ctx, int *out_n) {
    return mw_sidecar_unfinished((mw_sidecar_t *)ctx, out_n);
}

static unsigned __stdcall quit_gate_thread(void *arg) {
    mw_win_app_t *app = (mw_win_app_t *)arg;
    mw_phase_t p = mw_sidecar_phase(app->sc);
    mw_busy_t busy = {0, false};
    mw_gate_t g = mw_quit_gate(&p, false, mw_atomic_load(&app->ending) != 0,
                               sidecar_unfinished_adapter, app->sc, &busy);
    quit_eval_res_t *res = (quit_eval_res_t *)calloc(1, sizeof(*res));
    if (res) {
        res->app = app;
        res->gate = g;
        res->busy = busy;
        if (!PostMessageW(app->hwnd, WM_MW_ASK_QUIT, 0, (LPARAM)res)) {
            free(res);
        }
    }
    return 0;
}

static void handle_close_request(mw_win_app_t *app) {
    if (app->leaving) {
        DestroyWindow(app->hwnd);
        return;
    }
    if (mw_atomic_load(&app->asking)) {
        return;
    }
    if (mw_atomic_load(&app->ending)) {
        mw_atomic_store(&app->asking, 1);
        mw_sidecar_stop(app->sc, MW_STOP_NOW);
        finish_quit_async(app);
        return;
    }
    mw_phase_t p = mw_sidecar_phase(app->sc);
    if (p.kind == MW_PHASE_READY) {
        /* Run mw_quit_gate (which queries serve/control over loopback HTTP) off the UI thread. */
        if (app->quit_gate_th != NULL) {
            WaitForSingleObject(app->quit_gate_th, INFINITE);
            CloseHandle(app->quit_gate_th);
            app->quit_gate_th = NULL;
        }
        mw_atomic_store(&app->asking, 1);
        uintptr_t th = _beginthreadex(NULL, 0, quit_gate_thread, app, 0, NULL);
        if (th != 0) {
            app->quit_gate_th = (HANDLE)th;
        } else {
            mw_atomic_store(&app->asking, 0);
        }
        return;
    }
    mw_busy_t busy = {0, false};
    mw_gate_t g = mw_quit_gate(&p, false, false, sidecar_unfinished_adapter, app->sc, &busy);
    if (g == MW_GATE_LEAVE) {
        app->leaving = true;
        DestroyWindow(app->hwnd);
    } else if (g == MW_GATE_DRAIN) {
        mw_atomic_store(&app->asking, 1);
        mw_sidecar_stop(app->sc, MW_STOP_WHEN_DONE);
        finish_quit_async(app);
    } else if (g == MW_GATE_WAIT) {
        mw_atomic_store(&app->asking, 1);
        finish_quit_async(app);
    }
}

/* ---- E2E Hooks ---- */

#ifdef MARKITAI_E2E
typedef struct {
    mw_win_e2e_task_fn fn;
    void *ctx;
} e2e_task_box_t;

bool mw_win_app_post_e2e(mw_win_app_t *app, mw_win_e2e_task_fn fn, void *ctx) {
    if (!app || !app->hwnd || !fn) return false;
    e2e_task_box_t *box = (e2e_task_box_t *)malloc(sizeof(*box));
    if (!box) return false;
    box->fn = fn;
    box->ctx = ctx;
    if (!PostMessageW(app->hwnd, WM_MW_E2E_TASK, 0, (LPARAM)box)) {
        free(box);
        return false;
    }
    return true;
}

bool mw_win_app_info(mw_win_app_t *app, char *title, size_t title_cap, char *url, size_t url_cap) {
    if (title && title_cap > 0) title[0] = '\0';
    if (url && url_cap > 0) url[0] = '\0';
    if (!app || !app->hwnd || !app->wv2_ready || !app->wv2_wv) return false;

    wchar_t wt[512];
    int n = GetWindowTextW(app->hwnd, wt, 512);
    if (n > 0) {
        char *u = mw_wide_to_utf8(wt);
        if (u) {
            snprintf(title, title_cap, "%s", u);
            free(u);
        }
    }
    typedef HRESULT (STDMETHODCALLTYPE *get_str_fn)(void *, LPWSTR *);
    LPWSTR wsrc = NULL;
    if (SUCCEEDED(((get_str_fn)mw_vtbl(app->wv2_wv)[WV2_GET_SOURCE])(app->wv2_wv, &wsrc)) && wsrc) {
        char *u = take_cotask_utf8(wsrc);
        if (u) {
            snprintf(url, url_cap, "%s", u);
            free(u);
        }
    }
    return true;
}

typedef struct {
    IStream *stream;
    void (*done)(bool ok, const unsigned char *png, size_t len, const char *err, void *ctx);
    void *ctx;
} capture_cb_ctx_t;

static HRESULT on_capture_done(void *ctx, uintptr_t a1, uintptr_t a2) {
    (void)a2;
    capture_cb_ctx_t *cc = (capture_cb_ctx_t *)ctx;
    HRESULT hr = (HRESULT)a1;
    if (cc && cc->done) {
        if (FAILED(hr) || !cc->stream) {
            char msg[128];
            snprintf(msg, sizeof(msg), "CapturePreview failed (0x%08X)", (unsigned int)hr);
            cc->done(false, NULL, 0, msg, cc->ctx);
        } else {
            HGLOBAL hmem = NULL;
            if (SUCCEEDED(GetHGlobalFromStream(cc->stream, &hmem)) && hmem) {
                SIZE_T sz = GlobalSize(hmem);
                void *ptr = GlobalLock(hmem);
                if (ptr && sz > 0) {
                    cc->done(true, (const unsigned char *)ptr, (size_t)sz, NULL, cc->ctx);
                    GlobalUnlock(hmem);
                } else {
                    cc->done(false, NULL, 0, "empty screenshot", cc->ctx);
                }
            } else {
                cc->done(false, NULL, 0, "GetHGlobalFromStream failed", cc->ctx);
            }
        }
        cc->done = NULL;
    }
    return S_OK;
}

static void on_capture_destroy(void *ctx) {
    capture_cb_ctx_t *cc = (capture_cb_ctx_t *)ctx;
    if (cc) {
        if (cc->done) cc->done(false, NULL, 0, "capture cancelled", cc->ctx);
        if (cc->stream) cc->stream->lpVtbl->Release(cc->stream);
        free(cc);
    }
}

bool mw_win_app_capture_png(mw_win_app_t *app,
                            void (*done)(bool ok, const unsigned char *png, size_t len, const char *err, void *ctx),
                            void *ctx) {
    if (!app || !app->wv2_wv || !app->wv2_ready) return false;
    IStream *stream = NULL;
    if (FAILED(CreateStreamOnHGlobal(NULL, TRUE, &stream)) || !stream) return false;
    capture_cb_ctx_t *cc = (capture_cb_ctx_t *)calloc(1, sizeof(*cc));
    mw_wv2_handler_t *h = cc ? mw_wv2_handler_new(on_capture_done, on_capture_destroy, cc) : NULL;
    if (!cc || !h) {
        stream->lpVtbl->Release(stream);
        if (h) mw_com_release(h);
        else free(cc);
        return false;
    }
    cc->stream = stream;
    cc->done = done;
    cc->ctx = ctx;
    typedef HRESULT (STDMETHODCALLTYPE *cap_fn)(void *, int, IStream *, void *);
    HRESULT hr = ((cap_fn)mw_vtbl(app->wv2_wv)[WV2_CAPTURE_PREVIEW])(app->wv2_wv, 0 /* PNG */, stream, h);
    if (FAILED(hr)) {
        cc->done = NULL;
    }
    mw_com_release(h);
    return SUCCEEDED(hr);
}
#endif

/* ---- Window Procedure ---- */

static LRESULT CALLBACK mw_wnd_proc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    mw_win_app_t *app = (mw_win_app_t *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);

    switch (msg) {
        case WM_NCCREATE: {
            CREATESTRUCTW *cs = (CREATESTRUCTW *)lParam;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)cs->lpCreateParams);
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        }
        case WM_SIZE:
            if (app) wv2_resize(app);
            return 0;
        case WM_MOVE:
        case WM_MOVING:
            if (app && app->wv2_ctl) {
                typedef HRESULT (STDMETHODCALLTYPE *notify_fn)(void *);
                ((notify_fn)mw_vtbl(app->wv2_ctl)[WV2_CTL_NOTIFY_PARENT_POS_CHANGED])(app->wv2_ctl);
            }
            return 0;
        case WM_GETMINMAXINFO: {
            MINMAXINFO *mmi = (MINMAXINFO *)lParam;
            UINT dpi = 96;
            HMODULE u32 = GetModuleHandleW(L"user32.dll");
            if (u32) {
                typedef UINT (WINAPI *get_dpi_fn)(HWND);
                get_dpi_fn fn = (get_dpi_fn)GetProcAddress(u32, "GetDpiForWindow");
                if (fn) {
                    UINT d = fn(hwnd);
                    if (d > 0) dpi = d;
                }
            }
            mmi->ptMinTrackSize.x = MulDiv(MW_MIN_WIDTH, (int)dpi, 96);
            mmi->ptMinTrackSize.y = MulDiv(MW_MIN_HEIGHT, (int)dpi, 96);
            return 0;
        }
        case WM_SETFOCUS:
            if (app && app->wv2_ctl) {
                typedef HRESULT (STDMETHODCALLTYPE *move_focus_fn)(void *, int);
                ((move_focus_fn)mw_vtbl(app->wv2_ctl)[WV2_CTL_MOVE_FOCUS])(app->wv2_ctl, 0);
            }
            return 0;
        case WM_SETTINGCHANGE:
            if (app && app->theme == MW_THEME_SYSTEM) {
                apply_window_theme(app);
            }
            return 0;
        case WM_TIMER:
            if (app && wParam == 2) {
                KillTimer(hwnd, 2);
                start_create_controller(app);
                return 0;
            }
            break;
        case WM_MW_PHASE: {
            mw_phase_t *p = (mw_phase_t *)lParam;
            if (app && p) {
                app->phase = *p;
                paint_phase(app);
            }
            free(p);
            return 0;
        }
        case WM_MW_INST_CMD:
            if (app) {
                mw_inst_cmd_t cmd = (mw_inst_cmd_t)wParam;
                if (cmd == MW_INST_QUIT_NOW) {
                    if (!app->leaving && app->quit_wait_th == NULL) {
                        mw_atomic_store(&app->asking, 1);
                        mw_sidecar_stop(app->sc, MW_STOP_NOW);
                        finish_quit_async(app);
                    }
                } else if (cmd == MW_INST_FOCUS) {
                    focus_window_hwnd(hwnd);
                }
            }
            return 0;
        case WM_MW_QUIT_DONE:
            if (app) {
                app->leaving = true;
                DestroyWindow(hwnd);
            }
            return 0;
        case WM_MW_ASK_QUIT: {
            quit_eval_res_t *res = (quit_eval_res_t *)lParam;
            if (app && res) {
                mw_gate_t g = res->gate;
                mw_busy_t busy = res->busy;
                free(res);
                if (mw_atomic_load(&app->ending)) {
                    return 0;
                }
                if (g == MW_GATE_LEAVE) {
                    app->leaving = true;
                    DestroyWindow(hwnd);
                } else if (g == MW_GATE_DRAIN) {
                    mw_sidecar_stop(app->sc, MW_STOP_WHEN_DONE);
                    finish_quit_async(app);
                } else if (g == MW_GATE_WAIT) {
                    finish_quit_async(app);
                } else if (g == MW_GATE_ASK) {
                    mw_quit_choice_t choice = ask_quit_busy_win(app, busy);
                    if (mw_atomic_load(&app->ending)) {
                        return 0;
                    }
                    if (choice == MW_QUIT_CANCEL) {
                        mw_atomic_store(&app->asking, 0);
                    } else if (choice == MW_QUIT_STOP_NOW) {
                        mw_sidecar_stop(app->sc, MW_STOP_NOW);
                        finish_quit_async(app);
                    } else {
                        mw_sidecar_stop(app->sc, MW_STOP_WHEN_DONE);
                        finish_quit_async(app);
                    }
                } else {
                    mw_atomic_store(&app->asking, 0);
                }
            } else {
                free(res);
            }
            return 0;
        }
#ifdef MARKITAI_E2E
        case WM_MW_E2E_TASK: {
            e2e_task_box_t *box = (e2e_task_box_t *)lParam;
            if (app && box && box->fn) {
                box->fn(app, box->ctx);
            }
            free(box);
            return 0;
        }
#endif
        case WM_CLOSE:
            if (app) {
                handle_close_request(app);
                return 0;
            }
            break;
        case WM_QUERYENDSESSION:
            /* Never block Windows sign-out / shutdown (matches logout E2E). */
            return TRUE;
        case WM_ENDSESSION:
            if (app && wParam) {
                mw_atomic_store(&app->ending, 1);
                mw_atomic_store(&app->asking, 1);
                if (app->sc) {
                    mw_sidecar_stop(app->sc, MW_STOP_NOW);
                    (void)mw_sidecar_wait_done(app->sc, MW_KILL_GRACE_MS + 1000);
                }
                app->leaving = true;
                PostQuitMessage(0);
            }
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
        default:
            break;
    }
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

/* ---- Entry point of the Windows native app ---- */

int mw_win_run(const mw_win_config_t *cfg, mw_instance_t *inst) {
    mw_win_app_t *app = (mw_win_app_t *)calloc(1, sizeof(*app));
    if (!app) {
        mw_instance_release(inst);
        return 1;
    }
    app->cfg = *cfg;
    app->inst = inst;
    app->zoom = 1.0;
    mw_atomic_init(&app->asking, 0);
    mw_atomic_init(&app->ending, 0);
    mw_atomic_init(&app->save_stop, 0);
    mw_reports_init(&app->looks);

    char print_tok[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(print_tok)) {
        snprintf(print_tok, sizeof(print_tok), "0");
    }
    snprintf(app->open_print, sizeof(app->open_print), "%s%s", MW_OPEN_PRINT_PREFIX, print_tok);

    snprintf(app->log_path, sizeof(app->log_path), "%s\\serve.log", cfg->logs_dir);
    snprintf(app->locale_path, sizeof(app->locale_path), "%s\\locale", cfg->user_data_dir);

    char mem_path[1100];
    snprintf(mem_path, sizeof(mem_path), "%s\\web.json", cfg->user_data_dir);
    mw_memory_open(&app->memory, mem_path);
    app->theme = mw_memory_get(&app->memory).theme;

    mw_atomic_init(&app->lang, (int)MW_LANG_EN);
    load_saved_locale(app);
    localize_win_dialogs((mw_lang_t)mw_atomic_load(&app->lang));

#ifdef MARKITAI_E2E
    /* Clear WebView2 user data on each E2E launch (parity with ClearBrowsingData in e2e.go). */
    if (cfg->is_e2e) {
        wchar_t *wwd = mw_utf8_to_wide(cfg->web_data_dir);
        if (wwd) {
            delete_tree_wide(wwd);
            free(wwd);
        }
    }
#endif

    INITCOMMONCONTROLSEX icc = { sizeof(icc), ICC_STANDARD_CLASSES };
    InitCommonControlsEx(&icc);

    HINSTANCE hinst = GetModuleHandleW(NULL);
    HICON hicon = (HICON)LoadImageW(hinst, MAKEINTRESOURCEW(1), IMAGE_ICON, 0, 0, LR_DEFAULTSIZE | LR_SHARED);
    HICON hicon_sm = (HICON)LoadImageW(hinst, MAKEINTRESOURCEW(1), IMAGE_ICON,
                                       GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_SHARED);

    WNDCLASSEXW wc;
    memset(&wc, 0, sizeof(wc));
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = mw_wnd_proc;
    wc.hInstance = hinst;
    wc.hIcon = hicon ? hicon : LoadIconW(NULL, IDI_APPLICATION);
    wc.hIconSm = hicon_sm ? hicon_sm : wc.hIcon;
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.hbrBackground = CreateSolidBrush(app_is_dark(app) ? RGB(0x09, 0x09, 0x0b) : RGB(0xfa, 0xfa, 0xfa));
    wc.lpszClassName = L"MarkitaiMainWindow";
    RegisterClassExW(&wc);

    RECT work = { 0, 0, 1920, 1080 };
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int area_w = work.right - work.left;
    int area_h = work.bottom - work.top;
    int w = MW_START_WIDTH, h = MW_START_HEIGHT;
    mw_fit_size(MW_START_WIDTH, MW_START_HEIGHT, area_w, area_h, &w, &h);
    int x = work.left + (area_w - w) / 2;
    int y = work.top + (area_h - h) / 2;

    wchar_t *wtitle = mw_utf8_to_wide(cfg->app_name);
    app->hwnd = CreateWindowExW(
        0, L"MarkitaiMainWindow", wtitle ? wtitle : L"Markitai",
        WS_OVERLAPPEDWINDOW, x, y, w, h, NULL, NULL, hinst, app
    );
    free(wtitle);
    if (!app->hwnd) {
        mw_memory_destroy(&app->memory);
        mw_instance_release(inst);
        free(app);
        return 1;
    }

    apply_window_theme(app);
    ShowWindow(app->hwnd, SW_SHOW);
    UpdateWindow(app->hwnd);

    /* Start async web.json save worker (keeps Windows MoveFileExW retries off the UI thread). */
    app->save_ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (app->save_ev) {
        uintptr_t sth = _beginthreadex(NULL, 0, memory_save_thread, app, 0, NULL);
        if (sth != 0) {
            app->save_thread = (HANDLE)sth;
        }
    }

    /* Start single-instance listener & sidecar */
    mw_instance_listen(inst, on_instance_cmd, app);

    mw_sidecar_cfg_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.program = cfg->program_path;
    scfg.log_path = app->log_path;
    scfg.memory = &app->memory;
    scfg.texts_fn = sidecar_texts_cb;
    scfg.texts_ctx = app;
    scfg.show_fn = on_sidecar_phase;
    scfg.show_ctx = app;

    app->sc = mw_sidecar_new(&scfg);
    if (app->sc) {
        mw_sidecar_start(app->sc);
    }

    start_create_env(app, true);

#ifdef MARKITAI_E2E
    wchar_t wauto[260];
    DWORD an = GetEnvironmentVariableW(L"MYGO_AUTOMATION", wauto, 260);
    if (an > 0 && an < 260) {
        char *sock_path = mw_wide_to_utf8(wauto);
        if (sock_path) {
            app->e2e_srv = mw_win_e2e_start(sock_path, app);
            free(sock_path);
        }
    }
#endif

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }

    /* Clean shutdown */
#ifdef MARKITAI_E2E
    if (app->e2e_srv) {
        mw_win_e2e_stop(app->e2e_srv);
        app->e2e_srv = NULL;
    }
#endif
    if (app->wv2_ctl) {
        typedef HRESULT (STDMETHODCALLTYPE *close_fn)(void *);
        ((close_fn)mw_vtbl(app->wv2_ctl)[WV2_CTL_CLOSE])(app->wv2_ctl);
        mw_com_release(app->wv2_ctl);
        app->wv2_ctl = NULL;
    }
    if (app->wv2_wv) {
        mw_com_release(app->wv2_wv);
        app->wv2_wv = NULL;
    }
    if (app->wv2_env) {
        mw_com_release(app->wv2_env);
        app->wv2_env = NULL;
    }
    /* Stop external instance commands before joining background quit workers. */
    mw_instance_release(inst);
    inst = NULL;
    app->inst = NULL;
    if (app->quit_gate_th != NULL) {
        WaitForSingleObject(app->quit_gate_th, INFINITE);
        CloseHandle(app->quit_gate_th);
        app->quit_gate_th = NULL;
    }
    if (app->quit_wait_th != NULL) {
        if (app->sc) {
            mw_sidecar_stop(app->sc, MW_STOP_NOW);
        }
        WaitForSingleObject(app->quit_wait_th, INFINITE);
        CloseHandle(app->quit_wait_th);
        app->quit_wait_th = NULL;
    }
    if (app->sc) {
        mw_sidecar_destroy(app->sc);
        app->sc = NULL;
    }
    if (app->save_thread) {
        mw_atomic_store(&app->save_stop, 1);
        if (app->save_ev) SetEvent(app->save_ev);
        WaitForSingleObject(app->save_thread, INFINITE);
        CloseHandle(app->save_thread);
        app->save_thread = NULL;
    }
    if (app->save_ev) {
        CloseHandle(app->save_ev);
        app->save_ev = NULL;
    }
    mw_memory_destroy(&app->memory);
    if (wc.hbrBackground) DeleteObject(wc.hbrBackground);
    free(app);
    return 0;
}

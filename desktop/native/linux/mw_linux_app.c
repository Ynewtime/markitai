#include "mw_linux.h"
#include "mw_gtk_dyn.h"

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---- Sight & Print context ---- */
typedef struct {
    int paint;
    char token[MW_TOKEN_HEX_LEN + 1];
} mw_sight_t;

static bool sight_equal(const mw_sight_t *a, const mw_sight_t *b) {
    return a->paint == b->paint && strcmp(a->token, b->token) == 0;
}

typedef struct {
    mw_linux_app_t *app;
    char temp_path[1024];
    char title[512];
    gboolean prev_print_bg;
    bool failed;
    char err_msg[256];
} mw_print_ctx_t;

typedef struct {
    mw_linux_app_t *app;
    char dest[1400];
    char temp_path[1440];
    bool has_dest;
    bool failed;
} mw_dl_ctx_t;

static bool create_sibling_temp(const char *dest, char *tmp_out, size_t cap, int *out_fd) {
    const char *slash = strrchr(dest, '/');
    int n = 0;
    if (slash && slash > dest) {
        size_t dlen = (size_t)(slash - dest);
        if (dlen + 26 >= cap) return false;
        n = snprintf(tmp_out, cap, "%.*s/.markitai-dl-XXXXXX", (int)dlen, dest);
    } else if (slash == dest) {
        n = snprintf(tmp_out, cap, "/.markitai-dl-XXXXXX");
    } else {
        n = snprintf(tmp_out, cap, ".markitai-dl-XXXXXX");
    }
    if (n <= 0 || (size_t)n >= cap) return false;
    int fd = mkstemp(tmp_out);
    if (fd < 0) return false;
    (void)fcntl(fd, F_SETFD, FD_CLOEXEC);
    if (out_fd) {
        *out_fd = fd;
    } else {
        close(fd);
    }
    return true;
}

typedef struct {
    char **items;
    size_t count;
} mw_path_list_t;

static void path_list_free(mw_path_list_t *pl) {
    if (!pl) return;
    mw_strv_free(pl->items, pl->count);
    pl->items = NULL;
    pl->count = 0;
}

typedef struct {
    int type;
    gpointer window;
    int8_t send_event;
    uint32_t changed_mask;
    uint32_t new_window_state;
} mw_gdk_window_state_ev_t;

struct mw_linux_app {
    mw_linux_config_t cfg;
    mw_instance_t *inst;
    mw_memory_t memory;
    mw_sidecar_t *sidecar;

    char open_print[128];
    char active_locale[64];
    mw_lang_t page_lang;
    _Atomic int chose_lang;
    _Atomic int active_lang;
    mw_theme_t theme;
    bool system_dark;
    mw_reports_t reports;
    mw_wheel_t wheel;

    gpointer data_mgr;
    gpointer web_ctx;
    gpointer window;
    gpointer web_view;
    gpointer dbus_conn;
    guint portal_theme_sub;

    bool is_fullscreen;
    bool leaving;
    _Atomic bool asking;
    _Atomic bool ending;
    bool quit_waiter_started;
    pthread_t quit_waiter_thread;
    bool has_painted;
    int paints;
    mw_sight_t latest;
    bool settled;

    guint grace_tag;
    mw_phase_t grace_phase;
    bool has_grace_phase;

    bool printing;

    /* WebKitGTK >=2.52 file drop bridge (main thread only) */
    mw_path_list_t drop_paths;
    mw_path_list_t drop_answer;
    guint drop_timeout_tag;

#ifdef MARKITAI_E2E
    mw_linux_e2e_t *e2e;
#endif
};

static mw_linux_app_t *g_app = NULL;

void *mw_linux_app_window(mw_linux_app_t *app) { return app ? app->window : NULL; }
void *mw_linux_app_webview(mw_linux_app_t *app) { return app ? app->web_view : NULL; }

static const mw_texts_t *app_texts(mw_linux_app_t *app) {
    int lang = atomic_load(&app->chose_lang) ? atomic_load(&app->active_lang) : (int)app->page_lang;
    return mw_texts_for((mw_lang_t)lang);
}

static const mw_texts_t *cb_sidecar_texts(void *ctx) {
    return app_texts((mw_linux_app_t *)ctx);
}

static int cb_unfinished(void *ctx, int *out_n) {
    mw_linux_app_t *app = (mw_linux_app_t *)ctx;
    return mw_sidecar_unfinished(app->sidecar, out_n);
}

/* ---- Locale detection & persistence ---- */

static void detect_system_locale(char *out, size_t cap) {
    static const char *VARS[4] = { "LC_ALL", "LC_MESSAGES", "LANGUAGE", "LANG" };
    for (int i = 0; i < 4; i++) {
        const char *v = getenv(VARS[i]);
        if (!v || !v[0] || strcmp(v, "C") == 0 || strcmp(v, "POSIX") == 0) continue;
        char tmp[64];
        snprintf(tmp, sizeof(tmp), "%s", v);
        char *colon = strchr(tmp, ':');
        if (colon) *colon = '\0';
        char *dot = strchr(tmp, '.');
        if (dot) *dot = '\0';
        char *at = strchr(tmp, '@');
        if (at) *at = '\0';
        if (tmp[0] && strcmp(tmp, "C") != 0 && strcmp(tmp, "POSIX") != 0) {
            snprintf(out, cap, "%s", tmp);
            return;
        }
    }
    snprintf(out, cap, "en");
}

static bool read_persisted_locale(const char *user_data_dir, char *out, size_t cap) {
    char path[1100];
    snprintf(path, sizeof(path), "%s/locale", user_data_dir);
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    char buf[64];
    size_t n = fread(buf, 1, sizeof(buf) - 1, f);
    fclose(f);
    buf[n] = '\0';
    while (n > 0 && isspace((unsigned char)buf[n - 1])) buf[--n] = '\0';
    if (n == 0) return false;
    snprintf(out, cap, "%s", buf);
    return true;
}

static void write_persisted_locale(const char *user_data_dir, const char *locale_tag) {
    if (!user_data_dir || !user_data_dir[0] || !locale_tag || !locale_tag[0]) return;
    if (mw_mkdir_p(user_data_dir, 0700) != 0) return;
    char path[1100], tmp[1120];
    snprintf(path, sizeof(path), "%s/locale", user_data_dir);
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return;
    size_t len = strlen(locale_tag);
    ssize_t w = write(fd, locale_tag, len);
    int rc = close(fd);
    if (w == (ssize_t)len && rc == 0) {
        if (rename(tmp, path) != 0) unlink(tmp);
    } else {
        unlink(tmp);
    }
}

static void apply_webkit_languages(mw_linux_app_t *app, const char *locale_tag) {
    if (!app->web_ctx) return;
    const char *tk = mw_toolkit_language(locale_tag);
    const gchar *langs[3] = { NULL, NULL, NULL };
    if (strcmp(tk, "zh_TW") == 0) {
        langs[0] = "zh-TW";
        langs[1] = "zh";
    } else if (strcmp(tk, "zh_CN") == 0) {
        langs[0] = "zh-CN";
        langs[1] = "zh";
    } else if (strcmp(tk, "ja") == 0) {
        langs[0] = "ja-JP";
        langs[1] = "ja";
    } else {
        langs[0] = "en-US";
        langs[1] = "en";
    }
    g_gtk.webkit_web_context_set_preferred_languages(app->web_ctx, langs);
}

/* ---- Portal & GIO helpers ---- */

static void name_to_portal(const char *app_id) {
    const char *gio = getenv("GIO_LAUNCHED_DESKTOP_FILE");
    const char *bamf = getenv("BAMF_DESKTOP_FILE_HINT");
    if ((gio && gio[0]) || (bamf && bamf[0])) return;

    char data_home[1100];
    const char *xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0]) {
        snprintf(data_home, sizeof(data_home), "%s", xdg);
    } else {
        char home[1024];
        mw_user_home(home, sizeof(home));
        snprintf(data_home, sizeof(data_home), "%s/.local/share", home);
    }

    char entry[1300];
    struct stat st;
    snprintf(entry, sizeof(entry), "%s/applications/%s.desktop", data_home, app_id);
    if (stat(entry, &st) == 0) {
        mw_app_env_set("BAMF_DESKTOP_FILE_HINT", entry);
        return;
    }

    const char *dirs = getenv("XDG_DATA_DIRS");
    if (!dirs || !dirs[0]) dirs = "/usr/local/share:/usr/share";
    const char *p = dirs;
    while (*p) {
        const char *colon = strchr(p, ':');
        size_t len = colon ? (size_t)(colon - p) : strlen(p);
        if (len > 0 && len < 900) {
            snprintf(entry, sizeof(entry), "%.*s/applications/%s.desktop", (int)len, p, app_id);
            if (stat(entry, &st) == 0) {
                mw_app_env_set("BAMF_DESKTOP_FILE_HINT", entry);
                return;
            }
        }
        if (!colon) break;
        p = colon + 1;
    }
}

static char *file_uri_from_path(const char *path) {
    gpointer f = g_gtk.g_file_new_for_path(path);
    if (!f) return NULL;
    gchar *u = g_gtk.g_file_get_uri(f);
    g_gtk.g_object_unref(f);
    if (!u) return NULL;
    char *copy = strdup(u);
    g_gtk.g_free(u);
    return copy;
}

static void launch_ctx_apply_env(const char *key, const char *orig_value, bool had_orig, void *ctx) {
    if (had_orig && orig_value) {
        g_gtk.g_app_launch_context_setenv(ctx, key, orig_value);
    } else {
        g_gtk.g_app_launch_context_unsetenv(ctx, key);
    }
}

static bool launch_as_user(const char *uri) {
    if (!uri || !uri[0]) return false;
    gpointer lctx = g_gtk.g_app_launch_context_new();
    if (!lctx) return false;
    mw_app_env_for_each(launch_ctx_apply_env, lctx);
    GError *err = NULL;
    gboolean ok = g_gtk.g_app_info_launch_default_for_uri(uri, lctx, &err);
    g_gtk.g_object_unref(lctx);
    if (!ok) {
        if (err) {
            fprintf(stderr, "markitai: open link failed: %s\n", err->message ? err->message : "");
            g_gtk.g_error_free(err);
        }
        return false;
    }
    return true;
}

static bool dbus_session_call(const char *bus_name, const char *obj_path, const char *iface,
                              const char *method, gpointer params, gint timeout_ms, gpointer *out_reply) {
    GError *err = NULL;
    gpointer conn = g_gtk.g_bus_get_sync(MW_G_BUS_TYPE_SESSION, NULL, &err);
    if (!conn) {
        if (err) g_gtk.g_error_free(err);
        if (params) g_gtk.g_variant_unref(params);
        return false;
    }
    gpointer reply = g_gtk.g_dbus_connection_call_sync(conn, bus_name, obj_path, iface, method,
                                                       params, NULL, 0, timeout_ms, NULL, &err);
    g_gtk.g_object_unref(conn);
    if (!reply) {
        if (err) g_gtk.g_error_free(err);
        return false;
    }
    if (out_reply) {
        *out_reply = reply;
    } else {
        g_gtk.g_variant_unref(reply);
    }
    return true;
}

static gboolean idle_enable_portal_chooser(gpointer data) {
    (void)data;
    const char *cur = getenv("GTK_USE_PORTAL");
    if (!cur || !cur[0]) {
        mw_app_env_set("GTK_USE_PORTAL", "1");
    }
    return 0;
}

static void *portal_file_chooser_probe_thread(void *arg) {
    (void)arg;
    gpointer children[2] = {
        g_gtk.g_variant_new_string("org.freedesktop.portal.FileChooser"),
        g_gtk.g_variant_new_string("version"),
    };
    gpointer params = g_gtk.g_variant_new_tuple(children, 2);
    if (dbus_session_call("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
                          "org.freedesktop.DBus.Properties", "Get", params, 3000, NULL)) {
        g_gtk.g_idle_add(idle_enable_portal_chooser, NULL);
    }
    return NULL;
}

/* ---- Theme & Portal dark appearance ---- */

static bool is_effective_dark(const mw_linux_app_t *app) {
    if (app->theme == MW_THEME_DARK) return true;
    if (app->theme == MW_THEME_LIGHT) return false;
    return app->system_dark;
}

static void set_webview_bg_for_theme(mw_linux_app_t *app) {
    if (!app->web_view) return;
    GdkRGBA bg;
    if (is_effective_dark(app)) {
        bg.red = 0x09 / 255.0; bg.green = 0x09 / 255.0; bg.blue = 0x0b / 255.0; bg.alpha = 1.0;
    } else {
        bg.red = 0xfa / 255.0; bg.green = 0xfa / 255.0; bg.blue = 0xfa / 255.0; bg.alpha = 1.0;
    }
    g_gtk.webkit_web_view_set_background_color(app->web_view, &bg);
}

static void apply_theme(mw_linux_app_t *app, mw_theme_t theme) {
    app->theme = theme;
    gpointer settings = g_gtk.gtk_settings_get_default();
    if (settings) {
        gboolean dark = is_effective_dark(app) ? 1 : 0;
        g_gtk.g_object_set(settings, "gtk-application-prefer-dark-theme", dark, (const char *)NULL);
    }
    if (!app->printing) {
        set_webview_bg_for_theme(app);
    }
}

static bool extract_portal_dark_from_variant(gpointer v, bool *out_dark) {
    if (!v || !out_dark) return false;
    gpointer u_type = g_gtk.g_variant_type_new("u");
    gpointer v_type = g_gtk.g_variant_type_new("v");
    gpointer cur = v;
    gpointer owned1 = NULL, owned2 = NULL;
    /* Unwrap nested variants safely: Read returns (v) where v wraps v(u) or u */
    if (g_gtk.g_variant_is_of_type(cur, v_type)) {
        owned1 = g_gtk.g_variant_get_variant(cur);
        if (owned1) cur = owned1;
    }
    if (g_gtk.g_variant_is_of_type(cur, v_type)) {
        owned2 = g_gtk.g_variant_get_variant(cur);
        if (owned2) cur = owned2;
    }
    bool ok = false;
    if (g_gtk.g_variant_is_of_type(cur, u_type)) {
        guint32 scheme = g_gtk.g_variant_get_uint32(cur);
        *out_dark = (scheme == 1); /* 1 = Prefer Dark */
        ok = true;
    }
    if (owned2) g_gtk.g_variant_unref(owned2);
    if (owned1) g_gtk.g_variant_unref(owned1);
    g_gtk.g_variant_type_free(v_type);
    g_gtk.g_variant_type_free(u_type);
    return ok;
}

static void on_portal_setting_changed(gpointer conn, const gchar *sender, const gchar *obj_path,
                                      const gchar *iface, const gchar *sig_name, gpointer params,
                                      gpointer user_data) {
    (void)conn; (void)sender; (void)obj_path; (void)iface; (void)sig_name;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!app || !params) return;
    /* params is (ssv): namespace, key, value — filter strictly for key == "color-scheme". */
    gpointer key_v = g_gtk.g_variant_get_child_value(params, 1);
    if (!key_v) return;
    gpointer s_type = g_gtk.g_variant_type_new("s");
    bool is_color_scheme = false;
    if (g_gtk.g_variant_is_of_type(key_v, s_type)) {
        const gchar *key = g_gtk.g_variant_get_string(key_v, NULL);
        if (key && strcmp(key, "color-scheme") == 0) {
            is_color_scheme = true;
        }
    }
    g_gtk.g_variant_type_free(s_type);
    g_gtk.g_variant_unref(key_v);
    if (!is_color_scheme) return;

    gpointer v = g_gtk.g_variant_get_child_value(params, 2);
    if (v) {
        bool dark = false;
        bool ok = extract_portal_dark_from_variant(v, &dark);
        g_gtk.g_variant_unref(v);
        if (ok) {
            app->system_dark = dark;
            if (app->theme == MW_THEME_SYSTEM) {
                apply_theme(app, MW_THEME_SYSTEM);
            }
        }
    }
}

static void init_portal_theme_watch(mw_linux_app_t *app) {
    /* Query initial color-scheme with short timeout (300ms) so startup never stalls. */
    gpointer children[2] = {
        g_gtk.g_variant_new_string("org.freedesktop.appearance"),
        g_gtk.g_variant_new_string("color-scheme"),
    };
    gpointer params = g_gtk.g_variant_new_tuple(children, 2);
    gpointer reply = NULL;
    if (dbus_session_call("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
                          "org.freedesktop.portal.Settings", "Read", params, 300, &reply)) {
        gpointer child0 = g_gtk.g_variant_get_child_value(reply, 0);
        if (child0) {
            bool dark = false;
            if (extract_portal_dark_from_variant(child0, &dark)) {
                app->system_dark = dark;
            }
            g_gtk.g_variant_unref(child0);
        }
        g_gtk.g_variant_unref(reply);
    }

    GError *err = NULL;
    app->dbus_conn = g_gtk.g_bus_get_sync(MW_G_BUS_TYPE_SESSION, NULL, &err);
    if (err) g_gtk.g_error_free(err);
    if (app->dbus_conn) {
        app->portal_theme_sub = g_gtk.g_dbus_connection_signal_subscribe(
            app->dbus_conn, "org.freedesktop.portal.Desktop", "org.freedesktop.portal.Settings",
            "SettingChanged", "/org/freedesktop/portal/desktop", "org.freedesktop.appearance",
            0, (gpointer)(uintptr_t)on_portal_setting_changed, app, NULL);
    }
}

/* ---- GTK file chooser sizing hook (matches desktop/web/toolkit_linux.go) ---- */

#define FILE_CHOOSER_MARGIN 48
#define FILE_CHOOSER_CHARS 12

typedef struct {
    gpointer *items;
    size_t count;
    size_t cap;
} widget_vec_t;

static void widget_vec_push(widget_vec_t *v, gpointer w) {
    if (v->count >= v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 32;
        gpointer *ni = (gpointer *)realloc(v->items, ncap * sizeof(gpointer));
        if (!ni) return;
        v->items = ni;
        v->cap = ncap;
    }
    v->items[v->count++] = w;
}

static void collect_child_cb(gpointer w, gpointer data) {
    widget_vec_push((widget_vec_t *)data, w);
}

static gboolean file_chooser_realize_hook(gpointer ihint, guint n_params, const GValue *values, gpointer data) {
    (void)ihint; (void)n_params; (void)data;
    gpointer w = g_gtk.g_value_get_object(values);
    if (!w || !g_gtk.g_type_check_instance_is_a(w, g_gtk.gtk_file_chooser_dialog_get_type())) {
        return 1;
    }
    gpointer d = g_gtk.gdk_display_get_default();
    if (!d) return 1;
    gpointer monitor = NULL;
    gint width = 1 << 20, height = 1 << 20;
    gpointer parent = g_gtk.gtk_window_get_transient_for(w);
    if (parent) {
        g_gtk.gtk_window_get_size(parent, &width, &height);
        gpointer gwin = g_gtk.gtk_widget_get_window(parent);
        if (gwin) monitor = g_gtk.gdk_display_get_monitor_at_window(d, gwin);
    }
    if (!monitor) monitor = g_gtk.gdk_display_get_monitor(d, 0);
    if (!monitor) return 1;

    GdkRectangle area;
    memset(&area, 0, sizeof(area));
    g_gtk.gdk_monitor_get_workarea(monitor, &area);
    gint mw = (area.width < width ? area.width : width) - 2 * FILE_CHOOSER_MARGIN;
    gint mh = (area.height < height ? area.height : height) - 2 * FILE_CHOOSER_MARGIN;
    if (mw < 1) mw = 1;
    if (mh < 1) mh = 1;

    GdkGeometry geom;
    memset(&geom, 0, sizeof(geom));
    geom.max_width = mw;
    geom.max_height = mh;
    g_gtk.gtk_window_set_geometry_hints(w, NULL, &geom, MW_GDK_HINT_MAX_SIZE);

    gint least = 0, natural = 0;
    g_gtk.gtk_widget_get_preferred_width(w, &least, &natural);
    if (least > geom.max_width) {
        GType container_t = g_gtk.gtk_container_get_type();
        GType entry_t = g_gtk.gtk_entry_get_type();
        widget_vec_t queue = {0}, entries = {0};
        widget_vec_push(&queue, w);
        for (size_t i = 0; i < queue.count; i++) {
            gpointer cur = queue.items[i];
            if (g_gtk.g_type_check_instance_is_a(cur, entry_t)) {
                widget_vec_push(&entries, cur);
            }
            if (g_gtk.g_type_check_instance_is_a(cur, container_t)) {
                g_gtk.gtk_container_forall(cur, collect_child_cb, &queue);
            }
        }
        for (gint chars = 40; chars >= FILE_CHOOSER_CHARS; chars -= 4) {
            g_gtk.gtk_widget_get_preferred_width(w, &least, &natural);
            if (least <= geom.max_width) break;
            for (size_t i = 0; i < entries.count; i++) {
                if (g_gtk.gtk_entry_get_width_chars(entries.items[i]) > chars) {
                    g_gtk.gtk_entry_set_width_chars(entries.items[i], chars);
                }
            }
        }
        free(queue.items);
        free(entries.items);
    }
    return 1;
}

static void setup_size_file_choosers(void) {
    guint sig = g_gtk.g_signal_lookup("realize", g_gtk.gtk_widget_get_type());
    if (sig != 0) {
        g_gtk.g_signal_add_emission_hook(sig, 0, file_chooser_realize_hook, NULL, NULL);
    }
}

/* ---- WebKitGTK >=2.52 file drop bridge (matches desktop/web/drop_linux.go) ---- */

static gboolean on_run_file_chooser(gpointer web_view, gpointer request, gpointer user_data) {
    (void)web_view;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!app || app->drop_answer.count == 0) {
        return 0; /* let WebKit open the user's own chooser */
    }
    const gchar **files = (const gchar **)calloc(app->drop_answer.count + 1, sizeof(const gchar *));
    if (files) {
        for (size_t i = 0; i < app->drop_answer.count; i++) {
            files[i] = app->drop_answer.items[i];
        }
        files[app->drop_answer.count] = NULL;
        g_gtk.webkit_file_chooser_request_select_files(request, files);
        free(files);
    }
    path_list_free(&app->drop_answer);
    if (app->drop_timeout_tag) {
        g_gtk.g_source_remove(app->drop_timeout_tag);
        app->drop_timeout_tag = 0;
    }
    return 1;
}

static gboolean drag_data_received_hook(gpointer ihint, guint n_params, const GValue *values, gpointer data) {
    (void)ihint;
    mw_linux_app_t *app = (mw_linux_app_t *)data;
    if (!app || n_params < 5) return 1;
    gpointer widget = g_gtk.g_value_get_object(&values[0]);
    if (!widget || !g_gtk.g_type_check_instance_is_a(widget, g_gtk.webkit_web_view_get_type())) {
        return 1;
    }
    if (!g_gtk.g_object_get_data(widget, "markitai-web-chooser")) {
        g_gtk.g_object_set_data(widget, "markitai-web-chooser", (gpointer)(uintptr_t)1);
        g_gtk.g_signal_connect_data(widget, "run-file-chooser", (GCallback)on_run_file_chooser, app, NULL, 0);
    }
    gpointer drag = g_gtk.g_value_get_object(&values[1]);
    if (drag && !g_gtk.g_object_get_data(drag, "markitai-web-drag")) {
        g_gtk.g_object_set_data(drag, "markitai-web-drag", (gpointer)(uintptr_t)1);
        path_list_free(&app->drop_paths);
    }
    gpointer sel = g_gtk.g_value_get_boxed(&values[4]);
    if (sel) {
        gchar **uris = g_gtk.gtk_selection_data_get_uris(sel);
        if (uris) {
            path_list_free(&app->drop_paths);
            size_t n = 0;
            while (uris[n]) n++;
            if (n > 0) {
                app->drop_paths.items = (char **)calloc(n + 1, sizeof(char *));
                if (app->drop_paths.items) {
                    for (size_t i = 0; i < n; i++) {
                        gchar *p = g_gtk.g_filename_from_uri(uris[i], NULL, NULL);
                        if (p) {
                            app->drop_paths.items[app->drop_paths.count++] = strdup(p);
                            g_gtk.g_free(p);
                        }
                    }
                }
            }
            g_gtk.g_strfreev(uris);
        }
    }
    return 1;
}

static void setup_watch_drops(mw_linux_app_t *app) {
    guint sig = g_gtk.g_signal_lookup("drag-data-received", g_gtk.gtk_widget_get_type());
    if (sig != 0) {
        g_gtk.g_signal_add_emission_hook(sig, 0, drag_data_received_hook, app, NULL);
    }
}

static gboolean on_drop_timeout(gpointer user_data) {
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    app->drop_timeout_tag = 0;
    path_list_free(&app->drop_answer);
    return 0;
}

/* ---- JS evaluation helper ---- */

static void eval_js_fire_and_forget(gpointer web_view, const char *script) {
    if (!web_view || !script) return;
    if (g_gtk.webkit_web_view_run_javascript) {
        g_gtk.webkit_web_view_run_javascript(web_view, script, NULL, NULL, NULL);
    } else if (g_gtk.webkit_web_view_call_async_javascript_function) {
        g_gtk.webkit_web_view_call_async_javascript_function(web_view, script, -1, NULL, NULL, NULL, NULL, NULL, NULL);
    }
}

/* ---- Dialogs, SaveAs, External links, Show in folder ---- */

static void show_warning(mw_linux_app_t *app, const char *message, const char *detail) {
    if (!app->window) return;
    gpointer dlg = g_gtk.gtk_message_dialog_new(app->window,
                                                MW_GTK_DIALOG_MODAL | MW_GTK_DIALOG_DESTROY_WITH_PARENT,
                                                MW_GTK_MESSAGE_WARNING, MW_GTK_BUTTONS_OK, "%s",
                                                message ? message : "");
    if (!dlg) return;
    if (detail && detail[0]) {
        g_gtk.gtk_message_dialog_format_secondary_text(dlg, "%s", detail);
    }
    g_gtk.gtk_dialog_run(dlg);
    g_gtk.gtk_widget_destroy(dlg);
}

static void open_external_url(mw_linux_app_t *app, const char *url) {
    (void)app;
    if (!url || !url[0]) return;
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        char path[1100];
        snprintf(path, sizeof(path), "%s/external", app->cfg.e2e_dir);
        FILE *f = fopen(path, "ab");
        if (f) {
            fprintf(f, "%s\n", url);
            fclose(f);
        }
        return;
    }
#endif
    (void)launch_as_user(url);
}

static void show_log_in_folder(mw_linux_app_t *app) {
    char log_path[1100];
    snprintf(log_path, sizeof(log_path), "%s/serve.log", app->cfg.logs_dir);
    char *uri = file_uri_from_path(log_path);
    if (!uri) return;

    gpointer s_type = g_gtk.g_variant_type_new("s");
    gpointer uri_v = g_gtk.g_variant_new_string(uri);
    gpointer arr = g_gtk.g_variant_new_array(s_type, &uri_v, 1);
    g_gtk.g_variant_type_free(s_type);
    gpointer args[2] = { arr, g_gtk.g_variant_new_string("") };
    gpointer params = g_gtk.g_variant_new_tuple(args, 2);
    free(uri);

    if (!dbus_session_call("org.freedesktop.FileManager1", "/org/freedesktop/FileManager1",
                           "org.freedesktop.FileManager1", "ShowItems", params, -1, NULL)) {
        char *dir_uri = file_uri_from_path(app->cfg.logs_dir);
        if (dir_uri) {
            (void)launch_as_user(dir_uri);
            free(dir_uri);
        }
    }
}

static const char *path_basename(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static const char *path_extension(const char *path) {
    const char *base = path_basename(path);
    const char *dot = strrchr(base, '.');
    return (dot && dot != base) ? dot : "";
}

static bool ask_replace_file(mw_linux_app_t *app, const char *path) {
    const mw_texts_t *t = app_texts(app);
    char msg[512];
    mw_fmt_exists(t, path_basename(path), msg, sizeof(msg));
    gpointer dlg = g_gtk.gtk_message_dialog_new(app->window,
                                                MW_GTK_DIALOG_MODAL | MW_GTK_DIALOG_DESTROY_WITH_PARENT,
                                                MW_GTK_MESSAGE_WARNING, MW_GTK_BUTTONS_NONE, "%s", msg);
    if (!dlg) return false;
    g_gtk.gtk_message_dialog_format_secondary_text(dlg, "%s", t->exists_detail);
    g_gtk.gtk_dialog_add_button(dlg, t->replace, 0);
    g_gtk.gtk_dialog_add_button(dlg, t->cancel, 1);
    g_gtk.gtk_dialog_set_default_response(dlg, 1);
    gint resp = g_gtk.gtk_dialog_run(dlg);
    g_gtk.gtk_widget_destroy(dlg);
    return resp == 0;
}

static bool save_as_suggested(mw_linux_app_t *app, const char *suggested, char *out, size_t cap) {
    out[0] = '\0';
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        const char *mode = getenv("MARKITAI_WEB_E2E_SAVE");
        if (mode && strcmp(mode, "cancel") == 0) return false;
        char saved_dir[1100];
        snprintf(saved_dir, sizeof(saved_dir), "%s/saved", app->cfg.e2e_dir);
        if (mw_mkdir_p(saved_dir, 0700) != 0) return false;
        snprintf(out, cap, "%s/%s", saved_dir, path_basename(suggested));
        return true;
    }
#endif

    const char *dot_ext = path_extension(suggested);
    const char *ext_no_dot = (dot_ext[0] == '.') ? dot_ext + 1 : "";
    char at[1200];
    snprintf(at, sizeof(at), "%s", suggested);

    for (;;) {
        gpointer chooser = g_gtk.gtk_file_chooser_native_new(NULL, app->window, MW_GTK_FILE_CHOOSER_ACTION_SAVE, NULL, NULL);
        if (!chooser) return false;

        char dir[1200];
        snprintf(dir, sizeof(dir), "%s", at);
        char *slash = strrchr(dir, '/');
        if (slash) {
            *slash = '\0';
            if (dir[0]) g_gtk.gtk_file_chooser_set_current_folder(chooser, dir);
            g_gtk.gtk_file_chooser_set_current_name(chooser, slash + 1);
        } else {
            g_gtk.gtk_file_chooser_set_current_name(chooser, at);
        }
        g_gtk.gtk_file_chooser_set_do_overwrite_confirmation(chooser, 1);
        g_gtk.gtk_file_chooser_set_create_folders(chooser, 1);

        if (ext_no_dot[0]) {
            gpointer filt = g_gtk.gtk_file_filter_new();
            if (filt) {
                char label[128], pat[64];
                const char *fmt_name = mw_format_label(ext_no_dot);
                if (fmt_name) {
                    snprintf(label, sizeof(label), "%s (*.%s)", fmt_name, ext_no_dot);
                } else {
                    char upper[32];
                    size_t i = 0;
                    for (; ext_no_dot[i] && i + 1 < sizeof(upper); i++) {
                        upper[i] = (char)toupper((unsigned char)ext_no_dot[i]);
                    }
                    upper[i] = '\0';
                    snprintf(label, sizeof(label), "%s (*.%s)", upper, ext_no_dot);
                }
                snprintf(pat, sizeof(pat), "*.%s", ext_no_dot);
                g_gtk.gtk_file_filter_set_name(filt, label);
                g_gtk.gtk_file_filter_add_pattern(filt, pat);
                g_gtk.gtk_file_chooser_add_filter(chooser, filt);
            }
        }

        gint res = g_gtk.gtk_native_dialog_run(chooser);
        gchar *fname = (res == MW_GTK_RESPONSE_ACCEPT) ? g_gtk.gtk_file_chooser_get_filename(chooser) : NULL;
        g_gtk.gtk_native_dialog_destroy(chooser);
        if (!fname || !fname[0]) {
            if (fname) g_gtk.g_free(fname);
            return false;
        }
        size_t flen = strlen(fname);
        size_t elen = strlen(dot_ext);
        const char *chosen_ext = path_extension(fname);
        bool needs_ext = (dot_ext[0] != '\0' && !mw_format_ext_matches(dot_ext, chosen_ext));
        size_t needed = flen + (needs_ext ? elen : 0) + 1;
        if (needed > cap) {
            g_gtk.g_free(fname);
            show_warning(app, app_texts(app)->save_failed, "file path is too long");
            return false;
        }
        char *target = (char *)malloc(needed);
        if (!target) {
            g_gtk.g_free(fname);
            return false;
        }
        if (needs_ext) {
            snprintf(target, needed, "%s%s", fname, dot_ext);
        } else {
            snprintf(target, needed, "%s", fname);
        }
        g_gtk.g_free(fname);

        if (!needs_ext) {
            snprintf(out, cap, "%s", target);
            free(target);
            return true;
        }
        struct stat st;
        if (lstat(target, &st) != 0 || ask_replace_file(app, target)) {
            snprintf(out, cap, "%s", target);
            free(target);
            return true;
        }
        if (strlen(target) < sizeof(at)) {
            snprintf(at, sizeof(at), "%s", target);
        }
        free(target);
    }
}

/* ---- Programmatic A4 PrintToPDF (exact parity with desktop/web/window.go) ---- */

static void finish_print_common(mw_print_ctx_t *pctx, bool ok, const char *err_msg) {
    mw_linux_app_t *app = pctx->app;
    app->printing = false;
    if (app->web_view) {
        gpointer settings = g_gtk.webkit_web_view_get_settings(app->web_view);
        if (settings) g_gtk.webkit_settings_set_print_backgrounds(settings, pctx->prev_print_bg);
        set_webview_bg_for_theme(app);
        eval_js_fire_and_forget(app->web_view,
            "document.documentElement.style.removeProperty('color-scheme'); dispatchEvent(new Event('afterprint'));");
    }

    char *pdf_bytes = NULL;
    size_t pdf_len = 0;
    if (ok) {
        FILE *f = fopen(pctx->temp_path, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            if (sz > 0 && sz < (64 << 20)) {
                fseek(f, 0, SEEK_SET);
                pdf_bytes = (char *)malloc((size_t)sz);
                if (pdf_bytes) {
                    pdf_len = fread(pdf_bytes, 1, (size_t)sz, f);
                }
            }
            fclose(f);
        }
    }
    unlink(pctx->temp_path);

    char safe_name[256];
    mw_file_name(pctx->title, safe_name, sizeof(safe_name));
    free(pctx);

    const mw_texts_t *t = app_texts(app);
    if (!ok || !pdf_bytes || pdf_len == 0) {
        free(pdf_bytes);
        show_warning(app, t->save_failed, err_msg ? err_msg : "printing to PDF failed");
        return;
    }

    char suggested[1400], dest[1400];
    snprintf(suggested, sizeof(suggested), "%s/%s.pdf", app->cfg.downloads_dir, safe_name);
    if (save_as_suggested(app, suggested, dest, sizeof(dest))) {
        char tmp_path[1440];
        int fd = -1;
        bool wrote = false;
        int saved_errno = 0;
        if (create_sibling_temp(dest, tmp_path, sizeof(tmp_path), &fd)) {
            size_t off = 0;
            wrote = true;
            while (off < pdf_len) {
                ssize_t w = write(fd, pdf_bytes + off, pdf_len - off);
                if (w < 0) {
                    if (errno == EINTR) continue;
                    saved_errno = errno;
                    wrote = false;
                    break;
                }
                if (w == 0) {
                    saved_errno = EIO;
                    wrote = false;
                    break;
                }
                off += (size_t)w;
            }
            if (wrote && fchmod(fd, 0644) != 0) {
                /* Best-effort permissions; keep going if filesystem rejects chmod. */
            }
            if (close(fd) != 0 && wrote) {
                saved_errno = errno;
                wrote = false;
            }
            if (wrote && rename(tmp_path, dest) != 0) {
                saved_errno = errno;
                wrote = false;
            }
            if (!wrote) {
                unlink(tmp_path);
            }
        } else {
            saved_errno = errno;
        }
        if (!wrote) {
            show_warning(app, t->save_failed, strerror(saved_errno ? saved_errno : EIO));
        }
    }
    free(pdf_bytes);
}

static void on_print_finished(gpointer op, gpointer user_data) {
    mw_print_ctx_t *pctx = (mw_print_ctx_t *)user_data;
    g_gtk.g_object_unref(op);
    bool ok = !pctx->failed;
    char err_copy[256];
    snprintf(err_copy, sizeof(err_copy), "%s", pctx->err_msg);
    finish_print_common(pctx, ok, ok ? NULL : (err_copy[0] ? err_copy : "print failed"));
}

static void on_print_failed(gpointer op, GError *err, gpointer user_data) {
    (void)op;
    mw_print_ctx_t *pctx = (mw_print_ctx_t *)user_data;
    pctx->failed = true;
    const char *msg = (err && err->message) ? err->message : "print failed";
    snprintf(pctx->err_msg, sizeof(pctx->err_msg), "%s", msg);
}

static void on_pdf_prep_done(gpointer src, gpointer res, gpointer user_data) {
    mw_print_ctx_t *pctx = (mw_print_ctx_t *)user_data;
    mw_linux_app_t *app = pctx->app;
    if (g_gtk.webkit_web_view_run_javascript_finish && res) {
        GError *err = NULL;
        gpointer jr = g_gtk.webkit_web_view_run_javascript_finish(src, res, &err);
        if (jr) g_gtk.webkit_javascript_result_unref(jr);
        if (err) g_gtk.g_error_free(err);
    }

    char *uri = file_uri_from_path(pctx->temp_path);
    if (!uri) {
        finish_print_common(pctx, false, "could not build output URI");
        return;
    }

    gpointer ps = g_gtk.gtk_print_settings_new();
    g_gtk.gtk_print_settings_set(ps, "printer", "Print to File");
    g_gtk.gtk_print_settings_set(ps, "output-file-format", "pdf");
    g_gtk.gtk_print_settings_set(ps, "output-uri", uri);
    free(uri);

    gpointer setup = g_gtk.gtk_page_setup_new();
    gpointer a4 = g_gtk.gtk_paper_size_new("iso_a4");
    g_gtk.gtk_page_setup_set_paper_size(setup, a4);
    g_gtk.gtk_paper_size_free(a4);
    g_gtk.gtk_page_setup_set_top_margin(setup, 14.0, MW_GTK_UNIT_MM);
    g_gtk.gtk_page_setup_set_bottom_margin(setup, 14.0, MW_GTK_UNIT_MM);
    g_gtk.gtk_page_setup_set_left_margin(setup, 12.0, MW_GTK_UNIT_MM);
    g_gtk.gtk_page_setup_set_right_margin(setup, 12.0, MW_GTK_UNIT_MM);

    gpointer op = g_gtk.webkit_print_operation_new(app->web_view);
    g_gtk.webkit_print_operation_set_print_settings(op, ps);
    g_gtk.webkit_print_operation_set_page_setup(op, setup);
    g_gtk.g_object_unref(ps);
    g_gtk.g_object_unref(setup);

    g_gtk.g_signal_connect_data(op, "finished", (GCallback)on_print_finished, pctx, NULL, 0);
    g_gtk.g_signal_connect_data(op, "failed", (GCallback)on_print_failed, pctx, NULL, 0);
    g_gtk.webkit_print_operation_print(op);
}

static void start_export_pdf(mw_linux_app_t *app) {
    if (!app->web_view || app->printing) return;
    char tmpl[1024];
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !tmp[0]) tmp = "/tmp";
    snprintf(tmpl, sizeof(tmpl), "%s/markitai-pdf-XXXXXX.pdf", tmp);
    int fd = mkstemps(tmpl, 4);
    if (fd < 0) {
        show_warning(app, app_texts(app)->save_failed, "could not create temporary file");
        return;
    }
    close(fd);

    mw_print_ctx_t *pctx = (mw_print_ctx_t *)calloc(1, sizeof(*pctx));
    if (!pctx) {
        unlink(tmpl);
        return;
    }
    pctx->app = app;
    snprintf(pctx->temp_path, sizeof(pctx->temp_path), "%s", tmpl);
    const gchar *title = g_gtk.webkit_web_view_get_title(app->web_view);
    snprintf(pctx->title, sizeof(pctx->title), "%s", title ? title : "");

    app->printing = true;
    GdkRGBA white = { 1.0, 1.0, 1.0, 1.0 };
    g_gtk.webkit_web_view_set_background_color(app->web_view, &white);

    gpointer settings = g_gtk.webkit_web_view_get_settings(app->web_view);
    if (settings) {
        pctx->prev_print_bg = g_gtk.webkit_settings_get_print_backgrounds(settings);
        g_gtk.webkit_settings_set_print_backgrounds(settings, 1);
    }

    const char *prep_js = "document.documentElement.style.setProperty('color-scheme', 'light', 'important');";
    if (g_gtk.webkit_web_view_run_javascript) {
        g_gtk.webkit_web_view_run_javascript(app->web_view, prep_js, NULL, on_pdf_prep_done, pctx);
    } else {
        on_pdf_prep_done(app->web_view, NULL, pctx);
    }
}

/* ---- Phase rendering with 150ms Starting grace timer ---- */

static void draw_phase(mw_linux_app_t *app, const mw_phase_t *phase) {
    if (!app->web_view) return;
    int paint = app->paints + 1;
    mw_page_t pg;
    mw_render_page(phase, app_texts(app), paint, &pg);
    if (!pg.url && !pg.html) {
        mw_page_free(&pg);
        return;
    }

    mw_sight_t s;
    memset(&s, 0, sizeof(s));
    if (pg.url) {
        snprintf(s.token, sizeof(s.token), "%s", phase->child.token);
    } else {
        s.paint = paint;
        if (paint > app->paints) app->paints = paint;
    }
    app->has_painted = true;
    app->latest = s;
    app->settled = false;

    if (pg.url) {
        g_gtk.webkit_web_view_load_uri(app->web_view, pg.url);
    } else {
        g_gtk.webkit_web_view_load_html(app->web_view, pg.html, NULL);
    }
    mw_page_free(&pg);
}

static gboolean on_grace_timeout(gpointer user_data) {
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    app->grace_tag = 0;
    if (app->has_grace_phase) {
        mw_phase_t pending = app->grace_phase;
        app->has_grace_phase = false;
        draw_phase(app, &pending);
    }
    return 0;
}

static void show_phase(mw_linux_app_t *app, const mw_phase_t *phase) {
    if (!app->web_view) return;
    bool first_paint = (!app->has_painted && app->paints == 0);
    if (first_paint && (phase->kind == MW_PHASE_PREPARING || phase->kind == MW_PHASE_STARTING)) {
        app->grace_phase = *phase;
        app->has_grace_phase = true;
        if (app->grace_tag == 0) {
            app->grace_tag = g_gtk.g_timeout_add(MW_STARTING_GRACE_MS, on_grace_timeout, app);
        }
        return;
    }
    app->has_grace_phase = false;
    if (app->grace_tag != 0) {
        g_gtk.g_source_remove(app->grace_tag);
        app->grace_tag = 0;
    }
    draw_phase(app, phase);
}

typedef struct {
    mw_linux_app_t *app;
    mw_phase_t phase;
} phase_idle_t;

static gboolean idle_show_phase(gpointer data) {
    phase_idle_t *pi = (phase_idle_t *)data;
    show_phase(pi->app, &pi->phase);
    free(pi);
    return 0;
}

static void cb_sidecar_show(const mw_phase_t *phase, void *ctx) {
    phase_idle_t *pi = (phase_idle_t *)malloc(sizeof(*pi));
    if (!pi) return;
    pi->app = (mw_linux_app_t *)ctx;
    pi->phase = *phase;
    g_gtk.g_idle_add(idle_show_phase, pi);
}

/* ---- Quit gate, termination, and second instance ---- */

static void focus_window(mw_linux_app_t *app) {
    if (!app->window) return;
    g_gtk.gtk_window_deiconify(app->window);
    g_gtk.gtk_window_present(app->window);
}

static void close_modal_questions(mw_linux_app_t *app) {
    if (!app->window) return;
    GList *list = g_gtk.gtk_window_list_toplevels();
    GType md_type = g_gtk.gtk_message_dialog_get_type();
    for (GList *l = list; l != NULL; l = l->next) {
        if (g_gtk.g_type_check_instance_is_a(l->data, md_type) &&
            g_gtk.gtk_window_get_transient_for(l->data) == app->window) {
            g_gtk.gtk_dialog_response(l->data, MW_GTK_RESPONSE_DELETE_EVENT);
        }
    }
    g_gtk.g_list_free(list);
}

static gboolean idle_finish_quit(gpointer user_data) {
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    app->leaving = true;
    g_gtk.gtk_main_quit();
    return 0;
}

static void *wait_stopped_thread(void *arg) {
    mw_linux_app_t *app = (mw_linux_app_t *)arg;
    if (app->sidecar) {
        mw_sidecar_wait_done(app->sidecar, -1);
    }
    g_gtk.g_idle_add(idle_finish_quit, app);
    return NULL;
}

static void quit_when_sidecar_stopped(mw_linux_app_t *app) {
    if (app->quit_waiter_started) return;
    if (pthread_create(&app->quit_waiter_thread, NULL, wait_stopped_thread, app) == 0) {
        app->quit_waiter_started = true;
    } else {
        g_gtk.g_idle_add(idle_finish_quit, app);
    }
}

typedef enum {
    MW_QUIT_WHEN_DONE = 0,
    MW_QUIT_STOP_NOW,
    MW_QUIT_CANCEL
} mw_quit_choice_t;

static mw_quit_choice_t ask_quit_busy(mw_linux_app_t *app, mw_busy_t b) {
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        char asked_path[1100];
        snprintf(asked_path, sizeof(asked_path), "%s/asked", app->cfg.e2e_dir);
        FILE *f = fopen(asked_path, "wb");
        if (f) {
            if (b.known) fprintf(f, "%d", b.n);
            else fprintf(f, "unknown");
            fclose(f);
        }
        const char *ans = getenv("MARKITAI_WEB_E2E_QUIT");
        if (ans && strcmp(ans, "now") == 0) return MW_QUIT_STOP_NOW;
        if (ans && strcmp(ans, "cancel") == 0) return MW_QUIT_CANCEL;
        return MW_QUIT_WHEN_DONE;
    }
#endif

    const mw_texts_t *t = app_texts(app);
    char msg[512];
    mw_fmt_unfinished(t, b, msg, sizeof(msg));
    gpointer dlg = g_gtk.gtk_message_dialog_new(app->window,
                                                MW_GTK_DIALOG_MODAL | MW_GTK_DIALOG_DESTROY_WITH_PARENT,
                                                MW_GTK_MESSAGE_WARNING, MW_GTK_BUTTONS_NONE, "%s", msg);
    if (!dlg) return MW_QUIT_CANCEL;
    g_gtk.gtk_message_dialog_format_secondary_text(dlg, "%s", t->quit_detail);
    /* Linux: no destructive-action class on Stop and Quit (matches desktop/web/main.go destructiveQuit). */
    g_gtk.gtk_dialog_add_button(dlg, t->quit_when_done, 0);
    g_gtk.gtk_dialog_add_button(dlg, t->stop_and_quit, 1);
    g_gtk.gtk_dialog_add_button(dlg, t->cancel, 2);
    g_gtk.gtk_dialog_set_default_response(dlg, 0);

    gint resp = g_gtk.gtk_dialog_run(dlg);
    g_gtk.gtk_widget_destroy(dlg);
    if (resp == 0) return MW_QUIT_WHEN_DONE;
    if (resp == 1) return MW_QUIT_STOP_NOW;
    return MW_QUIT_CANCEL;
}

typedef struct {
    mw_linux_app_t *app;
    mw_busy_t busy;
} ask_idle_t;

static gboolean idle_ask_and_quit(gpointer data) {
    ask_idle_t *ai = (ask_idle_t *)data;
    mw_linux_app_t *app = ai->app;
    mw_busy_t b = ai->busy;
    free(ai);

    mw_quit_choice_t choice = ask_quit_busy(app, b);
    if (atomic_load(&app->ending)) {
        return 0; /* terminate already took over */
    }
    if (choice == MW_QUIT_CANCEL) {
        atomic_store(&app->asking, false);
        return 0;
    }
    mw_sidecar_stop(app->sidecar, choice == MW_QUIT_STOP_NOW ? MW_STOP_NOW : MW_STOP_WHEN_DONE);
    quit_when_sidecar_stopped(app);
    return 0;
}

static void request_quit(mw_linux_app_t *app) {
    if (app->leaving || !app->sidecar) {
        app->leaving = true;
        g_gtk.gtk_main_quit();
        return;
    }
    mw_phase_t p = mw_sidecar_phase(app->sidecar);
    mw_busy_t b;
    bool ending = atomic_load(&app->ending);
    mw_gate_t g = mw_quit_gate(&p, atomic_load(&app->asking), ending, cb_unfinished, app, &b);
    switch (g) {
        case MW_GATE_LEAVE:
            app->leaving = true;
            g_gtk.gtk_main_quit();
            break;
        case MW_GATE_DRAIN:
            mw_sidecar_stop(app->sidecar, MW_STOP_WHEN_DONE);
            if (mw_sidecar_wait_done(app->sidecar, MW_IDLE_STOP_MS)) {
                app->leaving = true;
                g_gtk.gtk_main_quit();
                return;
            }
            atomic_store(&app->asking, true);
            quit_when_sidecar_stopped(app);
            break;
        case MW_GATE_ASK:
            atomic_store(&app->asking, true);
            if (ending) {
                mw_sidecar_stop(app->sidecar, MW_STOP_WHEN_DONE);
                quit_when_sidecar_stopped(app);
                return;
            }
            {
                ask_idle_t *ai = (ask_idle_t *)malloc(sizeof(*ai));
                if (ai) {
                    ai->app = app;
                    ai->busy = b;
                    g_gtk.g_idle_add(idle_ask_and_quit, ai);
                }
            }
            break;
        case MW_GATE_FOCUS:
            focus_window(app);
            break;
        case MW_GATE_WAIT:
            quit_when_sidecar_stopped(app);
            break;
    }
}

static gboolean on_unix_terminate(gpointer user_data) {
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!app) return 1;
    if (atomic_exchange(&app->ending, true)) {
        if (app->sidecar) mw_sidecar_stop(app->sidecar, MW_STOP_NOW);
        return 1;
    }
    if (app->sidecar && atomic_load(&app->asking)) {
        mw_sidecar_stop(app->sidecar, MW_STOP_WHEN_DONE);
        quit_when_sidecar_stopped(app);
        close_modal_questions(app);
        return 1;
    }
    request_quit(app);
    return 1;
}

typedef struct {
    mw_linux_app_t *app;
    mw_inst_cmd_t cmd;
} inst_idle_t;

static gboolean idle_instance_cmd(gpointer data) {
    inst_idle_t *ii = (inst_idle_t *)data;
    mw_linux_app_t *app = ii->app;
    mw_inst_cmd_t cmd = ii->cmd;
    free(ii);

    if (cmd == MW_INST_QUIT_NOW) {
        if (!app->sidecar) {
            app->leaving = true;
            g_gtk.gtk_main_quit();
            return 0;
        }
        atomic_store(&app->asking, true);
        mw_sidecar_stop(app->sidecar, MW_STOP_NOW);
        quit_when_sidecar_stopped(app);
    } else if (cmd == MW_INST_FOCUS) {
        focus_window(app);
    }
    return 0;
}

static void cb_instance_cmd(mw_inst_cmd_t cmd, void *ctx) {
    inst_idle_t *ii = (inst_idle_t *)malloc(sizeof(*ii));
    if (!ii) return;
    ii->app = (mw_linux_app_t *)ctx;
    ii->cmd = cmd;
    g_gtk.g_idle_add(idle_instance_cmd, ii);
}

/* ---- Preload JS message parser & dispatcher ---- */

static const char *skip_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static const char *parse_json_str_elem(const char *p, char *out, size_t cap) {
    if (out && cap > 0) out[0] = '\0';
    p = skip_ws(p);
    if (!p || *p != '"') return NULL;
    p++;
    size_t j = 0;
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
        if (out && j + 1 < cap) out[j++] = c;
    }
    if (out && cap > 0) out[j] = '\0';
    return (*p == '"') ? p + 1 : NULL;
}

static const char *parse_json_num_elem(const char *p, double *out) {
    p = skip_ws(p);
    if (!p) return NULL;
    char *end = NULL;
    double v = strtod(p, &end);
    if (end == p) return NULL;
    if (out) *out = v;
    return end;
}

static const char *find_args_array(const char *json) {
    const char *p = strstr(json, "\"args\"");
    if (!p) return NULL;
    p += 6;
    p = skip_ws(p);
    if (*p != ':') return NULL;
    p = skip_ws(p + 1);
    if (*p != '[') return NULL;
    return skip_ws(p + 1);
}

static void handle_preload_message(mw_linux_app_t *app, const char *json) {
    char method[32];
    if (!mw_json_get_string(json, "method", method, sizeof(method))) return;
    const char *args = find_args_array(json);
    if (!args) return;

    if (strcmp(method, "Shown") == 0) {
        double paint_d = 0;
        const char *p = parse_json_num_elem(args, &paint_d);
        if (!p) return;
        p = skip_ws(p);
        if (*p != ',') return;
        char tok[MW_TOKEN_HEX_LEN + 1];
        if (!parse_json_str_elem(p + 1, tok, sizeof(tok))) return;

        mw_sight_t s;
        memset(&s, 0, sizeof(s));
        s.paint = (int)paint_d;
        snprintf(s.token, sizeof(s.token), "%s", tok);
        bool current = sight_equal(&s, &app->latest);
        bool stale = (app->settled && !current);
        app->settled = current;
        if (stale && app->sidecar) {
            mw_phase_t cur = mw_sidecar_phase(app->sidecar);
            show_phase(app, &cur);
        }
    } else if (strcmp(method, "Look") == 0) {
        char lang[32], theme_s[32], doc[64];
        double n_d = 0;
        const char *p = parse_json_str_elem(args, lang, sizeof(lang));
        if (!p) return;
        p = skip_ws(p); if (*p != ',') return;
        p = parse_json_str_elem(p + 1, theme_s, sizeof(theme_s));
        if (!p) return;
        p = skip_ws(p); if (*p != ',') return;
        p = parse_json_str_elem(p + 1, doc, sizeof(doc));
        if (!p) return;
        p = skip_ws(p); if (*p != ',') return;
        if (!parse_json_num_elem(p + 1, &n_d)) return;

        if (!mw_reports_newer(&app->reports, doc, (int)n_d)) return;
        mw_look_t l = mw_look_of(lang, theme_s);
        if (l.has_lang) {
            const char *tag = mw_texts_for(l.lang)->locale_tag;
            atomic_store(&app->active_lang, (int)l.lang);
            atomic_store(&app->chose_lang, 1);
            snprintf(app->active_locale, sizeof(app->active_locale), "%s", tag);
            write_persisted_locale(app->cfg.user_data_dir, tag);
            apply_webkit_languages(app, tag);
        }
        if (app->theme != l.theme) {
            apply_theme(app, l.theme);
        }
        mw_memory_set_theme(&app->memory, l.theme);
        (void)mw_memory_save(&app->memory);
    } else if (strcmp(method, "Key") == 0) {
        char name[32];
        if (!parse_json_str_elem(args, name, sizeof(name))) return;
        if (strcmp(name, "zoom-in") == 0) {
            double z = g_gtk.webkit_web_view_get_zoom_level(app->web_view);
            g_gtk.webkit_web_view_set_zoom_level(app->web_view, mw_next_zoom(z, true));
        } else if (strcmp(name, "zoom-out") == 0) {
            double z = g_gtk.webkit_web_view_get_zoom_level(app->web_view);
            g_gtk.webkit_web_view_set_zoom_level(app->web_view, mw_next_zoom(z, false));
        } else if (strcmp(name, "zoom-reset") == 0) {
            g_gtk.webkit_web_view_set_zoom_level(app->web_view, 1.0);
        } else if (strcmp(name, "full-screen") == 0) {
            if (app->is_fullscreen) g_gtk.gtk_window_unfullscreen(app->window);
            else g_gtk.gtk_window_fullscreen(app->window);
        } else if (strcmp(name, "quit") == 0) {
            request_quit(app);
        }
    } else if (strcmp(method, "FocusWindow") == 0) {
        if (app->window) {
            g_gtk.gtk_window_present(app->window);
        }
    } else if (strcmp(method, "Wheel") == 0) {
        double delta = 0;
        if (!parse_json_num_elem(args, &delta)) return;
        int steps = mw_wheel_add_linux(&app->wheel, delta);
        if (steps != 0) {
            double z = g_gtk.webkit_web_view_get_zoom_level(app->web_view);
            g_gtk.webkit_web_view_set_zoom_level(app->web_view, mw_next_zoom(z, steps > 0));
        }
    } else if (strcmp(method, "Dragged") == 0) {
        double req_id = 0;
        if (!parse_json_num_elem(args, &req_id)) return;
        char js[128];
        snprintf(js, sizeof(js), "window.__mwDraggedReply && window.__mwDraggedReply(%d, %zu);",
                 (int)req_id, app->drop_paths.count);
        eval_js_fire_and_forget(app->web_view, js);
    } else if (strcmp(method, "Drop") == 0) {
        if (app->drop_paths.count == 0) return;
        path_list_free(&app->drop_answer);
        app->drop_answer = app->drop_paths;
        app->drop_paths.items = NULL;
        app->drop_paths.count = 0;
        if (app->drop_timeout_tag) g_gtk.g_source_remove(app->drop_timeout_tag);
        app->drop_timeout_tag = g_gtk.g_timeout_add(5000, on_drop_timeout, app);
        eval_js_fire_and_forget(app->web_view,
            "document.querySelector(\"input[data-drop-input]:enabled\")?.click();");
    }
}

static void on_script_message(gpointer manager, gpointer js_result, gpointer user_data) {
    (void)manager;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!app || !js_result) return;
    gpointer val = g_gtk.webkit_javascript_result_get_js_value(js_result);
    if (!val) return;
    gchar *s = g_gtk.jsc_value_to_string(val);
    if (s) {
        handle_preload_message(app, s);
        g_gtk.g_free(s);
    }
}

/* ---- WebKitGTK policy, window.open, downloads, context menu ---- */

static void handle_open_action(mw_linux_app_t *app, gpointer nav_action) {
    if (!nav_action) return;
    gpointer req_obj = g_gtk.webkit_navigation_action_get_request(nav_action);
    const gchar *uri = req_obj ? g_gtk.webkit_uri_request_get_uri(req_obj) : NULL;
    if (!uri) return;

    mw_req_t r = mw_route(uri, app->open_print);
    if (r == MW_REQ_EXTERNAL) {
        gboolean user_gesture = g_gtk.webkit_navigation_action_is_user_gesture(nav_action);
        gint nav_type = g_gtk.webkit_navigation_action_get_navigation_type(nav_action);
        if (user_gesture || nav_type == MW_WEBKIT_NAVIGATION_TYPE_LINK_CLICKED) {
            open_external_url(app, uri);
        }
        return;
    }

    mw_phase_t p = app->sidecar ? mw_sidecar_phase(app->sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    if (!mw_phase_offers(&p, r)) return;

    switch (r) {
        case MW_REQ_PRINT:
            start_export_pdf(app);
            break;
        case MW_REQ_RETRY:
            if (app->sidecar) mw_sidecar_retry(app->sidecar);
            break;
        case MW_REQ_STOP_NOW:
            if (app->sidecar) mw_sidecar_stop(app->sidecar, MW_STOP_NOW);
            break;
        case MW_REQ_SHOW_LOG:
            show_log_in_folder(app);
            break;
        default:
            break;
    }
}

static bool contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle) return false;
    size_t nlen = strlen(needle);
    for (; *hay; hay++) {
        size_t i = 0;
        while (i < nlen && tolower((unsigned char)hay[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return true;
    }
    return false;
}

static gboolean on_decide_policy(gpointer web_view, gpointer decision, gint type, gpointer user_data) {
    (void)web_view;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (type == MW_WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION) {
        gpointer action = g_gtk.webkit_navigation_policy_decision_get_navigation_action(decision);
        gpointer req = action ? g_gtk.webkit_navigation_action_get_request(action) : NULL;
        const gchar *uri = req ? g_gtk.webkit_uri_request_get_uri(req) : "";
        if (!uri) uri = "";
        if (strcmp(uri, "about:srcdoc") == 0) {
            g_gtk.webkit_policy_decision_use(decision);
            return 1;
        }
        mw_phase_t p = app->sidecar ? mw_sidecar_phase(app->sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        if (mw_stays(&p, uri)) {
            g_gtk.webkit_policy_decision_use(decision);
            return 1;
        }
        g_gtk.webkit_policy_decision_ignore(decision);
        gboolean user_gesture = action ? g_gtk.webkit_navigation_action_is_user_gesture(action) : 0;
        gint nav_type = action ? g_gtk.webkit_navigation_action_get_navigation_type(action) : -1;
        if ((user_gesture || nav_type == MW_WEBKIT_NAVIGATION_TYPE_LINK_CLICKED) &&
            mw_route(uri, app->open_print) == MW_REQ_EXTERNAL) {
            open_external_url(app, uri);
        }
        return 1;
    }
    if (type == MW_WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION) {
        gpointer action = g_gtk.webkit_navigation_policy_decision_get_navigation_action(decision);
        g_gtk.webkit_policy_decision_ignore(decision);
        handle_open_action(app, action);
        return 1;
    }
    if (type == MW_WEBKIT_POLICY_DECISION_TYPE_RESPONSE) {
        if (!g_gtk.webkit_response_policy_decision_is_mime_type_supported(decision)) {
            g_gtk.webkit_policy_decision_download(decision);
            return 1;
        }
        if (g_gtk.soup_message_headers_get_one) {
            gpointer resp = g_gtk.webkit_response_policy_decision_get_response(decision);
            gpointer hdrs = resp ? g_gtk.webkit_uri_response_get_http_headers(resp) : NULL;
            const char *disp = hdrs ? g_gtk.soup_message_headers_get_one(hdrs, "Content-Disposition") : NULL;
            if (disp && contains_ci(disp, "attachment")) {
                g_gtk.webkit_policy_decision_download(decision);
                return 1;
            }
        }
        g_gtk.webkit_policy_decision_use(decision);
        return 1;
    }
    return 0;
}

static gpointer on_create_webview(gpointer web_view, gpointer nav_action, gpointer user_data) {
    (void)web_view;
    handle_open_action((mw_linux_app_t *)user_data, nav_action);
    return NULL;
}

static gboolean on_permission_request(gpointer web_view, gpointer req, gpointer user_data) {
    (void)web_view; (void)user_data;
    g_gtk.webkit_permission_request_deny(req);
    return 1;
}

static void free_dl_ctx(gpointer user_data) {
    mw_dl_ctx_t *dctx = (mw_dl_ctx_t *)user_data;
    if (!dctx) return;
    if (dctx->temp_path[0]) {
        unlink(dctx->temp_path);
        dctx->temp_path[0] = '\0';
    }
    free(dctx);
}

static gboolean on_download_decide_dest(gpointer dl, const gchar *suggested_filename, gpointer user_data) {
    mw_dl_ctx_t *dctx = (mw_dl_ctx_t *)user_data;
    mw_linux_app_t *app = dctx->app;
    const char *name = (suggested_filename && suggested_filename[0]) ? suggested_filename : "download";
    char suggested[1400];
    snprintf(suggested, sizeof(suggested), "%s/%s", app->cfg.downloads_dir, name);
    if (!save_as_suggested(app, suggested, dctx->dest, sizeof(dctx->dest))) {
        g_gtk.webkit_download_cancel(dl);
        return 1;
    }
    if (!create_sibling_temp(dctx->dest, dctx->temp_path, sizeof(dctx->temp_path), NULL)) {
        int saved = errno;
        dctx->failed = true;
        show_warning(app, app_texts(app)->download_failed, strerror(saved ? saved : EIO));
        g_gtk.webkit_download_cancel(dl);
        return 1;
    }
    if (g_gtk.webkit_download_set_allow_overwrite) {
        g_gtk.webkit_download_set_allow_overwrite(dl, 1);
    } else {
        unlink(dctx->temp_path);
    }
    dctx->has_dest = true;
    char *uri = file_uri_from_path(dctx->temp_path);
    if (uri) {
        g_gtk.webkit_download_set_destination(dl, uri);
        free(uri);
    } else {
        g_gtk.webkit_download_set_destination(dl, dctx->temp_path);
    }
    return 1;
}

static void on_download_failed(gpointer dl, GError *err, gpointer user_data) {
    (void)dl;
    mw_dl_ctx_t *dctx = (mw_dl_ctx_t *)user_data;
    mw_linux_app_t *app = dctx->app;
    dctx->failed = true;
    if (dctx->temp_path[0]) {
        unlink(dctx->temp_path);
        dctx->temp_path[0] = '\0';
    }
    /* WebKitDownloadError cancelled = 499; also ignore if user cancelled via save_as. */
    if (err && err->code != 499) {
        show_warning(app, app_texts(app)->download_failed, err->message ? err->message : "download error");
    }
}

static void on_download_finished(gpointer dl, gpointer user_data) {
    (void)dl;
    mw_dl_ctx_t *dctx = (mw_dl_ctx_t *)user_data;
    mw_linux_app_t *app = dctx->app;
    if (!dctx->failed && dctx->has_dest && dctx->temp_path[0]) {
        struct stat st;
        if (stat(dctx->temp_path, &st) == 0) {
            (void)chmod(dctx->temp_path, 0644);
            if (rename(dctx->temp_path, dctx->dest) != 0) {
                int saved = errno;
                unlink(dctx->temp_path);
                show_warning(app, app_texts(app)->download_failed, strerror(saved));
            }
        } else {
            unlink(dctx->temp_path);
        }
        dctx->temp_path[0] = '\0';
    } else if (dctx->temp_path[0]) {
        unlink(dctx->temp_path);
        dctx->temp_path[0] = '\0';
    }
}

static void on_download_started(gpointer ctx, gpointer dl, gpointer user_data) {
    (void)ctx;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    mw_dl_ctx_t *dctx = (mw_dl_ctx_t *)calloc(1, sizeof(*dctx));
    if (!dctx) {
        g_gtk.webkit_download_cancel(dl);
        return;
    }
    dctx->app = app;
    g_gtk.g_signal_connect_data(dl, "decide-destination", (GCallback)on_download_decide_dest, dctx, NULL, 0);
    g_gtk.g_signal_connect_data(dl, "failed", (GCallback)on_download_failed, dctx, NULL, 0);
    g_gtk.g_signal_connect_data(dl, "finished", (GCallback)on_download_finished, dctx, free_dl_ctx, 0);
}

static const char *ctx_label_for_action(gint action, const mw_texts_t *t, bool *is_edit, bool *is_copy) {
    *is_edit = false;
    *is_copy = false;
    switch (action) {
        case MW_WEBKIT_CTX_COPY:                *is_edit = true; *is_copy = true; return t->ctx_copy;
        case MW_WEBKIT_CTX_CUT:                 *is_edit = true; return t->ctx_cut;
        case MW_WEBKIT_CTX_PASTE:               *is_edit = true; return t->ctx_paste;
        case MW_WEBKIT_CTX_PASTE_AS_PLAIN_TEXT: *is_edit = true; return t->ctx_paste_match;
        case MW_WEBKIT_CTX_DELETE:              *is_edit = true; return t->ctx_delete;
        case MW_WEBKIT_CTX_SELECT_ALL:          *is_edit = true; return t->ctx_select_all;
        case MW_WEBKIT_CTX_SPELLING_GUESS:      *is_edit = true; return NULL;
        case MW_WEBKIT_CTX_INSERT_EMOJI:        *is_edit = true; return t->ctx_emoji;
        default: return NULL;
    }
}

static gboolean on_context_menu(gpointer web_view, gpointer menu, gpointer event,
                                gpointer hit_test, gpointer user_data) {
    (void)web_view; (void)event;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!menu || !hit_test) return 1;

    gboolean editable = g_gtk.webkit_hit_test_result_context_is_editable(hit_test);
    gboolean selection = g_gtk.webkit_hit_test_result_context_is_selection(hit_test);
    const mw_texts_t *t = app_texts(app);

    GList *orig = g_gtk.g_list_copy(g_gtk.webkit_context_menu_get_items(menu));
    bool any_visible = false;
    gint pos = 0;

    for (GList *l = orig; l != NULL; l = l->next) {
        gpointer item = l->data;
        if (g_gtk.webkit_context_menu_item_is_separator(item)) {
            pos++;
            continue;
        }
        gint action = g_gtk.webkit_context_menu_item_get_stock_action(item);
        bool is_edit = false, is_copy = false;
        const char *label = ctx_label_for_action(action, t, &is_edit, &is_copy);
        bool keep = editable ? is_edit : (selection && is_copy);
        if (keep) {
            any_visible = true;
            if (label && label[0]) {
                gpointer localized = g_gtk.webkit_context_menu_item_new_from_stock_action_with_label(action, label);
                if (localized) {
                    g_gtk.webkit_context_menu_remove(menu, item);
                    g_gtk.webkit_context_menu_insert(menu, localized, pos);
                }
            }
            pos++;
        } else {
            g_gtk.webkit_context_menu_remove(menu, item);
        }
    }
    g_gtk.g_list_free(orig);

    if (!any_visible) {
        g_gtk.webkit_context_menu_remove_all(menu);
        return 1; /* suppress empty context menu */
    }
    return 0;
}

static void on_title_notify(gpointer web_view, gpointer pspec, gpointer user_data) {
    (void)pspec;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (!app->window) return;
    const gchar *raw = g_gtk.webkit_web_view_get_title(web_view);
    char title[512];
    mw_window_title(raw ? raw : "", title, sizeof(title));
    g_gtk.gtk_window_set_title(app->window, title);
}

static void on_web_process_terminated(gpointer web_view, gint reason, gpointer user_data) {
    (void)web_view; (void)reason;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (app->sidecar) {
        mw_phase_t p = mw_sidecar_phase(app->sidecar);
        show_phase(app, &p);
    }
}

static gboolean on_window_delete(gpointer widget, gpointer event, gpointer user_data) {
    (void)widget; (void)event;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (app->leaving) return 0;
    request_quit(app);
    return 1;
}

static gboolean on_window_state(gpointer widget, mw_gdk_window_state_ev_t *ev, gpointer user_data) {
    (void)widget;
    mw_linux_app_t *app = (mw_linux_app_t *)user_data;
    if (ev) {
        app->is_fullscreen = (ev->new_window_state & MW_GDK_WINDOW_STATE_FULLSCREEN) != 0;
    }
    return 0;
}

/* ---- Work area & startup ---- */

static void get_work_area(int *out_w, int *out_h) {
    *out_w = 0;
    *out_h = 0;
    gpointer d = g_gtk.gdk_display_get_default();
    if (!d) return;
    gpointer mon = g_gtk.gdk_display_get_primary_monitor(d);
    if (!mon) mon = g_gtk.gdk_display_get_monitor(d, 0);
    if (!mon) return;
    GdkRectangle area;
    memset(&area, 0, sizeof(area));
    g_gtk.gdk_monitor_get_workarea(mon, &area);
    *out_w = area.width;
    *out_h = area.height;
}

static void start_after_data_ready(mw_linux_app_t *app) {
    g_gtk.g_unix_signal_add(SIGTERM, on_unix_terminate, app);
    g_gtk.g_unix_signal_add(SIGINT, on_unix_terminate, app);

    g_gtk.g_type_class_ref(g_gtk.gtk_widget_get_type());
    setup_size_file_choosers();
    setup_watch_drops(app);

    /* Async portal file chooser probe */
    const char *use_portal = getenv("GTK_USE_PORTAL");
    if (!use_portal || !use_portal[0]) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_t th;
        (void)pthread_create(&th, &attr, portal_file_chooser_probe_thread, NULL);
        pthread_attr_destroy(&attr);
    }

    init_portal_theme_watch(app);
    apply_theme(app, app->theme);

    if (app->inst) {
        mw_instance_listen(app->inst, cb_instance_cmd, app);
    }

    /* User content manager + Linux preload script */
    gpointer ucm = g_gtk.webkit_user_content_manager_new();
    char *preload = mw_build_preload_script_linux(app->open_print);
    if (preload) {
        gpointer script = g_gtk.webkit_user_script_new(preload,
                                                       MW_WEBKIT_USER_CONTENT_INJECT_ALL_FRAMES,
                                                       MW_WEBKIT_USER_SCRIPT_INJECT_AT_DOCUMENT_START,
                                                       NULL, NULL);
        free(preload);
        if (script) {
            g_gtk.webkit_user_content_manager_add_script(ucm, script);
            g_gtk.webkit_user_script_unref(script);
        }
    }
    g_gtk.webkit_user_content_manager_register_script_message_handler(ucm, "markitaiWeb");
    g_gtk.g_signal_connect_data(ucm, "script-message-received::markitaiWeb",
                                (GCallback)on_script_message, app, NULL, 0);

    /* WebKitWebView */
    app->web_view = g_gtk.g_object_new(g_gtk.webkit_web_view_get_type(),
                                       "web-context", app->web_ctx,
                                       "user-content-manager", ucm,
                                       (const char *)NULL);
    g_gtk.g_object_unref(ucm);

    gpointer settings = g_gtk.webkit_web_view_get_settings(app->web_view);
    if (settings) {
        g_gtk.webkit_settings_set_javascript_can_open_windows_automatically(settings, 1);
#ifdef MARKITAI_E2E
        g_gtk.webkit_settings_set_enable_developer_extras(settings, 1);
#endif
    }
    set_webview_bg_for_theme(app);

    g_gtk.g_signal_connect_data(app->web_view, "notify::title", (GCallback)on_title_notify, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->web_view, "decide-policy", (GCallback)on_decide_policy, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->web_view, "create", (GCallback)on_create_webview, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->web_view, "permission-request", (GCallback)on_permission_request, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->web_view, "context-menu", (GCallback)on_context_menu, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->web_view, "web-process-terminated", (GCallback)on_web_process_terminated, app, NULL, 0);

    /* GtkWindow */
    int area_w = 0, area_h = 0;
    get_work_area(&area_w, &area_h);
    int w = MW_START_WIDTH, h = MW_START_HEIGHT;
    mw_fit_size(MW_START_WIDTH, MW_START_HEIGHT, area_w, area_h, &w, &h);

    app->window = g_gtk.gtk_window_new(MW_GTK_WINDOW_TOPLEVEL);
    g_gtk.gtk_window_set_title(app->window, "Markitai");
    g_gtk.gtk_window_set_wmclass(app->window, app->cfg.app_id, app->cfg.app_id);
    g_gtk.gtk_window_set_default_size(app->window, w, h);

    GdkGeometry min_geom;
    memset(&min_geom, 0, sizeof(min_geom));
    min_geom.min_width = MW_MIN_WIDTH;
    min_geom.min_height = MW_MIN_HEIGHT;
    g_gtk.gtk_window_set_geometry_hints(app->window, NULL, &min_geom, MW_GDK_HINT_MIN_SIZE);

    if (app->cfg.icon_path[0]) {
        struct stat st;
        if (stat(app->cfg.icon_path, &st) == 0) {
            GError *err = NULL;
            g_gtk.gtk_window_set_icon_from_file(app->window, app->cfg.icon_path, &err);
            if (err) g_gtk.g_error_free(err);
        }
    }

    g_gtk.g_signal_connect_data(app->window, "delete-event", (GCallback)on_window_delete, app, NULL, 0);
    g_gtk.g_signal_connect_data(app->window, "window-state-event", (GCallback)on_window_state, app, NULL, 0);

    g_gtk.gtk_container_add(app->window, app->web_view);
    g_gtk.gtk_widget_show_all(app->window);

    /* Start sidecar supervisor */
    char log_path[1100], env_cache[1100];
    snprintf(log_path, sizeof(log_path), "%s/serve.log", app->cfg.logs_dir);
    snprintf(env_cache, sizeof(env_cache), "%s/env-cache.json", app->cfg.user_data_dir);

    mw_env_t base_env;
    mw_env_snapshot(&base_env);

    mw_sidecar_cfg_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.program = app->cfg.program_path;
    scfg.log_path = log_path;
    scfg.env_cache_path = env_cache;
    scfg.base_env = &base_env;
    scfg.memory = &app->memory;
    scfg.texts_fn = cb_sidecar_texts;
    scfg.texts_ctx = app;
    scfg.show_fn = cb_sidecar_show;
    scfg.show_ctx = app;
    app->sidecar = mw_sidecar_new(&scfg);
    mw_env_free(&base_env);
    mw_sidecar_start(app->sidecar);

#ifdef MARKITAI_E2E
    const char *sock_env = getenv("MYGO_AUTOMATION");
    if (sock_env && sock_env[0]) {
        app->e2e = mw_linux_e2e_start(sock_env, app);
    }
#endif
}

#ifdef MARKITAI_E2E
static void rm_rf_inside_e2e(const char *e2e_dir, const char *path) {
    if (!e2e_dir || !e2e_dir[0] || !path || !path[0]) return;
    size_t elen = strlen(e2e_dir);
    if (strncmp(path, e2e_dir, elen) != 0 || path[elen] != '/') return;
    DIR *d = opendir(path);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
        char child[1400];
        snprintf(child, sizeof(child), "%.1024s/%.300s", path, ent->d_name);
        struct stat st;
        if (lstat(child, &st) == 0 && S_ISDIR(st.st_mode)) {
            rm_rf_inside_e2e(e2e_dir, child);
            rmdir(child);
        } else {
            unlink(child);
        }
    }
    closedir(d);
}
#endif

int mw_linux_run(const mw_linux_config_t *cfg, mw_instance_t *inst) {
    signal(SIGPIPE, SIG_IGN);

    char err[256];
    if (!mw_gtk_load(err, sizeof(err))) {
        fprintf(stderr, "markitai: %s\n", err);
        if (inst) mw_instance_release(inst);
        return 1;
    }

    mw_linux_app_t *app = (mw_linux_app_t *)calloc(1, sizeof(*app));
    if (!app) {
        if (inst) mw_instance_release(inst);
        return 1;
    }
    app->cfg = *cfg;
    app->inst = inst;
    g_app = app;

    char tok[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(tok)) {
        fprintf(stderr, "markitai: failed to generate random token\n");
        if (inst) mw_instance_release(inst);
        free(app);
        return 1;
    }
    snprintf(app->open_print, sizeof(app->open_print), "%s%s", MW_OPEN_PRINT_PREFIX, tok);

    /* Load persisted theme + locale BEFORE GTK starts */
    char mem_path[1100];
    snprintf(mem_path, sizeof(mem_path), "%s/web.json", app->cfg.user_data_dir);
    mw_memory_open(&app->memory, mem_path);
    app->theme = mw_memory_get(&app->memory).theme;

    if (!read_persisted_locale(app->cfg.user_data_dir, app->active_locale, sizeof(app->active_locale))) {
        detect_system_locale(app->active_locale, sizeof(app->active_locale));
    }
    app->page_lang = mw_workbench_lang(app->active_locale);
    atomic_init(&app->chose_lang, 0);
    atomic_init(&app->active_lang, (int)app->page_lang);
    atomic_init(&app->asking, false);
    atomic_init(&app->ending, false);
    mw_reports_init(&app->reports);

    /* Prepare toolkit environment (restored for serve and external apps via mw_app_env). */
    mw_app_env_note("WEBKIT_DISABLE_DMABUF_RENDERER");
    mw_app_env_set("LANGUAGE", mw_toolkit_language(app->active_locale));
    name_to_portal(app->cfg.app_id);
    const char *use_portal = getenv("GTK_USE_PORTAL");
    if (!use_portal || !use_portal[0]) {
        mw_app_env_note("GTK_USE_PORTAL");
    }

    g_gtk.g_set_prgname(app->cfg.app_id);
    g_gtk.g_set_application_name(app->cfg.app_name);

    int gtk_argc = 0;
    char **gtk_argv = NULL;
    if (!g_gtk.gtk_init_check(&gtk_argc, &gtk_argv)) {
        fprintf(stderr, "markitai: cannot open display (GTK init failed)\n");
        mw_memory_destroy(&app->memory);
        if (app->inst) mw_instance_release(app->inst);
        free(app);
        return 1;
    }

    /* Resolve XDG downloads folder when not overridden by E2E */
    if (!app->cfg.is_e2e) {
        const gchar *dl = g_gtk.g_get_user_special_dir(MW_G_USER_DIRECTORY_DOWNLOAD);
        if (dl && dl[0]) {
            snprintf(app->cfg.downloads_dir, sizeof(app->cfg.downloads_dir), "%s", dl);
        }
    }

    /* WebKitWebsiteDataManager + WebKitWebContext */
#ifdef MARKITAI_E2E
    if (app->cfg.is_e2e) {
        rm_rf_inside_e2e(app->cfg.e2e_dir, app->cfg.web_data_dir);
        rm_rf_inside_e2e(app->cfg.e2e_dir, app->cfg.cache_dir);
    }
#endif
    (void)mw_mkdir_p(app->cfg.web_data_dir, 0700);
    (void)mw_mkdir_p(app->cfg.cache_dir, 0700);
    app->data_mgr = g_gtk.webkit_website_data_manager_new(
        "base-data-directory", app->cfg.web_data_dir,
        "base-cache-directory", app->cfg.cache_dir,
        (const char *)NULL);
    app->web_ctx = g_gtk.webkit_web_context_new_with_website_data_manager(app->data_mgr);
    apply_webkit_languages(app, app->active_locale);
    g_gtk.g_signal_connect_data(app->web_ctx, "download-started", (GCallback)on_download_started, app, NULL, 0);

    start_after_data_ready(app);

    g_gtk.gtk_main();

    /* Cleanup */
#ifdef MARKITAI_E2E
    if (app->e2e) {
        mw_linux_e2e_stop(app->e2e);
        app->e2e = NULL;
    }
#endif
    if (app->grace_tag) g_gtk.g_source_remove(app->grace_tag);
    if (app->drop_timeout_tag) g_gtk.g_source_remove(app->drop_timeout_tag);
    path_list_free(&app->drop_paths);
    path_list_free(&app->drop_answer);
    if (app->dbus_conn) {
        if (app->portal_theme_sub) {
            g_gtk.g_dbus_connection_signal_unsubscribe(app->dbus_conn, app->portal_theme_sub);
        }
        g_gtk.g_object_unref(app->dbus_conn);
    }
    if (app->window) {
        g_gtk.gtk_widget_destroy(app->window);
        app->window = NULL;
        app->web_view = NULL;
    }
    if (app->web_ctx) g_gtk.g_object_unref(app->web_ctx);
    if (app->data_mgr) g_gtk.g_object_unref(app->data_mgr);

    if (app->quit_waiter_started) {
        if (app->sidecar) {
            mw_phase_t p = mw_sidecar_phase(app->sidecar);
            if (p.kind != MW_PHASE_STOPPED) {
                mw_sidecar_stop(app->sidecar, MW_STOP_NOW);
            }
        }
        pthread_join(app->quit_waiter_thread, NULL);
        app->quit_waiter_started = false;
    }
    if (app->sidecar) {
        mw_sidecar_destroy(app->sidecar);
        app->sidecar = NULL;
    }
    mw_memory_destroy(&app->memory);
    if (app->inst) {
        mw_instance_release(app->inst);
        app->inst = NULL;
    }
    g_app = NULL;
    free(app);
    return 0;
}

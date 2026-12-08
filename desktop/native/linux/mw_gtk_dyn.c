#define _GNU_SOURCE
#include "mw_gtk_dyn.h"

#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

mw_gtk_api_t g_gtk;

static bool load_sym(void *lib, const char *name, void *dst, bool required, char *err_buf, size_t err_cap) {
    void *sym = dlsym(lib, name);
    if (!sym) {
        if (required && err_buf && err_cap > 0) {
            snprintf(err_buf, err_cap, "missing symbol %s", name);
        }
        return !required;
    }
    memcpy(dst, &sym, sizeof(sym));
    return true;
}

#define REQ(lib, field) do { if (!load_sym((lib), #field, &g_gtk.field, true, err_buf, err_cap)) return false; } while (0)
#define OPT(lib, field) do { (void)load_sym((lib), #field, &g_gtk.field, false, err_buf, err_cap); } while (0)

bool mw_gtk_load(char *err_buf, size_t err_cap) {
    if (g_gtk.loaded) return true;
    memset(&g_gtk, 0, sizeof(g_gtk));

    void *glib = dlopen("libglib-2.0.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!glib) {
        if (err_buf) snprintf(err_buf, err_cap, "dlopen libglib-2.0.so.0: %s", dlerror());
        return false;
    }
    void *gobj = dlopen("libgobject-2.0.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!gobj) {
        if (err_buf) snprintf(err_buf, err_cap, "dlopen libgobject-2.0.so.0: %s", dlerror());
        return false;
    }
    void *gio = dlopen("libgio-2.0.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!gio) {
        if (err_buf) snprintf(err_buf, err_cap, "dlopen libgio-2.0.so.0: %s", dlerror());
        return false;
    }
    void *gdk = dlopen("libgdk-3.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!gdk) {
        if (err_buf) snprintf(err_buf, err_cap, "dlopen libgdk-3.so.0: %s", dlerror());
        return false;
    }
    void *gtk = dlopen("libgtk-3.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (!gtk) {
        if (err_buf) snprintf(err_buf, err_cap, "dlopen libgtk-3.so.0: %s", dlerror());
        return false;
    }

    void *wk = dlopen("libwebkit2gtk-4.1.so.0", RTLD_NOW | RTLD_GLOBAL);
    if (wk) {
        g_gtk.is_webkit_41 = true;
    } else {
        wk = dlopen("libwebkit2gtk-4.0.so.37", RTLD_NOW | RTLD_GLOBAL);
        if (!wk) {
            if (err_buf) snprintf(err_buf, err_cap, "dlopen libwebkit2gtk-4.1.so.0 / 4.0: %s", dlerror());
            return false;
        }
    }

    void *jsc = g_gtk.is_webkit_41
        ? dlopen("libjavascriptcoregtk-4.1.so.0", RTLD_NOW | RTLD_GLOBAL)
        : dlopen("libjavascriptcoregtk-4.0.so.18", RTLD_NOW | RTLD_GLOBAL);
    if (!jsc) {
        jsc = RTLD_DEFAULT;
    }

    void *cairo = dlopen("libcairo.so.2", RTLD_NOW | RTLD_GLOBAL);

    /* GLib */
    REQ(glib, g_free);
    REQ(glib, g_error_free);
    REQ(glib, g_strfreev);
    REQ(glib, g_set_prgname);
    REQ(glib, g_set_application_name);
    REQ(glib, g_get_user_special_dir);
    REQ(glib, g_filename_from_uri);
    REQ(glib, g_base64_encode);
    REQ(glib, g_idle_add);
    REQ(glib, g_timeout_add);
    REQ(glib, g_source_remove);
    REQ(glib, g_unix_signal_add);
    REQ(glib, g_list_copy);
    REQ(glib, g_list_free);
    REQ(glib, g_variant_new_string);
    REQ(glib, g_variant_new_tuple);
    REQ(glib, g_variant_new_array);
    REQ(glib, g_variant_type_new);
    REQ(glib, g_variant_type_free);
    REQ(glib, g_variant_unref);
    REQ(glib, g_variant_get_child_value);
    REQ(glib, g_variant_get_variant);
    REQ(glib, g_variant_get_string);
    REQ(glib, g_variant_get_uint32);
    REQ(glib, g_variant_is_of_type);

    /* GObject */
    REQ(gobj, g_object_new);
    REQ(gobj, g_object_set);
    REQ(gobj, g_object_ref);
    REQ(gobj, g_object_unref);
    REQ(gobj, g_object_get_data);
    REQ(gobj, g_object_set_data);
    REQ(gobj, g_type_class_ref);
    REQ(gobj, g_type_check_instance_is_a);
    REQ(gobj, g_signal_lookup);
    REQ(gobj, g_signal_add_emission_hook);
    REQ(gobj, g_signal_connect_data);
    REQ(gobj, g_value_get_object);
    REQ(gobj, g_value_get_boxed);

    /* GIO */
    REQ(gio, g_bus_get_sync);
    REQ(gio, g_dbus_connection_call_sync);
    REQ(gio, g_dbus_connection_signal_subscribe);
    REQ(gio, g_dbus_connection_signal_unsubscribe);
    REQ(gio, g_app_launch_context_new);
    REQ(gio, g_app_launch_context_setenv);
    REQ(gio, g_app_launch_context_unsetenv);
    REQ(gio, g_app_info_launch_default_for_uri);
    REQ(gio, g_file_new_for_path);
    REQ(gio, g_file_get_uri);

    /* GDK */
    REQ(gdk, gdk_display_get_default);
    REQ(gdk, gdk_display_get_primary_monitor);
    REQ(gdk, gdk_display_get_monitor);
    REQ(gdk, gdk_display_get_monitor_at_window);
    REQ(gdk, gdk_monitor_get_workarea);

    /* GTK3 */
    REQ(gtk, gtk_init_check);
    REQ(gtk, gtk_main);
    REQ(gtk, gtk_main_quit);
    REQ(gtk, gtk_settings_get_default);
    REQ(gtk, gtk_widget_get_type);
    REQ(gtk, gtk_container_get_type);
    REQ(gtk, gtk_entry_get_type);
    REQ(gtk, gtk_file_chooser_dialog_get_type);
    REQ(gtk, gtk_message_dialog_get_type);
    REQ(gtk, gtk_window_new);
    REQ(gtk, gtk_window_set_title);
    REQ(gtk, gtk_window_get_title);
    REQ(gtk, gtk_window_set_wmclass);
    REQ(gtk, gtk_window_set_default_size);
    REQ(gtk, gtk_window_get_size);
    REQ(gtk, gtk_window_set_geometry_hints);
    REQ(gtk, gtk_window_set_icon_from_file);
    REQ(gtk, gtk_window_fullscreen);
    REQ(gtk, gtk_window_unfullscreen);
    REQ(gtk, gtk_window_deiconify);
    REQ(gtk, gtk_window_present);
    REQ(gtk, gtk_window_get_transient_for);
    REQ(gtk, gtk_window_list_toplevels);
    REQ(gtk, gtk_container_add);
    REQ(gtk, gtk_container_forall);
    REQ(gtk, gtk_widget_show_all);
    REQ(gtk, gtk_widget_destroy);
    REQ(gtk, gtk_widget_get_window);
    REQ(gtk, gtk_widget_get_preferred_width);
    REQ(gtk, gtk_entry_get_width_chars);
    REQ(gtk, gtk_entry_set_width_chars);
    REQ(gtk, gtk_selection_data_get_uris);
    REQ(gtk, gtk_message_dialog_new);
    REQ(gtk, gtk_message_dialog_format_secondary_text);
    REQ(gtk, gtk_dialog_add_button);
    REQ(gtk, gtk_dialog_set_default_response);
    REQ(gtk, gtk_dialog_run);
    REQ(gtk, gtk_dialog_response);
    REQ(gtk, gtk_file_chooser_native_new);
    REQ(gtk, gtk_native_dialog_run);
    REQ(gtk, gtk_native_dialog_destroy);
    REQ(gtk, gtk_file_chooser_set_current_folder);
    REQ(gtk, gtk_file_chooser_set_current_name);
    REQ(gtk, gtk_file_chooser_set_do_overwrite_confirmation);
    REQ(gtk, gtk_file_chooser_set_create_folders);
    REQ(gtk, gtk_file_chooser_get_filename);
    REQ(gtk, gtk_file_chooser_add_filter);
    REQ(gtk, gtk_file_filter_new);
    REQ(gtk, gtk_file_filter_set_name);
    REQ(gtk, gtk_file_filter_add_pattern);
    REQ(gtk, gtk_print_settings_new);
    REQ(gtk, gtk_print_settings_set);
    REQ(gtk, gtk_page_setup_new);
    REQ(gtk, gtk_paper_size_new);
    REQ(gtk, gtk_paper_size_free);
    REQ(gtk, gtk_page_setup_set_paper_size);
    REQ(gtk, gtk_page_setup_set_top_margin);
    REQ(gtk, gtk_page_setup_set_bottom_margin);
    REQ(gtk, gtk_page_setup_set_left_margin);
    REQ(gtk, gtk_page_setup_set_right_margin);

    if (cairo) {
        OPT(cairo, cairo_surface_write_to_png_stream);
        OPT(cairo, cairo_surface_destroy);
    }

    /* WebKitGTK */
    REQ(wk, webkit_web_view_get_type);
    REQ(wk, webkit_website_data_manager_new);
    REQ(wk, webkit_website_data_manager_clear);
    REQ(wk, webkit_website_data_manager_clear_finish);
    REQ(wk, webkit_web_context_new_with_website_data_manager);
    REQ(wk, webkit_web_context_set_preferred_languages);
    REQ(wk, webkit_user_content_manager_new);
    REQ(wk, webkit_user_content_manager_add_script);
    REQ(wk, webkit_user_content_manager_register_script_message_handler);
    REQ(wk, webkit_user_script_new);
    REQ(wk, webkit_user_script_unref);
    REQ(wk, webkit_web_view_load_uri);
    REQ(wk, webkit_web_view_load_html);
    REQ(wk, webkit_web_view_get_uri);
    REQ(wk, webkit_web_view_get_title);
    REQ(wk, webkit_web_view_set_zoom_level);
    REQ(wk, webkit_web_view_get_zoom_level);
    REQ(wk, webkit_web_view_set_background_color);
    REQ(wk, webkit_web_view_get_settings);
    REQ(wk, webkit_settings_set_enable_developer_extras);
    REQ(wk, webkit_settings_set_javascript_can_open_windows_automatically);
    REQ(wk, webkit_settings_set_print_backgrounds);
    REQ(wk, webkit_settings_get_print_backgrounds);
    REQ(wk, webkit_navigation_policy_decision_get_navigation_action);
    REQ(wk, webkit_navigation_action_get_request);
    REQ(wk, webkit_navigation_action_get_navigation_type);
    REQ(wk, webkit_navigation_action_is_user_gesture);
    REQ(wk, webkit_uri_request_get_uri);
    REQ(wk, webkit_policy_decision_use);
    REQ(wk, webkit_policy_decision_ignore);
    REQ(wk, webkit_policy_decision_download);
    REQ(wk, webkit_response_policy_decision_is_mime_type_supported);
    REQ(wk, webkit_response_policy_decision_get_response);
    REQ(wk, webkit_uri_response_get_http_headers);
    REQ(wk, webkit_download_set_destination);
    OPT(wk, webkit_download_set_allow_overwrite);
    REQ(wk, webkit_download_cancel);
    REQ(wk, webkit_permission_request_deny);
    REQ(wk, webkit_file_chooser_request_select_files);
    REQ(wk, webkit_print_operation_new);
    REQ(wk, webkit_print_operation_set_print_settings);
    REQ(wk, webkit_print_operation_set_page_setup);
    REQ(wk, webkit_print_operation_print);
    REQ(wk, webkit_hit_test_result_context_is_editable);
    REQ(wk, webkit_hit_test_result_context_is_selection);
    REQ(wk, webkit_context_menu_get_items);
    REQ(wk, webkit_context_menu_item_get_stock_action);
    REQ(wk, webkit_context_menu_item_is_separator);
    REQ(wk, webkit_context_menu_remove);
    REQ(wk, webkit_context_menu_remove_all);
    REQ(wk, webkit_context_menu_insert);
    REQ(wk, webkit_context_menu_item_new_from_stock_action_with_label);
    REQ(wk, webkit_javascript_result_get_js_value);
    REQ(wk, webkit_javascript_result_unref);
    REQ(wk, webkit_web_view_get_snapshot);
    REQ(wk, webkit_web_view_get_snapshot_finish);

    OPT(wk, webkit_web_view_call_async_javascript_function);
    OPT(wk, webkit_web_view_call_async_javascript_function_finish);
    OPT(wk, webkit_web_view_run_javascript);
    OPT(wk, webkit_web_view_run_javascript_finish);
    if (!g_gtk.webkit_web_view_call_async_javascript_function && !g_gtk.webkit_web_view_run_javascript) {
        if (err_buf) snprintf(err_buf, err_cap, "missing WebKit JS evaluation symbols");
        return false;
    }

    /* JSC */
    REQ(jsc, jsc_value_to_string);
    REQ(jsc, jsc_value_to_json);
    REQ(jsc, jsc_value_is_null);
    REQ(jsc, jsc_value_is_undefined);

    /* libsoup */
    OPT(RTLD_DEFAULT, soup_message_headers_get_one);

    g_gtk.loaded = true;
    return true;
}

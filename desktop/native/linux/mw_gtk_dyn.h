#ifndef MW_GTK_DYN_H
#define MW_GTK_DYN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Minimal ABI-exact GLib / GObject / GIO / GDK / GTK3 / Cairo / WebKitGTK / JSC types.
 * Zero compile-time -dev header dependencies; all libraries are loaded via dlopen().
 */

typedef int gboolean;
typedef int gint;
typedef unsigned int guint;
typedef int32_t gint32;
typedef uint32_t guint32;
typedef int64_t gint64;
typedef uint64_t guint64;
typedef size_t gsize;
typedef ssize_t gssize;
typedef double gdouble;
typedef char gchar;
typedef void *gpointer;
typedef uintptr_t GType;
typedef uint32_t GQuark;
typedef int64_t GTimeSpan;

typedef struct {
    GQuark domain;
    gint code;
    gchar *message;
} GError;

typedef struct _GList GList;
struct _GList {
    gpointer data;
    GList *next;
    GList *prev;
};

typedef struct {
    gdouble red;
    gdouble green;
    gdouble blue;
    gdouble alpha;
} GdkRGBA;

typedef struct {
    gint x;
    gint y;
    gint width;
    gint height;
} GdkRectangle;

typedef struct {
    gint min_width;
    gint min_height;
    gint max_width;
    gint max_height;
    gint base_width;
    gint base_height;
    gint width_inc;
    gint height_inc;
    gdouble min_aspect;
    gdouble max_aspect;
    gint win_gravity;
} GdkGeometry;

typedef struct {
    GType g_type;
    union {
        int64_t v_int64;
        uint64_t v_uint64;
        double v_double;
        void *v_pointer;
    } data[2];
} GValue;

typedef gboolean (*GSourceFunc)(gpointer user_data);
typedef void (*GDestroyNotify)(gpointer data);
typedef void (*GCallback)(void);
typedef void (*GtkCallback)(gpointer widget, gpointer data);
typedef void (*GAsyncReadyCallback)(gpointer source_object, gpointer res, gpointer user_data);
typedef gboolean (*GSignalEmissionHook)(gpointer ihint, guint n_param_values, const GValue *param_values, gpointer data);
typedef int (*cairo_write_func_t)(void *closure, const unsigned char *data, unsigned int length);

/* GLib / GIO constants */
#define MW_G_BUS_TYPE_SESSION 2
#define MW_G_USER_DIRECTORY_DOWNLOAD 2

/* GDK / GTK constants */
#define MW_GTK_WINDOW_TOPLEVEL 0
#define MW_GDK_HINT_MIN_SIZE (1 << 1)
#define MW_GDK_HINT_MAX_SIZE (1 << 2)
#define MW_GDK_WINDOW_STATE_FULLSCREEN (1 << 4)

#define MW_GTK_DIALOG_MODAL (1 << 0)
#define MW_GTK_DIALOG_DESTROY_WITH_PARENT (1 << 1)
#define MW_GTK_MESSAGE_WARNING 1
#define MW_GTK_BUTTONS_NONE 0
#define MW_GTK_BUTTONS_OK 1

#define MW_GTK_RESPONSE_ACCEPT -3
#define MW_GTK_RESPONSE_DELETE_EVENT -4
#define MW_GTK_RESPONSE_OK -5
#define MW_GTK_RESPONSE_CANCEL -6

#define MW_GTK_FILE_CHOOSER_ACTION_SAVE 1
#define MW_GTK_UNIT_MM 3

/* WebKitGTK constants (verified against WebKitGTK 4.1 & 4.0 headers) */
#define MW_WEBKIT_POLICY_DECISION_TYPE_NAVIGATION_ACTION 0
#define MW_WEBKIT_POLICY_DECISION_TYPE_NEW_WINDOW_ACTION 1
#define MW_WEBKIT_POLICY_DECISION_TYPE_RESPONSE 2

#define MW_WEBKIT_NAVIGATION_TYPE_LINK_CLICKED 0

#define MW_WEBKIT_USER_CONTENT_INJECT_ALL_FRAMES 0
#define MW_WEBKIT_USER_CONTENT_INJECT_TOP_FRAME 1
#define MW_WEBKIT_USER_SCRIPT_INJECT_AT_DOCUMENT_START 0

#define MW_WEBKIT_WEBSITE_DATA_ALL ((1U << 14) - 1U)

#define MW_WEBKIT_SNAPSHOT_REGION_VISIBLE 0
#define MW_WEBKIT_SNAPSHOT_OPTIONS_NONE 0

#define MW_WEBKIT_CTX_COPY 14
#define MW_WEBKIT_CTX_CUT 15
#define MW_WEBKIT_CTX_PASTE 16
#define MW_WEBKIT_CTX_DELETE 17
#define MW_WEBKIT_CTX_SELECT_ALL 18
#define MW_WEBKIT_CTX_SPELLING_GUESS 21
#define MW_WEBKIT_CTX_INSERT_EMOJI 44
#define MW_WEBKIT_CTX_PASTE_AS_PLAIN_TEXT 45

typedef struct {
    bool loaded;
    bool is_webkit_41;

    /* GLib */
    void (*g_free)(gpointer mem);
    void (*g_error_free)(GError *error);
    void (*g_strfreev)(gchar **str_array);
    void (*g_set_prgname)(const gchar *prgname);
    void (*g_set_application_name)(const gchar *app_name);
    const gchar *(*g_get_user_special_dir)(gint directory);
    gchar *(*g_filename_from_uri)(const gchar *uri, gchar **hostname, GError **error);
    gchar *(*g_base64_encode)(const unsigned char *data, gsize len);
    guint (*g_idle_add)(GSourceFunc function, gpointer data);
    guint (*g_timeout_add)(guint interval, GSourceFunc function, gpointer data);
    gboolean (*g_source_remove)(guint tag);
    guint (*g_unix_signal_add)(gint signum, GSourceFunc handler, gpointer user_data);
    GList *(*g_list_copy)(GList *list);
    void (*g_list_free)(GList *list);
    gpointer (*g_variant_new_string)(const gchar *string);
    gpointer (*g_variant_new_tuple)(gpointer *children, gsize n_children);
    gpointer (*g_variant_new_array)(gpointer child_type, gpointer *children, gsize n_children);
    gpointer (*g_variant_type_new)(const gchar *type_string);
    void (*g_variant_type_free)(gpointer type);
    void (*g_variant_unref)(gpointer value);
    gpointer (*g_variant_get_child_value)(gpointer value, gsize index);
    gpointer (*g_variant_get_variant)(gpointer value);
    const gchar *(*g_variant_get_string)(gpointer value, gsize *length);
    guint32 (*g_variant_get_uint32)(gpointer value);
    gboolean (*g_variant_is_of_type)(gpointer value, gpointer type);

    /* GObject */
    gpointer (*g_object_new)(GType object_type, const gchar *first_property_name, ...);
    void (*g_object_set)(gpointer object, const gchar *first_property_name, ...);
    gpointer (*g_object_ref)(gpointer object);
    void (*g_object_unref)(gpointer object);
    gpointer (*g_object_get_data)(gpointer object, const gchar *key);
    void (*g_object_set_data)(gpointer object, const gchar *key, gpointer data);
    gpointer (*g_type_class_ref)(GType type);
    gboolean (*g_type_check_instance_is_a)(gpointer instance, GType iface_type);
    guint (*g_signal_lookup)(const gchar *name, GType itype);
    unsigned long (*g_signal_add_emission_hook)(guint signal_id, GQuark detail, GSignalEmissionHook hook_func, gpointer hook_data, GDestroyNotify data_destroy);
    unsigned long (*g_signal_connect_data)(gpointer instance, const gchar *detailed_signal, GCallback c_handler, gpointer data, GDestroyNotify destroy_data, gint connect_flags);
    gpointer (*g_value_get_object)(const GValue *value);
    gpointer (*g_value_get_boxed)(const GValue *value);

    /* GIO */
    gpointer (*g_bus_get_sync)(gint bus_type, gpointer cancellable, GError **error);
    gpointer (*g_dbus_connection_call_sync)(gpointer conn, const gchar *bus_name, const gchar *object_path, const gchar *interface_name, const gchar *method_name, gpointer parameters, gpointer reply_type, gint flags, gint timeout_msec, gpointer cancellable, GError **error);
    guint (*g_dbus_connection_signal_subscribe)(gpointer conn, const gchar *sender, const gchar *interface_name, const gchar *member, const gchar *object_path, const gchar *arg0, gint flags, gpointer callback, gpointer user_data, GDestroyNotify user_data_free_func);
    void (*g_dbus_connection_signal_unsubscribe)(gpointer conn, guint subscription_id);
    gpointer (*g_app_launch_context_new)(void);
    void (*g_app_launch_context_setenv)(gpointer ctx, const gchar *variable, const gchar *value);
    void (*g_app_launch_context_unsetenv)(gpointer ctx, const gchar *variable);
    gboolean (*g_app_info_launch_default_for_uri)(const gchar *uri, gpointer launch_context, GError **error);
    gpointer (*g_file_new_for_path)(const gchar *path);
    gchar *(*g_file_get_uri)(gpointer file);

    /* GDK */
    gpointer (*gdk_display_get_default)(void);
    gpointer (*gdk_display_get_primary_monitor)(gpointer display);
    gpointer (*gdk_display_get_monitor)(gpointer display, gint monitor_num);
    gpointer (*gdk_display_get_monitor_at_window)(gpointer display, gpointer window);
    void (*gdk_monitor_get_workarea)(gpointer monitor, GdkRectangle *workarea);

    /* GTK3 */
    gboolean (*gtk_init_check)(int *argc, char ***argv);
    void (*gtk_main)(void);
    void (*gtk_main_quit)(void);
    gpointer (*gtk_settings_get_default)(void);
    GType (*gtk_widget_get_type)(void);
    GType (*gtk_container_get_type)(void);
    GType (*gtk_entry_get_type)(void);
    GType (*gtk_file_chooser_dialog_get_type)(void);
    GType (*gtk_message_dialog_get_type)(void);
    gpointer (*gtk_window_new)(gint type);
    void (*gtk_window_set_title)(gpointer window, const gchar *title);
    const gchar *(*gtk_window_get_title)(gpointer window);
    void (*gtk_window_set_wmclass)(gpointer window, const gchar *wmclass_name, const gchar *wmclass_class);
    void (*gtk_window_set_default_size)(gpointer window, gint width, gint height);
    void (*gtk_window_get_size)(gpointer window, gint *width, gint *height);
    void (*gtk_window_set_geometry_hints)(gpointer window, gpointer geometry_widget, GdkGeometry *geometry, gint geom_mask);
    gboolean (*gtk_window_set_icon_from_file)(gpointer window, const gchar *filename, GError **err);
    void (*gtk_window_fullscreen)(gpointer window);
    void (*gtk_window_unfullscreen)(gpointer window);
    void (*gtk_window_deiconify)(gpointer window);
    void (*gtk_window_present)(gpointer window);
    gpointer (*gtk_window_get_transient_for)(gpointer window);
    GList *(*gtk_window_list_toplevels)(void);
    void (*gtk_container_add)(gpointer container, gpointer widget);
    void (*gtk_container_forall)(gpointer container, GtkCallback callback, gpointer callback_data);
    void (*gtk_widget_show_all)(gpointer widget);
    void (*gtk_widget_destroy)(gpointer widget);
    gpointer (*gtk_widget_get_window)(gpointer widget);
    void (*gtk_widget_get_preferred_width)(gpointer widget, gint *minimum_width, gint *natural_width);
    gint (*gtk_entry_get_width_chars)(gpointer entry);
    void (*gtk_entry_set_width_chars)(gpointer entry, gint n_chars);
    gchar **(*gtk_selection_data_get_uris)(gpointer selection_data);
    gpointer (*gtk_message_dialog_new)(gpointer parent, gint flags, gint type, gint buttons, const gchar *message_format, ...);
    void (*gtk_message_dialog_format_secondary_text)(gpointer message_dialog, const gchar *message_format, ...);
    gpointer (*gtk_dialog_add_button)(gpointer dialog, const gchar *button_text, gint response_id);
    void (*gtk_dialog_set_default_response)(gpointer dialog, gint response_id);
    gint (*gtk_dialog_run)(gpointer dialog);
    void (*gtk_dialog_response)(gpointer dialog, gint response_id);
    gpointer (*gtk_file_chooser_native_new)(const gchar *title, gpointer parent, gint action, const gchar *accept_label, const gchar *cancel_label);
    gint (*gtk_native_dialog_run)(gpointer self);
    void (*gtk_native_dialog_destroy)(gpointer self);
    gboolean (*gtk_file_chooser_set_current_folder)(gpointer chooser, const gchar *filename);
    void (*gtk_file_chooser_set_current_name)(gpointer chooser, const gchar *name);
    void (*gtk_file_chooser_set_do_overwrite_confirmation)(gpointer chooser, gboolean do_overwrite);
    void (*gtk_file_chooser_set_create_folders)(gpointer chooser, gboolean create_folders);
    gchar *(*gtk_file_chooser_get_filename)(gpointer chooser);
    void (*gtk_file_chooser_add_filter)(gpointer chooser, gpointer filter);
    gpointer (*gtk_file_filter_new)(void);
    void (*gtk_file_filter_set_name)(gpointer filter, const gchar *name);
    void (*gtk_file_filter_add_pattern)(gpointer filter, const gchar *pattern);
    gpointer (*gtk_print_settings_new)(void);
    void (*gtk_print_settings_set)(gpointer settings, const gchar *key, const gchar *value);
    gpointer (*gtk_page_setup_new)(void);
    gpointer (*gtk_paper_size_new)(const gchar *name);
    void (*gtk_paper_size_free)(gpointer size);
    void (*gtk_page_setup_set_paper_size)(gpointer setup, gpointer size);
    void (*gtk_page_setup_set_top_margin)(gpointer setup, gdouble margin, gint unit);
    void (*gtk_page_setup_set_bottom_margin)(gpointer setup, gdouble margin, gint unit);
    void (*gtk_page_setup_set_left_margin)(gpointer setup, gdouble margin, gint unit);
    void (*gtk_page_setup_set_right_margin)(gpointer setup, gdouble margin, gint unit);

    /* Cairo (optional, for E2E PNG snapshot encoding) */
    int (*cairo_surface_write_to_png_stream)(gpointer surface, cairo_write_func_t write_func, void *closure);
    void (*cairo_surface_destroy)(gpointer surface);

    /* WebKitGTK 4.1 / 4.0 */
    GType (*webkit_web_view_get_type)(void);
    gpointer (*webkit_website_data_manager_new)(const gchar *first_option_name, ...);
    void (*webkit_website_data_manager_clear)(gpointer manager, guint types, GTimeSpan timespan, gpointer cancellable, GAsyncReadyCallback callback, gpointer user_data);
    gboolean (*webkit_website_data_manager_clear_finish)(gpointer manager, gpointer result, GError **error);
    gpointer (*webkit_web_context_new_with_website_data_manager)(gpointer manager);
    void (*webkit_web_context_set_preferred_languages)(gpointer context, const gchar *const *languages);
    gpointer (*webkit_user_content_manager_new)(void);
    void (*webkit_user_content_manager_add_script)(gpointer manager, gpointer script);
    gboolean (*webkit_user_content_manager_register_script_message_handler)(gpointer manager, const gchar *name);
    gpointer (*webkit_user_script_new)(const gchar *source, gint injected_frames, gint injection_time, const gchar *const *allow_list, const gchar *const *block_list);
    void (*webkit_user_script_unref)(gpointer script);
    void (*webkit_web_view_load_uri)(gpointer web_view, const gchar *uri);
    void (*webkit_web_view_load_html)(gpointer web_view, const gchar *content, const gchar *base_uri);
    const gchar *(*webkit_web_view_get_uri)(gpointer web_view);
    const gchar *(*webkit_web_view_get_title)(gpointer web_view);
    void (*webkit_web_view_set_zoom_level)(gpointer web_view, gdouble zoom_level);
    gdouble (*webkit_web_view_get_zoom_level)(gpointer web_view);
    void (*webkit_web_view_set_background_color)(gpointer web_view, const GdkRGBA *rgba);
    gpointer (*webkit_web_view_get_settings)(gpointer web_view);
    void (*webkit_settings_set_enable_developer_extras)(gpointer settings, gboolean enabled);
    void (*webkit_settings_set_javascript_can_open_windows_automatically)(gpointer settings, gboolean enabled);
    void (*webkit_settings_set_print_backgrounds)(gpointer settings, gboolean print_backgrounds);
    gboolean (*webkit_settings_get_print_backgrounds)(gpointer settings);
    gpointer (*webkit_navigation_policy_decision_get_navigation_action)(gpointer decision);
    gpointer (*webkit_navigation_action_get_request)(gpointer action);
    gint (*webkit_navigation_action_get_navigation_type)(gpointer action);
    gboolean (*webkit_navigation_action_is_user_gesture)(gpointer action);
    const gchar *(*webkit_uri_request_get_uri)(gpointer request);
    void (*webkit_policy_decision_use)(gpointer decision);
    void (*webkit_policy_decision_ignore)(gpointer decision);
    void (*webkit_policy_decision_download)(gpointer decision);
    gboolean (*webkit_response_policy_decision_is_mime_type_supported)(gpointer decision);
    gpointer (*webkit_response_policy_decision_get_response)(gpointer decision);
    gpointer (*webkit_uri_response_get_http_headers)(gpointer response);
    void (*webkit_download_set_destination)(gpointer download, const gchar *destination);
    void (*webkit_download_set_allow_overwrite)(gpointer download, gboolean allowed);
    void (*webkit_download_cancel)(gpointer download);
    void (*webkit_permission_request_deny)(gpointer request);
    void (*webkit_file_chooser_request_select_files)(gpointer request, const gchar *const *files);
    gpointer (*webkit_print_operation_new)(gpointer web_view);
    void (*webkit_print_operation_set_print_settings)(gpointer op, gpointer print_settings);
    void (*webkit_print_operation_set_page_setup)(gpointer op, gpointer page_setup);
    void (*webkit_print_operation_print)(gpointer op);
    gboolean (*webkit_hit_test_result_context_is_editable)(gpointer hit_test_result);
    gboolean (*webkit_hit_test_result_context_is_selection)(gpointer hit_test_result);
    GList *(*webkit_context_menu_get_items)(gpointer menu);
    gint (*webkit_context_menu_item_get_stock_action)(gpointer item);
    gboolean (*webkit_context_menu_item_is_separator)(gpointer item);
    void (*webkit_context_menu_remove)(gpointer menu, gpointer item);
    void (*webkit_context_menu_remove_all)(gpointer menu);
    void (*webkit_context_menu_insert)(gpointer menu, gpointer item, gint position);
    gpointer (*webkit_context_menu_item_new_from_stock_action_with_label)(gint action, const gchar *label);
    gpointer (*webkit_javascript_result_get_js_value)(gpointer js_result);
    void (*webkit_javascript_result_unref)(gpointer js_result);
    void (*webkit_web_view_get_snapshot)(gpointer web_view, gint region, gint options, gpointer cancellable, GAsyncReadyCallback callback, gpointer user_data);
    gpointer (*webkit_web_view_get_snapshot_finish)(gpointer web_view, gpointer result, GError **error);

    /* JS eval: prefer 2.40+ call_async_javascript_function; fallback to run_javascript */
    void (*webkit_web_view_call_async_javascript_function)(gpointer web_view, const char *body, gssize length, gpointer arguments, const char *world_name, const char *source_uri, gpointer cancellable, GAsyncReadyCallback callback, gpointer user_data);
    gpointer (*webkit_web_view_call_async_javascript_function_finish)(gpointer web_view, gpointer result, GError **error);
    void (*webkit_web_view_run_javascript)(gpointer web_view, const gchar *script, gpointer cancellable, GAsyncReadyCallback callback, gpointer user_data);
    gpointer (*webkit_web_view_run_javascript_finish)(gpointer web_view, gpointer result, GError **error);

    /* JSC */
    gchar *(*jsc_value_to_string)(gpointer value);
    gchar *(*jsc_value_to_json)(gpointer value, guint indent);
    gboolean (*jsc_value_is_null)(gpointer value);
    gboolean (*jsc_value_is_undefined)(gpointer value);

    /* libsoup (optional, resolved via RTLD_DEFAULT across soup 3.0 & 2.4) */
    const char *(*soup_message_headers_get_one)(gpointer hdrs, const char *name);
} mw_gtk_api_t;

extern mw_gtk_api_t g_gtk;

bool mw_gtk_load(char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* MW_GTK_DYN_H */

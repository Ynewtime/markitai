#ifndef MW_WINDOWS_H
#define MW_WINDOWS_H

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include "mw_core.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Custom messages posted to the main window on the UI thread. */
#define WM_MW_PHASE     (WM_APP + 1)
#define WM_MW_INST_CMD  (WM_APP + 2)
#define WM_MW_QUIT_DONE (WM_APP + 3)
#define WM_MW_ASK_QUIT  (WM_APP + 4)
#define WM_MW_E2E_TASK  (WM_APP + 5)

typedef struct {
    char app_id[128];
    char app_name[128];
    char user_data_dir[1024];  /* %APPDATA%\Markitai (or <e2e>/data) */
    char web_data_dir[1024];   /* %LOCALAPPDATA%\Markitai\WebView2 (or <e2e>/web-data) */
    char logs_dir[1024];       /* %APPDATA%\Markitai\logs (or <e2e>/logs) */
    char downloads_dir[1024];  /* FOLDERID_Downloads (or <e2e>/downloads) */
    char program_path[1024];   /* <exe_dir>\bin\markitai.exe */
    bool is_e2e;
    char e2e_dir[1024];
} mw_win_config_t;

typedef struct mw_win_app mw_win_app_t;

int mw_win_run(const mw_win_config_t *cfg, mw_instance_t *inst);

/* Base64 helpers shared between PDF export and E2E capture. */
char *mw_base64_encode(const unsigned char *data, size_t len);
unsigned char *mw_base64_decode(const char *src, size_t *out_len);

#ifdef MARKITAI_E2E
typedef struct mw_win_e2e mw_win_e2e_t;
typedef void (*mw_win_e2e_task_fn)(mw_win_app_t *app, void *ctx);

mw_win_e2e_t *mw_win_e2e_start(const char *socket_path, mw_win_app_t *app);
void mw_win_e2e_stop(mw_win_e2e_t *srv);

/* App hooks called on the Win32 main thread by E2E tasks. */
bool mw_win_app_post_e2e(mw_win_app_t *app, mw_win_e2e_task_fn fn, void *ctx);
bool mw_win_app_info(mw_win_app_t *app, char *title, size_t title_cap, char *url, size_t url_cap);
bool mw_win_app_devtools(mw_win_app_t *app, const char *method, const char *params_json,
                         void (*done)(bool ok, const char *result_json, const char *err, void *ctx),
                         void *ctx);
bool mw_win_app_capture_png(mw_win_app_t *app,
                            void (*done)(bool ok, const unsigned char *png, size_t len, const char *err, void *ctx),
                            void *ctx);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MW_WINDOWS_H */

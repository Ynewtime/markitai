#ifndef MW_LINUX_H
#define MW_LINUX_H

#include "mw_core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char app_id[128];
    char app_name[128];
    char user_data_dir[1024];
    char web_data_dir[1024];
    char cache_dir[1024];
    char logs_dir[1024];
    char downloads_dir[1024];
    char program_path[1024];
    char icon_path[1024];
    bool is_e2e;
    char e2e_dir[1024];
} mw_linux_config_t;

typedef struct mw_linux_app mw_linux_app_t;

int mw_linux_run(const mw_linux_config_t *cfg, mw_instance_t *inst);

/* Accessors used by the E2E automation server (main thread only). */
void *mw_linux_app_window(mw_linux_app_t *app);
void *mw_linux_app_webview(mw_linux_app_t *app);

#ifdef MARKITAI_E2E
typedef struct mw_linux_e2e mw_linux_e2e_t;
mw_linux_e2e_t *mw_linux_e2e_start(const char *socket_path, mw_linux_app_t *app);
void mw_linux_e2e_stop(mw_linux_e2e_t *srv);
#endif

#ifdef __cplusplus
}
#endif

#endif /* MW_LINUX_H */

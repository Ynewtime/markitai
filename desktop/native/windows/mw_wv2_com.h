#ifndef MW_WV2_COM_H
#define MW_WV2_COM_H

/* Minimal self-contained C COM vtable declarations for Microsoft Edge WebView2.
 * Vtable slot indices and IIDs come directly from WebView2.h (SDK 1.0.4191.47);
 * each versioned interface extends the previous one, so indices stay ABI-stable
 * across all newer Evergreen WebView2 Runtimes. Zero NuGet / WebView2Loader.dll
 * dependency: loads EmbeddedBrowserWebView.dll from the installed Runtime.
 */

#include <objbase.h>
#include <objidl.h>
#include <stdint.h>
#include <windows.h>

typedef struct {
    BYTE A;
    BYTE R;
    BYTE G;
    BYTE B;
} mw_wv2_color_t;

typedef int64_t mw_wv2_token_t;

/* Helper to call a COM method by vtable slot index. */
static inline void **mw_vtbl(void *obj) {
    return *(void ***)obj;
}

static inline ULONG mw_com_addref(void *obj) {
    if (!obj) return 0;
    typedef ULONG (STDMETHODCALLTYPE *fn_t)(void *);
    return ((fn_t)mw_vtbl(obj)[1])(obj);
}

static inline ULONG mw_com_release(void *obj) {
    if (!obj) return 0;
    typedef ULONG (STDMETHODCALLTYPE *fn_t)(void *);
    return ((fn_t)mw_vtbl(obj)[2])(obj);
}

static inline void *mw_com_qi(void *obj, const GUID *iid) {
    if (!obj) return NULL;
    typedef HRESULT (STDMETHODCALLTYPE *fn_t)(void *, REFIID, void **);
    void *out = NULL;
    if (SUCCEEDED(((fn_t)mw_vtbl(obj)[0])(obj, iid, &out))) {
        return out;
    }
    return NULL;
}

/* ---- WebView2 IIDs ---- */
static const GUID MW_IID_IUnknown =
    { 0x00000000, 0x0000, 0x0000, { 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46 } };
static const GUID MW_IID_ICoreWebView2EnvironmentOptions =
    { 0x2fde08a8, 0x1e9a, 0x4766, { 0x8c, 0x05, 0x95, 0xa9, 0xce, 0xb9, 0xd1, 0xc5 } };
static const GUID MW_IID_ICoreWebView2Controller2 =
    { 0xc979903e, 0xd4ca, 0x4228, { 0x92, 0xeb, 0x47, 0xee, 0x3f, 0xa9, 0x6e, 0xab } };
static const GUID MW_IID_ICoreWebView2Settings3 =
    { 0xfdb5ab74, 0xaf33, 0x4854, { 0x84, 0xf0, 0x0a, 0x63, 0x1d, 0xeb, 0x5e, 0xba } };
static const GUID MW_IID_ICoreWebView2Settings5 =
    { 0x183e7052, 0x1d03, 0x43a0, { 0xab, 0x99, 0x98, 0xe0, 0x43, 0xb6, 0x6b, 0x39 } };
static const GUID MW_IID_ICoreWebView2Settings6 =
    { 0x11cb3acd, 0x9bc8, 0x43b8, { 0x83, 0xbf, 0xf4, 0x07, 0x53, 0x71, 0x4f, 0x87 } };
static const GUID MW_IID_ICoreWebView2_4 =
    { 0x20d02d59, 0x6df2, 0x42dc, { 0xbd, 0x06, 0xf9, 0x8a, 0x69, 0x4b, 0x13, 0x02 } };
static const GUID MW_IID_ICoreWebView2_11 =
    { 0x0be78e56, 0xc193, 0x4051, { 0xb9, 0x43, 0x23, 0xb4, 0x60, 0xc0, 0x8b, 0xdb } };

/* ---- Vtable slot constants ---- */
enum {
    /* ICoreWebView2Environment */
    WV2_ENV_CREATE_CONTROLLER          = 3,
    WV2_ENV_CREATE_WEB_RESOURCE_RESP   = 4,

    /* ICoreWebView2Controller / Controller2 */
    WV2_CTL_PUT_IS_VISIBLE             = 4,
    WV2_CTL_PUT_BOUNDS                 = 6,
    WV2_CTL_GET_ZOOM_FACTOR            = 7,
    WV2_CTL_PUT_ZOOM_FACTOR            = 8,
    WV2_CTL_MOVE_FOCUS                 = 12,
    WV2_CTL_ADD_ACCEL_KEY_PRESSED      = 19,
    WV2_CTL_NOTIFY_PARENT_POS_CHANGED  = 23,
    WV2_CTL_CLOSE                      = 24,
    WV2_CTL_GET_CORE_WEBVIEW2          = 25,
    WV2_CTL2_PUT_DEFAULT_BG_COLOR      = 27,

    /* ICoreWebView2 */
    WV2_GET_SETTINGS                   = 3,
    WV2_GET_SOURCE                     = 4,
    WV2_NAVIGATE                       = 5,
    WV2_NAVIGATE_TO_STRING             = 6,
    WV2_ADD_NAV_STARTING               = 7,
    WV2_ADD_NAV_COMPLETED              = 15,
    WV2_ADD_PERMISSION_REQUESTED       = 23,
    WV2_ADD_PROCESS_FAILED             = 25,
    WV2_ADD_SCRIPT_ON_DOC_CREATED      = 27,
    WV2_EXECUTE_SCRIPT                 = 29,
    WV2_CAPTURE_PREVIEW                = 30,
    WV2_ADD_WEB_MESSAGE_RECEIVED       = 34,
    WV2_CALL_DEVTOOLS_METHOD           = 36,
    WV2_ADD_NEW_WINDOW_REQUESTED       = 44,
    WV2_ADD_DOCUMENT_TITLE_CHANGED     = 46,
    WV2_GET_DOCUMENT_TITLE             = 48,
    WV2_ADD_WEB_RESOURCE_REQUESTED     = 55,
    WV2_ADD_WEB_RESOURCE_FILTER        = 57,
    WV2_ADD_WINDOW_CLOSE_REQUESTED     = 59,

    /* ICoreWebView2_4 / _11 */
    WV2_4_ADD_DOWNLOAD_STARTING        = 75,
    WV2_11_ADD_CONTEXT_MENU_REQUESTED  = 100,

    /* ICoreWebView2Settings / 3 / 5 / 6 */
    WV2_SET_PUT_IS_SCRIPT_ENABLED      = 4,
    WV2_SET_PUT_IS_WEB_MSG_ENABLED     = 6,
    WV2_SET_PUT_DEFAULT_SCRIPT_DIALOGS = 8,
    WV2_SET_PUT_IS_STATUS_BAR_ENABLED  = 10,
    WV2_SET_PUT_ARE_DEVTOOLS_ENABLED   = 12,
    WV2_SET_PUT_DEFAULT_CTX_MENUS      = 14,
    WV2_SET_PUT_IS_ZOOM_CTL_ENABLED    = 18,
    WV2_SET3_PUT_BROWSER_ACCEL_KEYS    = 24,
    WV2_SET5_PUT_PINCH_ZOOM            = 30,
    WV2_SET6_PUT_SWIPE_NAV             = 32,

    /* Event Args */
    WV2_NAV_START_GET_URI              = 3,
    WV2_NAV_START_GET_USER_INIT        = 4,
    WV2_NAV_START_PUT_CANCEL           = 8,
    WV2_NAV_DONE_GET_IS_SUCCESS        = 3,
    WV2_NAV_DONE_GET_ERROR_STATUS      = 4,
    WV2_MSG_TRY_GET_STRING             = 5,
    WV2_NEWWIN_GET_URI                 = 3,
    WV2_NEWWIN_PUT_HANDLED             = 6,
    WV2_NEWWIN_GET_USER_INIT           = 8,
    WV2_PERM_PUT_STATE                 = 7,
    WV2_RESREQ_GET_REQUEST             = 3,
    WV2_RESREQ_PUT_RESPONSE            = 5,
    WV2_RESREQ_GET_CONTEXT             = 7,
    WV2_REQ_GET_URI                    = 3,
    WV2_DL_START_GET_OP                = 3,
    WV2_DL_START_PUT_CANCEL            = 5,
    WV2_DL_START_GET_RESULT_PATH       = 6,
    WV2_DL_START_PUT_RESULT_PATH       = 7,
    WV2_DL_START_PUT_HANDLED           = 9,
    WV2_DL_OP_ADD_STATE_CHANGED        = 7,
    WV2_DL_OP_GET_URI                  = 9,
    WV2_DL_OP_GET_STATE                = 16,
    WV2_DL_OP_GET_INTERRUPT_REASON     = 17,
    WV2_ACCEL_GET_KIND                 = 3,
    WV2_ACCEL_GET_VKEY                 = 4,
    WV2_ACCEL_PUT_HANDLED              = 8,

    /* ICoreWebView2ContextMenu* */
    WV2_CM_REQ_GET_ITEMS               = 3,
    WV2_CM_REQ_GET_TARGET              = 4,
    WV2_CM_REQ_PUT_HANDLED             = 8,
    WV2_CM_ITEMS_GET_COUNT             = 3,
    WV2_CM_ITEMS_GET_AT                = 4,
    WV2_CM_ITEMS_REMOVE_AT             = 5,
    WV2_CM_ITEM_GET_NAME               = 3,
    WV2_CM_ITEM_GET_KIND               = 8,
    WV2_CM_TARGET_GET_IS_EDITABLE      = 4,
    WV2_CM_TARGET_GET_HAS_SELECTION    = 14
};

/* ---- Generic COM Callback / Event Handler (QueryInterface + AddRef + Release + Invoke) ----
 * WebView2 calls Invoke(This, arg1, arg2) for every 2-arg completed/event handler
 * (or Invoke(This, hr) for 1-arg CapturePreviewCompletedHandler: on x64/arm64,
 * passing 1 or 2 pointer-sized args in RCX/RDX/R8 is ABI-compatible with reading
 * only the arguments the specific handler uses).
 */
typedef HRESULT (*mw_wv2_invoke_fn)(void *ctx, uintptr_t a1, uintptr_t a2);
typedef void (*mw_wv2_destroy_fn)(void *ctx);

typedef struct {
    void **vtbl;
    volatile LONG refs;
    mw_wv2_invoke_fn invoke;
    mw_wv2_destroy_fn destroy;
    void *ctx;
} mw_wv2_handler_t;

static const GUID MW_IID_IMarshal =
    { 0x00000003, 0x0000, 0x0000, { 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46 } };
static const GUID MW_IID_IAgileObject =
    { 0x94ea2b94, 0xe9cc, 0x49e0, { 0xc0, 0xff, 0xee, 0x64, 0xca, 0x8f, 0x5b, 0x90 } };
static const GUID MW_IID_INoMarshal =
    { 0xecc8691b, 0xc1db, 0x4dc0, { 0x85, 0x5e, 0x65, 0xf6, 0xc5, 0x51, 0xaf, 0x49 } };

static HRESULT STDMETHODCALLTYPE mw_wv2_handler_qi(void *self, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualGUID(riid, &MW_IID_IMarshal) ||
        IsEqualGUID(riid, &MW_IID_IAgileObject) ||
        IsEqualGUID(riid, &MW_IID_INoMarshal)) {
        *ppv = NULL;
        return E_NOINTERFACE;
    }
    *ppv = self;
    mw_com_addref(self);
    return S_OK;
}

static ULONG STDMETHODCALLTYPE mw_wv2_handler_addref(void *self) {
    mw_wv2_handler_t *h = (mw_wv2_handler_t *)self;
    return (ULONG)InterlockedIncrement(&h->refs);
}

static ULONG STDMETHODCALLTYPE mw_wv2_handler_release(void *self) {
    mw_wv2_handler_t *h = (mw_wv2_handler_t *)self;
    ULONG n = (ULONG)InterlockedDecrement(&h->refs);
    if (n == 0) {
        if (h->destroy && h->ctx) h->destroy(h->ctx);
        free(h);
    }
    return n;
}

static HRESULT STDMETHODCALLTYPE mw_wv2_handler_invoke(void *self, uintptr_t a1, uintptr_t a2) {
    mw_wv2_handler_t *h = (mw_wv2_handler_t *)self;
    if (h->invoke) return h->invoke(h->ctx, a1, a2);
    return S_OK;
}

static void *g_mw_wv2_handler_vtbl[4] = {
    (void *)mw_wv2_handler_qi,
    (void *)mw_wv2_handler_addref,
    (void *)mw_wv2_handler_release,
    (void *)mw_wv2_handler_invoke
};

static inline mw_wv2_handler_t *mw_wv2_handler_new(mw_wv2_invoke_fn invoke,
                                                   mw_wv2_destroy_fn destroy,
                                                   void *ctx) {
    mw_wv2_handler_t *h = (mw_wv2_handler_t *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    h->vtbl = g_mw_wv2_handler_vtbl;
    h->refs = 1;
    h->invoke = invoke;
    h->destroy = destroy;
    h->ctx = ctx;
    return h;
}

/* ---- ICoreWebView2EnvironmentOptions implementation ---- */
typedef struct {
    void **vtbl;
    volatile LONG refs;
    wchar_t *language;
    wchar_t *args;
} mw_wv2_env_opts_t;

static LPWSTR mw_cotask_wdup(const wchar_t *s) {
    if (!s || !s[0]) return NULL;
    size_t bytes = (wcslen(s) + 1) * sizeof(wchar_t);
    LPWSTR out = (LPWSTR)CoTaskMemAlloc(bytes);
    if (out) memcpy(out, s, bytes);
    return out;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_qi(void *self, REFIID riid, void **ppv) {
    if (!ppv) return E_POINTER;
    if (IsEqualGUID(riid, &MW_IID_IUnknown) ||
        IsEqualGUID(riid, &MW_IID_ICoreWebView2EnvironmentOptions)) {
        *ppv = self;
        mw_com_addref(self);
        return S_OK;
    }
    *ppv = NULL;
    return E_NOINTERFACE;
}

static ULONG STDMETHODCALLTYPE mw_envopts_addref(void *self) {
    mw_wv2_env_opts_t *o = (mw_wv2_env_opts_t *)self;
    return (ULONG)InterlockedIncrement(&o->refs);
}

static ULONG STDMETHODCALLTYPE mw_envopts_release(void *self) {
    mw_wv2_env_opts_t *o = (mw_wv2_env_opts_t *)self;
    ULONG n = (ULONG)InterlockedDecrement(&o->refs);
    if (n == 0) {
        free(o->language);
        free(o->args);
        free(o);
    }
    return n;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_get_args(void *self, LPWSTR *out) {
    if (!out) return E_POINTER;
    mw_wv2_env_opts_t *o = (mw_wv2_env_opts_t *)self;
    *out = mw_cotask_wdup(o->args);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_put_noop_str(void *self, LPCWSTR v) {
    (void)self; (void)v;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_get_lang(void *self, LPWSTR *out) {
    if (!out) return E_POINTER;
    mw_wv2_env_opts_t *o = (mw_wv2_env_opts_t *)self;
    *out = mw_cotask_wdup(o->language);
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_get_target_ver(void *self, LPWSTR *out) {
    (void)self;
    if (!out) return E_POINTER;
    *out = mw_cotask_wdup(L"86.0.616.0");
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_get_sso(void *self, BOOL *out) {
    (void)self;
    if (!out) return E_POINTER;
    *out = FALSE;
    return S_OK;
}

static HRESULT STDMETHODCALLTYPE mw_envopts_put_sso(void *self, BOOL v) {
    (void)self; (void)v;
    return S_OK;
}

static void *g_mw_envopts_vtbl[11] = {
    (void *)mw_envopts_qi,
    (void *)mw_envopts_addref,
    (void *)mw_envopts_release,
    (void *)mw_envopts_get_args,
    (void *)mw_envopts_put_noop_str,
    (void *)mw_envopts_get_lang,
    (void *)mw_envopts_put_noop_str,
    (void *)mw_envopts_get_target_ver,
    (void *)mw_envopts_put_noop_str,
    (void *)mw_envopts_get_sso,
    (void *)mw_envopts_put_sso
};

static inline mw_wv2_env_opts_t *mw_wv2_env_opts_new(const wchar_t *language, const wchar_t *args) {
    mw_wv2_env_opts_t *o = (mw_wv2_env_opts_t *)calloc(1, sizeof(*o));
    if (!o) return NULL;
    o->vtbl = g_mw_envopts_vtbl;
    o->refs = 1;
    if (language && language[0]) o->language = _wcsdup(language);
    if (args && args[0]) o->args = _wcsdup(args);
    return o;
}

#endif /* MW_WV2_COM_H */

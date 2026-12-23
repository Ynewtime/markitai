#ifndef MW_MACOS_H
#define MW_MACOS_H

#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#include "mw_core.h"

typedef struct {
    char app_name[128];
    char bundle_id[256];
    char user_data_dir[1024];
    char cache_dir[1024];
    char logs_dir[1024];
    char downloads_dir[1024];
    char program_path[1024];
    char e2e_dir[1024];
    bool is_e2e;
} mw_macos_config_t;

@interface MWAppController : NSObject <
    NSApplicationDelegate,
    NSWindowDelegate,
    NSSplitViewDelegate,
    WKNavigationDelegate,
    WKUIDelegate,
    WKDownloadDelegate,
    WKScriptMessageHandler
>

@property (nonatomic, strong, readonly) NSWindow *window;
@property (nonatomic, strong, readonly) WKWebView *webView;
@property (nonatomic, assign, readonly) BOOL isReadyForAutomation;

- (instancetype)initWithConfig:(const mw_macos_config_t *)cfg instance:(mw_instance_t *)inst;
- (void)handleSecondInstanceCommand:(mw_inst_cmd_t)cmd;
- (void)focusWindow;
- (const mw_texts_t *)currentTexts;

@end

/* ---- Persistent Relay WKWebsiteDataStore & Chrome Profile Cookie Importer ---- */
WKWebsiteDataStore *mw_shared_relay_data_store(void);
NSString *mw_cookie_base_domain(NSString *host);
BOOL mw_host_matches_domain(NSString *host, NSString *domain);
NSData *mw_chrome_derive_aes_key(NSData *keychainPassword);
NSData *mw_chrome_decrypt_cookie_value(NSData *encryptedValue,
                                       NSString *hostKey,
                                       NSData *derivedAesKey,
                                       int dbVersion);
NSDictionary *mw_chrome_list_profiles_in(NSString *appSupportDir);
NSDictionary *mw_chrome_list_sites_in(NSString *appSupportDir, NSString *profileId);
void mw_chrome_import_cookies_in(NSString *appSupportDir,
                                 NSString *profileId,
                                 NSArray<NSString *> *domains,
                                 WKWebsiteDataStore *store,
                                 NSData *overrideKeychainPassword,
                                 void (^completion)(NSDictionary *result));
void mw_relay_list_cookie_domains(WKWebsiteDataStore *store,
                                  void (^completion)(NSDictionary *result));
void mw_relay_clear_cookies_for_domain(WKWebsiteDataStore *store,
                                       NSString *domain,
                                       void (^completion)(NSDictionary *result));

#ifdef MARKITAI_E2E
@interface MWAutomationServer : NSObject
- (instancetype)initWithSocketPath:(NSString *)path controller:(MWAppController *)controller;
- (BOOL)start;
- (void)stop;
@end
#endif

#endif /* MW_MACOS_H */

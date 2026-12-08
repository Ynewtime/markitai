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

#ifdef MARKITAI_E2E
@interface MWAutomationServer : NSObject
- (instancetype)initWithSocketPath:(NSString *)path controller:(MWAppController *)controller;
- (BOOL)start;
- (void)stop;
@end
#endif

#endif /* MW_MACOS_H */

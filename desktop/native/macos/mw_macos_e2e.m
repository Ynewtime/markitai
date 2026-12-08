#ifdef MARKITAI_E2E

#import "mw_macos.h"
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

/* Implements the exact 5 newline-delimited JSON RPCs over MYGO_AUTOMATION
 * Unix domain socket used by scripts/desktop_web_e2e.py:
 *   windows, eval, idle, capture, menu.
 */

@interface MWAutomationServer () {
    NSString *_socketPath;
    __weak MWAppController *_controller;
    int _srvFd;
    int _wakePipe[2];
    pthread_t _acceptThread;
    BOOL _running;
}
@end

static id sanitize_for_json(id obj) {
    if (!obj || obj == (id)kCFNull || [obj isKindOfClass:[NSNull class]]) {
        return [NSNull null];
    }
    if ([obj isKindOfClass:[NSString class]]) return obj;
    if ([obj isKindOfClass:[NSNumber class]]) {
        double d = [obj doubleValue];
        if (isnan(d) || isinf(d)) return [NSNull null];
        return obj;
    }
    if ([obj isKindOfClass:[NSArray class]]) {
        NSMutableArray *out = [NSMutableArray arrayWithCapacity:[(NSArray *)obj count]];
        for (id item in (NSArray *)obj) {
            [out addObject:sanitize_for_json(item)];
        }
        return out;
    }
    if ([obj isKindOfClass:[NSDictionary class]]) {
        NSMutableDictionary *out = [NSMutableDictionary dictionary];
        [(NSDictionary *)obj enumerateKeysAndObjectsUsingBlock:^(id key, id val, BOOL *stop) {
            (void)stop;
            [out setObject:sanitize_for_json(val) forKey:[key description]];
        }];
        return out;
    }
    return [obj description];
}

static void write_json_line(int fd, NSDictionary *dict) {
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:dict options:0 error:&err];
    if (!data) return;
    NSMutableData *line = [data mutableCopy];
    [line appendBytes:"\n" length:1];
    const uint8_t *p = (const uint8_t *)line.bytes;
    size_t rem = line.length;
    while (rem > 0) {
        ssize_t w = send(fd, p, rem, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            break;
        }
        p += (size_t)w;
        rem -= (size_t)w;
    }
}

static NSMenuItem *find_menu_item_by_path(NSMenu *root, NSArray<NSString *> *path, NSMenu **outParent, NSInteger *outIndex) {
    NSMenu *cur = root;
    for (NSUInteger i = 0; i < path.count; i++) {
        NSString *want = path[i];
        NSInteger foundIdx = -1;
        NSMenuItem *found = nil;
        NSArray<NSMenuItem *> *items = cur.itemArray;
        for (NSInteger j = 0; j < (NSInteger)items.count; j++) {
            NSMenuItem *it = items[(NSUInteger)j];
            NSString *title = it.title;
            if (i == 0 && it.submenu && it.submenu.title.length > 0 && title.length == 0) {
                title = it.submenu.title;
            }
            if ([title isEqualToString:want] || (it.submenu && [it.submenu.title isEqualToString:want])) {
                found = it;
                foundIdx = j;
                break;
            }
        }
        if (!found) return nil;
        if (i + 1 == path.count) {
            if (outParent) *outParent = cur;
            if (outIndex) *outIndex = foundIdx;
            return found;
        }
        if (!found.submenu) return nil;
        cur = found.submenu;
    }
    return nil;
}

@implementation MWAutomationServer

- (instancetype)initWithSocketPath:(NSString *)path controller:(MWAppController *)controller {
    self = [super init];
    if (!self) return nil;
    _socketPath = [path copy];
    _controller = controller;
    _srvFd = -1;
    _wakePipe[0] = -1;
    _wakePipe[1] = -1;
    return self;
}

- (NSDictionary *)handleRequest:(NSDictionary *)req {
    id reqId = req[@"id"] ?: @0;
    NSString *method = [req[@"method"] isKindOfClass:[NSString class]] ? req[@"method"] : @"";
    NSDictionary *params = [req[@"params"] isKindOfClass:[NSDictionary class]] ? req[@"params"] : @{};
    MWAppController *ctrl = _controller;
    if (!ctrl) {
        return @{ @"id": reqId, @"error": @"app shutting down" };
    }

    if ([method isEqualToString:@"windows"]) {
        __block NSArray *windows = @[];
        dispatch_sync(dispatch_get_main_queue(), ^{
            if (ctrl.window && ctrl.webView) {
                NSString *url = ctrl.webView.URL.absoluteString ?: @"";
                windows = @[ @{ @"id": @1, @"title": ctrl.window.title ?: @"", @"url": url } ];
            }
        });
        return @{ @"id": reqId, @"result": @{ @"windows": windows } };
    }

    if ([method isEqualToString:@"eval"]) {
        NSString *script = [params[@"script"] isKindOfClass:[NSString class]] ? params[@"script"] : @"";
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block id jsVal = nil;
        __block NSString *jsErr = nil;

        dispatch_async(dispatch_get_main_queue(), ^{
            WKWebView *wv = ctrl.webView;
            if (!wv) {
                jsErr = @"no webview";
                dispatch_semaphore_signal(sem);
                return;
            }
            [wv callAsyncJavaScript:script
                          arguments:nil
                            inFrame:nil
                     inContentWorld:[WKContentWorld pageWorld]
                  completionHandler:^(id result, NSError *error) {
                if (error) {
                    jsErr = error.localizedDescription ?: @"eval error";
                } else {
                    jsVal = sanitize_for_json(result);
                }
                dispatch_semaphore_signal(sem);
            }];
        });

        long timed = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 12LL * NSEC_PER_SEC));
        if (timed != 0) {
            return @{ @"id": reqId, @"error": @"eval timed out" };
        }
        if (jsErr) {
            return @{ @"id": reqId, @"error": jsErr };
        }
        return @{ @"id": reqId, @"result": @{ @"value": jsVal ?: [NSNull null] } };
    }

    if ([method isEqualToString:@"idle"]) {
        double timeoutMs = [params[@"timeout"] respondsToSelector:@selector(doubleValue)]
            ? [params[@"timeout"] doubleValue] : 10000.0;
        if (timeoutMs <= 0) timeoutMs = 10000.0;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        dispatch_async(dispatch_get_main_queue(), ^{
            WKWebView *wv = ctrl.webView;
            if (!wv) {
                dispatch_semaphore_signal(sem);
                return;
            }
            [wv callAsyncJavaScript:@"await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); return true;"
                          arguments:nil
                            inFrame:nil
                     inContentWorld:[WKContentWorld pageWorld]
                  completionHandler:^(id result, NSError *error) {
                (void)result; (void)error;
                dispatch_semaphore_signal(sem);
            }];
        });
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(timeoutMs * 1e6)));
        return @{ @"id": reqId, @"result": @{ @"ok": @YES } };
    }

    if ([method isEqualToString:@"capture"]) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        __block NSString *pngB64 = nil;
        __block NSString *capErr = nil;

        dispatch_async(dispatch_get_main_queue(), ^{
            WKWebView *wv = ctrl.webView;
            if (!wv) {
                capErr = @"no webview";
                dispatch_semaphore_signal(sem);
                return;
            }
            [wv takeSnapshotWithConfiguration:nil completionHandler:^(NSImage *image, NSError *error) {
                if (error || !image) {
                    capErr = error.localizedDescription ?: @"capture failed";
                } else {
                    NSData *tiff = [image TIFFRepresentation];
                    NSBitmapImageRep *rep = tiff ? [NSBitmapImageRep imageRepWithData:tiff] : nil;
                    NSData *png = rep ? [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] : nil;
                    if (png) {
                        pngB64 = [png base64EncodedStringWithOptions:0];
                    } else {
                        capErr = @"png encode failed";
                    }
                }
                dispatch_semaphore_signal(sem);
            }];
        });

        long timed = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 20LL * NSEC_PER_SEC));
        if (timed != 0) {
            return @{ @"id": reqId, @"error": @"capture timed out" };
        }
        if (capErr || !pngB64) {
            return @{ @"id": reqId, @"error": capErr ?: @"capture failed" };
        }
        return @{ @"id": reqId, @"result": @{ @"png": pngB64 } };
    }

    if ([method isEqualToString:@"menu"]) {
        NSArray<NSString *> *path = [params[@"path"] isKindOfClass:[NSArray class]] ? params[@"path"] : @[];
        __block BOOL found = NO;
        __block BOOL isQuit = NO;
        dispatch_sync(dispatch_get_main_queue(), ^{
            NSMenu *parent = nil;
            NSInteger idx = -1;
            NSMenuItem *item = find_menu_item_by_path(NSApp.mainMenu, path, &parent, &idx);
            if (item && parent && idx >= 0) {
                found = YES;
                if (item.action == @selector(terminate:)) {
                    isQuit = YES;
                } else {
                    [parent performActionForItemAtIndex:idx];
                }
            }
        });
        if (!found) {
            return @{ @"id": reqId, @"error": @"menu item not found" };
        }
        if (isQuit) {
            dispatch_async(dispatch_get_main_queue(), ^{
                [NSApp terminate:nil];
            });
        }
        return @{ @"id": reqId, @"result": @{ @"ok": @YES } };
    }

    return @{ @"id": reqId, @"error": [NSString stringWithFormat:@"unknown method: %@", method] };
}

static void *client_thread(void *arg) {
    NSArray *pair = CFBridgingRelease(arg);
    MWAutomationServer *srv = pair[0];
    int cfd = [pair[1] intValue];
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    mw_buf_t buf;
    mw_buf_init(&buf);
    char tmp[4096];
    for (;;) {
        ssize_t n = recv(cfd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            break;
        }
        mw_buf_append(&buf, tmp, (size_t)n);
        for (;;) {
            if (!buf.data) break;
            char *nl = strchr(buf.data, '\n');
            if (!nl) break;
            size_t line_len = (size_t)(nl - buf.data);
            @autoreleasepool {
                NSData *lineData = [NSData dataWithBytes:buf.data length:line_len];
                NSError *err = nil;
                id parsed = [NSJSONSerialization JSONObjectWithData:lineData options:0 error:&err];
                if ([parsed isKindOfClass:[NSDictionary class]]) {
                    NSDictionary *resp = [srv handleRequest:(NSDictionary *)parsed];
                    write_json_line(cfd, resp);
                } else {
                    write_json_line(cfd, @{ @"id": @0, @"error": @"invalid json" });
                }
            }
            size_t rest = buf.len - (line_len + 1);
            if (rest > 0) {
                memmove(buf.data, nl + 1, rest);
            }
            buf.len = rest;
            buf.data[buf.len] = '\0';
        }
    }
    mw_buf_free(&buf);
    close(cfd);
    return NULL;
}

static void *accept_thread(void *arg) {
    MWAutomationServer *srv = (__bridge MWAutomationServer *)arg;
    for (;;) {
        struct pollfd fds[2] = {
            { .fd = srv->_wakePipe[0], .events = POLLIN, .revents = 0 },
            { .fd = srv->_srvFd, .events = POLLIN, .revents = 0 },
        };
        if (poll(fds, 2, -1) <= 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (fds[0].revents & (POLLIN | POLLHUP)) break;
        if (fds[1].revents & POLLIN) {
            int cfd = accept(srv->_srvFd, NULL, NULL);
            if (cfd >= 0) {
                fcntl(cfd, F_SETFD, FD_CLOEXEC);
                NSArray *pair = @[ srv, @(cfd) ];
                pthread_attr_t attr;
                pthread_attr_init(&attr);
                pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
                pthread_t th;
                if (pthread_create(&th, &attr, client_thread, (void *)CFBridgingRetain(pair)) != 0) {
                    close(cfd);
                }
                pthread_attr_destroy(&attr);
            }
        }
    }
    return NULL;
}

- (BOOL)start {
    const char *cpath = _socketPath.UTF8String;
    if (!cpath || strlen(cpath) >= sizeof(((struct sockaddr_un *)0)->sun_path)) return NO;
    unlink(cpath);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return NO;
    fcntl(fd, F_SETFD, FD_CLOEXEC);

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", cpath);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 8) != 0) {
        close(fd);
        return NO;
    }
    if (pipe(_wakePipe) != 0) {
        close(fd);
        return NO;
    }
    fcntl(_wakePipe[0], F_SETFD, FD_CLOEXEC);
    fcntl(_wakePipe[1], F_SETFD, FD_CLOEXEC);

    _srvFd = fd;
    _running = YES;
    if (pthread_create(&_acceptThread, NULL, accept_thread, (__bridge void *)self) != 0) {
        _running = NO;
        [self stop];
        return NO;
    }
    return YES;
}

- (void)stop {
    if (_wakePipe[1] >= 0) {
        char b = 1;
        (void)write(_wakePipe[1], &b, 1);
    }
    if (_running) {
        pthread_join(_acceptThread, NULL);
        _running = NO;
    }
    if (_wakePipe[0] >= 0) { close(_wakePipe[0]); _wakePipe[0] = -1; }
    if (_wakePipe[1] >= 0) { close(_wakePipe[1]); _wakePipe[1] = -1; }
    if (_srvFd >= 0) {
        close(_srvFd);
        _srvFd = -1;
        unlink(_socketPath.UTF8String);
    }
}

@end

#endif /* MARKITAI_E2E */

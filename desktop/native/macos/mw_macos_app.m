#import "mw_macos.h"
#import <CommonCrypto/CommonDigest.h>
#import <CoreFoundation/CoreFoundation.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <unistd.h>

extern char **environ;

/* ---- Custom WKWebView with filtered, localized context menu ---- */
@interface MWWebView : WKWebView
@property (nonatomic, weak) MWAppController *controller;
@end

@implementation MWWebView

static NSString *mwContextLabelForItem(NSMenuItem *item, const mw_texts_t *t, BOOL *isEditItem, BOOL *isCopyItem) {
    *isEditItem = NO;
    *isCopyItem = NO;
    NSString *ident = item.identifier ?: @"";
    SEL act = item.action;

    if ([ident isEqualToString:@"WKMenuItemIdentifierCopy"] || act == @selector(copy:)) {
        *isEditItem = YES;
        *isCopyItem = YES;
        return [NSString stringWithUTF8String:t->ctx_copy];
    }
    if (act == @selector(undo:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_undo];
    }
    if (act == @selector(redo:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_redo];
    }
    if (act == @selector(cut:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_cut];
    }
    if ([ident isEqualToString:@"WKMenuItemIdentifierPaste"] || act == @selector(paste:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_paste];
    }
    if (act == @selector(pasteAsPlainText:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_paste_match];
    }
    if (act == @selector(delete:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_delete];
    }
    if (act == @selector(selectAll:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_select_all];
    }
    if ([ident isEqualToString:@"WKMenuItemIdentifierSpellingGuess"]) {
        *isEditItem = YES;
        return nil; /* keep WebKit's spelling guess title */
    }
    if (act == @selector(orderFrontCharacterPalette:)) {
        *isEditItem = YES;
        return [NSString stringWithUTF8String:t->ctx_emoji];
    }
    return nil;
}

- (void)willOpenMenu:(NSMenu *)menu withEvent:(NSEvent *)event {
    [super willOpenMenu:menu withEvent:event];
    MWAppController *ctrl = self.controller;
    if (!ctrl || !menu) return;

    /* Detect whether menu is for an editable field (has paste/cut/undo/delete/spelling). */
    BOOL editable = NO;
    for (NSMenuItem *item in menu.itemArray) {
        SEL act = item.action;
        NSString *ident = item.identifier ?: @"";
        if (act == @selector(paste:) || act == @selector(cut:) || act == @selector(undo:) ||
            act == @selector(delete:) || [ident isEqualToString:@"WKMenuItemIdentifierPaste"] ||
            [ident isEqualToString:@"WKMenuItemIdentifierSpellingGuess"]) {
            editable = YES;
            break;
        }
    }

    const mw_texts_t *t = [ctrl currentTexts];
    BOOL anyVisible = NO;
    for (NSMenuItem *item in menu.itemArray) {
        if (item.isSeparatorItem) continue;
        BOOL isEdit = NO, isCopy = NO;
        NSString *label = mwContextLabelForItem(item, t, &isEdit, &isCopy);
        BOOL keep = editable ? isEdit : isCopy;
        if (keep) {
            anyVisible = YES;
            if (label.length > 0) {
                item.title = label;
            }
            item.hidden = NO;
        } else {
            item.hidden = YES;
        }
    }
    if (!anyVisible) {
        [menu removeAllItems];
    }
}

@end

/* ---- No-redirect NSURLSession delegate for GitHub latest release check ---- */
@interface MWNoRedirectDelegate : NSObject <NSURLSessionTaskDelegate>
@end

@implementation MWNoRedirectDelegate

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
willPerformHTTPRedirection:(NSHTTPURLResponse *)response
        newRequest:(NSURLRequest *)request
 completionHandler:(void (^)(NSURLRequest *))completionHandler {
    (void)session;
    (void)task;
    (void)response;
    (void)request;
    completionHandler(nil);
}

@end

/* ---- Redirect-guard NSURLSession delegate for SHA256SUMS and DMG downloads ---- */
static BOOL mwIsLoopbackHost(NSString *host) {
    if (!host || host.length == 0) return NO;
    NSString *lower = host.lowercaseString;
    return [lower isEqualToString:@"127.0.0.1"] ||
           [lower isEqualToString:@"localhost"] ||
           [lower isEqualToString:@"::1"] ||
           [lower isEqualToString:@"[::1]"];
}

@interface MWRedirectGuardDelegate : NSObject <NSURLSessionTaskDelegate> {
    BOOL _allowLoopbackHTTP;
}
- (instancetype)initWithAllowLoopbackHTTP:(BOOL)allowLoopback;
@end

@implementation MWRedirectGuardDelegate

- (instancetype)initWithAllowLoopbackHTTP:(BOOL)allowLoopback {
    self = [super init];
    if (self) {
        _allowLoopbackHTTP = allowLoopback;
    }
    return self;
}

- (void)URLSession:(NSURLSession *)session
              task:(NSURLSessionTask *)task
willPerformHTTPRedirection:(NSHTTPURLResponse *)response
        newRequest:(NSURLRequest *)request
 completionHandler:(void (^)(NSURLRequest *))completionHandler {
    (void)session;
    (void)task;
    (void)response;
    NSURL *url = request.URL;
    if (!url || url.user != nil || url.password != nil) {
        completionHandler(nil);
        return;
    }
    NSString *scheme = url.scheme.lowercaseString;
    NSString *host = url.host;
    BOOL okHttps = [scheme isEqualToString:@"https"] && host.length > 0;
    BOOL okLoopback = _allowLoopbackHTTP && [scheme isEqualToString:@"http"] && mwIsLoopbackHost(host);
    completionHandler((okHttps || okLoopback) ? request : nil);
}

@end

static NSString *mwNormalizeVersion(NSString *raw) {
    if (!raw) return @"";
    NSString *s = [raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (s.length >= 2 && ([s hasPrefix:@"v"] || [s hasPrefix:@"V"])) {
        unichar c = [s characterAtIndex:1];
        if (c >= '0' && c <= '9') {
            s = [s substringFromIndex:1];
        }
    }
    return s;
}

static NSString *mwExtractVersionFromLocation(NSString *location) {
    if (!location || location.length == 0) return nil;
    NSURL *u = [NSURL URLWithString:location];
    NSString *path = u ? u.path : location;
    if (!path || path.length == 0) return nil;
    NSArray<NSString *> *parts = [path componentsSeparatedByString:@"/"];
    for (NSUInteger i = 0; i + 1 < parts.count; i++) {
        NSString *seg = parts[i];
        if ([seg isEqualToString:@"tag"] || [seg isEqualToString:@"download"]) {
            NSString *cand = mwNormalizeVersion(parts[i + 1]);
            if (cand.length > 0 && [cand rangeOfString:@"."].location != NSNotFound) {
                unichar c = [cand characterAtIndex:0];
                if (c >= '0' && c <= '9') {
                    return cand;
                }
            }
        }
    }
    return nil;
}

static BOOL mwIsAllDigits(NSString *s) {
    if (s.length == 0) return NO;
    for (NSUInteger i = 0; i < s.length; i++) {
        unichar c = [s characterAtIndex:i];
        if (c < '0' || c > '9') return NO;
    }
    return YES;
}

static int mwCompareNumericIdent(NSString *a, NSString *b) {
    NSUInteger ai = 0, bi = 0;
    while (ai + 1 < a.length && [a characterAtIndex:ai] == '0') ai++;
    while (bi + 1 < b.length && [b characterAtIndex:bi] == '0') bi++;
    NSString *ta = [a substringFromIndex:ai];
    NSString *tb = [b substringFromIndex:bi];
    if (ta.length != tb.length) return ta.length < tb.length ? -1 : 1;
    NSComparisonResult cmp = [ta compare:tb options:NSLiteralSearch];
    return cmp == NSOrderedAscending ? -1 : (cmp == NSOrderedDescending ? 1 : 0);
}

static int mwCompareSemver(NSString *lhsRaw, NSString *rhsRaw) {
    NSString *lhs = mwNormalizeVersion(lhsRaw);
    NSString *rhs = mwNormalizeVersion(rhsRaw);
    NSRange lPlus = [lhs rangeOfString:@"+"];
    if (lPlus.location != NSNotFound) lhs = [lhs substringToIndex:lPlus.location];
    NSRange rPlus = [rhs rangeOfString:@"+"];
    if (rPlus.location != NSNotFound) rhs = [rhs substringToIndex:rPlus.location];

    NSRange lDash = [lhs rangeOfString:@"-"];
    NSString *lCore = lDash.location != NSNotFound ? [lhs substringToIndex:lDash.location] : lhs;
    NSString *lPreStr = lDash.location != NSNotFound ? [lhs substringFromIndex:lDash.location + 1] : @"";
    NSRange rDash = [rhs rangeOfString:@"-"];
    NSString *rCore = rDash.location != NSNotFound ? [rhs substringToIndex:rDash.location] : rhs;
    NSString *rPreStr = rDash.location != NSNotFound ? [rhs substringFromIndex:rDash.location + 1] : @"";

    NSArray<NSString *> *ln = [lCore componentsSeparatedByString:@"."];
    NSArray<NSString *> *rn = [rCore componentsSeparatedByString:@"."];
    NSUInteger count = MAX(ln.count, rn.count);
    for (NSUInteger i = 0; i < count; i++) {
        long long a = i < ln.count ? [ln[i] longLongValue] : 0;
        long long b = i < rn.count ? [rn[i] longLongValue] : 0;
        if (a != b) return a < b ? -1 : 1;
    }
    BOOL lPre = lPreStr.length > 0;
    BOOL rPre = rPreStr.length > 0;
    if (!lPre && rPre) return 1;
    if (lPre && !rPre) return -1;
    if (lPre && rPre) {
        NSArray<NSString *> *lIds = [lPreStr componentsSeparatedByString:@"."];
        NSArray<NSString *> *rIds = [rPreStr componentsSeparatedByString:@"."];
        NSUInteger shared = MIN(lIds.count, rIds.count);
        for (NSUInteger i = 0; i < shared; i++) {
            NSString *li = lIds[i];
            NSString *ri = rIds[i];
            if ([li isEqualToString:ri]) continue;
            BOOL lNum = mwIsAllDigits(li);
            BOOL rNum = mwIsAllDigits(ri);
            if (lNum && rNum) {
                int cmp = mwCompareNumericIdent(li, ri);
                if (cmp != 0) return cmp;
            } else if (lNum != rNum) {
                /* SemVer 2.0.0: numeric identifiers have lower precedence than non-numeric. */
                return lNum ? -1 : 1;
            } else {
                NSComparisonResult cmp = [li compare:ri options:NSLiteralSearch];
                if (cmp != NSOrderedSame) return cmp == NSOrderedAscending ? -1 : 1;
            }
        }
        if (lIds.count != rIds.count) return lIds.count < rIds.count ? -1 : 1;
    }
    return 0;
}

static NSString *mwFormatText(const char *fmtUtf8, NSString *arg) {
    NSString *fmt = [NSString stringWithUTF8String:fmtUtf8 ?: ""];
    if (!fmt) return arg ?: @"";
    NSRange r = [fmt rangeOfString:@"%s"];
    if (r.location != NSNotFound) {
        NSString *prefix = [fmt substringToIndex:r.location];
        NSString *suffix = [fmt substringFromIndex:r.location + r.length];
        return [NSString stringWithFormat:@"%@%@%@", prefix, arg ?: @"", suffix];
    }
    return [NSString stringWithFormat:@"%@", fmt];
}

static NSString *mwNewestVersionInSums(NSString *sums) {
    if (!sums || sums.length == 0) return nil;
    NSString *best = nil;
    NSArray<NSString *> *lines = [sums componentsSeparatedByCharactersInSet:[NSCharacterSet newlineCharacterSet]];
    for (NSString *line in lines) {
        if (line.length < 66) continue;
        NSString *sep = [line substringWithRange:NSMakeRange(64, 2)];
        if (![sep isEqualToString:@"  "] && ![sep isEqualToString:@" *"]) continue;
        NSString *name = [[line substringFromIndex:66]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        NSString *ver = nil;
        if ([name hasPrefix:@"markitai-cli-v"] || [name hasPrefix:@"markitai-v"]) {
            NSUInteger prefixLen = [name hasPrefix:@"markitai-cli-v"]
                ? [@"markitai-cli-v" length]
                : [@"markitai-v" length];
            NSString *rest = [name substringFromIndex:prefixLen];
            NSRange arch = [rest rangeOfString:@"-x86_64"];
            if (arch.location == NSNotFound) arch = [rest rangeOfString:@"-aarch64"];
            if (arch.location != NSNotFound) {
                ver = mwNormalizeVersion([rest substringToIndex:arch.location]);
            }
        } else if ([name hasPrefix:@"markitai-"] && [name hasSuffix:@".dmg"]) {
            NSString *rest = [name substringFromIndex:[@"markitai-" length]];
            NSRange suffix = [rest rangeOfString:@"-arm64.dmg"];
            if (suffix.location == NSNotFound) suffix = [rest rangeOfString:@"-amd64.dmg"];
            if (suffix.location == NSNotFound) suffix = [rest rangeOfString:@"-x86_64.dmg"];
            if (suffix.location != NSNotFound) {
                ver = mwNormalizeVersion([rest substringToIndex:suffix.location]);
            }
        }
        if (!ver || ver.length == 0 || !mw_safe_version_str(ver.UTF8String)) continue;
        if (!best || mwCompareSemver(ver, best) > 0) {
            best = ver;
        }
    }
    return best;
}

static NSArray<NSString *> *mwCandidateMacOSDmgAssets(NSString *version) {
    if (!version || !mw_safe_version_str(version.UTF8String)) return @[];
#if defined(__x86_64__)
    return @[
        [NSString stringWithFormat:@"markitai-%@-amd64.dmg", version],
        [NSString stringWithFormat:@"markitai-%@-x86_64.dmg", version],
    ];
#else
    return @[
        [NSString stringWithFormat:@"markitai-%@-arm64.dmg", version],
    ];
#endif
}

static BOOL mwFindMacOSDmgInSums(NSString *sums,
                                 NSString *version,
                                 NSString * __autoreleasing *outAsset,
                                 NSString * __autoreleasing *outSha256) {
    if (!sums || sums.length == 0 || !version || !mw_safe_version_str(version.UTF8String)) {
        return NO;
    }
    const char *sumsC = sums.UTF8String;
    if (!sumsC) return NO;
    for (NSString *cand in mwCandidateMacOSDmgAssets(version)) {
        char hex[65];
        if (mw_sha256sums_find(sumsC, cand.UTF8String, hex)) {
            if (outAsset) *outAsset = cand;
            if (outSha256) *outSha256 = [NSString stringWithUTF8String:hex];
            return YES;
        }
    }
    return NO;
}

static BOOL mwComputeFileSHA256Hex(NSString *path, char outHex[65]) {
    if (outHex) outHex[0] = '\0';
    if (!path || path.length == 0 || !outHex) return NO;
    int fd = open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NO;

    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    unsigned char buf[65536];
    BOOL ok = YES;
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n > 0) {
            CC_SHA256_Update(&ctx, buf, (CC_LONG)n);
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            ok = NO;
            break;
        }
    }
    close(fd);
    if (!ok) return NO;

    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        outHex[i * 2] = HEX[(digest[i] >> 4) & 0xF];
        outHex[i * 2 + 1] = HEX[digest[i] & 0xF];
    }
    outHex[64] = '\0';
    return YES;
}

static BOOL mwRunSubprocess(NSString *execPath, NSArray<NSString *> *args, int timeoutSec, int *outExitCode) {
    if (outExitCode) *outExitCode = -1;
    if (!execPath || execPath.length == 0) return NO;

    NSTask *task = [[NSTask alloc] init];
    task.executableURL = [NSURL fileURLWithPath:execPath];
    task.arguments = args ?: @[];
    task.standardInput = [NSFileHandle fileHandleWithNullDevice];
    NSPipe *outPipe = [NSPipe pipe];
    NSPipe *errPipe = [NSPipe pipe];
    task.standardOutput = outPipe;
    task.standardError = errPipe;

    /* Drain stdout/stderr asynchronously so subprocesses never deadlock on full pipe buffers. */
    outPipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle *fh) {
        @autoreleasepool {
            NSData *chunk = [fh availableData];
            if (chunk.length == 0) fh.readabilityHandler = nil;
        }
    };
    errPipe.fileHandleForReading.readabilityHandler = ^(NSFileHandle *fh) {
        @autoreleasepool {
            NSData *chunk = [fh availableData];
            if (chunk.length == 0) fh.readabilityHandler = nil;
        }
    };

    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    task.terminationHandler = ^(NSTask *t) {
        (void)t;
        dispatch_semaphore_signal(done);
    };

    NSError *launchErr = nil;
    if (![task launchAndReturnError:&launchErr]) {
        outPipe.fileHandleForReading.readabilityHandler = nil;
        errPipe.fileHandleForReading.readabilityHandler = nil;
        [outPipe.fileHandleForReading closeFile];
        [errPipe.fileHandleForReading closeFile];
        return NO;
    }

    long waitRes = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeoutSec * NSEC_PER_SEC));
    BOOL completed = (waitRes == 0);
    if (!completed) {
        [task terminate];
        dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3LL * NSEC_PER_SEC));
    }

    outPipe.fileHandleForReading.readabilityHandler = nil;
    errPipe.fileHandleForReading.readabilityHandler = nil;
    [outPipe.fileHandleForReading closeFile];
    [errPipe.fileHandleForReading closeFile];

    if (!completed) return NO;
    int status = task.terminationStatus;
    if (outExitCode) *outExitCode = status;
    return (task.terminationReason == NSTaskTerminationReasonExit && status == 0);
}

static void mwDetachDiskImage(NSString *mountPoint) {
    if (!mountPoint || mountPoint.length == 0) return;
    int rc = -1;
    for (int i = 0; i < 2; i++) {
        if (mwRunSubprocess(@"/usr/bin/hdiutil", @[ @"detach", mountPoint ], 20, &rc)) {
            return;
        }
        usleep(250000);
    }
    for (int i = 0; i < 3; i++) {
        if (mwRunSubprocess(@"/usr/bin/hdiutil", @[ @"detach", @"-force", mountPoint ], 20, &rc)) {
            return;
        }
        usleep(250000);
    }
}

static BOOL mwVerifyAppBundle(NSString *appPath, NSString *expectedBundleID, NSString * expectedVersion) {
    if (!appPath || appPath.length == 0) return NO;
    struct stat st;
    if (lstat(appPath.fileSystemRepresentation, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return NO;
    }
    NSString *launcher = [appPath stringByAppendingPathComponent:@"Contents/MacOS/Markitai"];
    if (lstat(launcher.fileSystemRepresentation, &st) != 0 || !S_ISREG(st.st_mode)) {
        return NO;
    }
    NSString *sidecar = [appPath stringByAppendingPathComponent:@"Contents/Resources/bin/markitai"];
    if (lstat(sidecar.fileSystemRepresentation, &st) != 0 || !S_ISREG(st.st_mode)) {
        return NO;
    }
    NSString *plistPath = [appPath stringByAppendingPathComponent:@"Contents/Info.plist"];
    NSDictionary *info = [NSDictionary dictionaryWithContentsOfFile:plistPath];
    if (![info isKindOfClass:[NSDictionary class]]) {
        return NO;
    }
    NSString *execName = [info[@"CFBundleExecutable"] isKindOfClass:[NSString class]] ? info[@"CFBundleExecutable"] : @"";
    if (![execName isEqualToString:@"Markitai"]) {
        return NO;
    }
    if (expectedBundleID.length > 0 && ![expectedBundleID hasSuffix:@".e2e"]) {
        NSString *newBid = [info[@"CFBundleIdentifier"] isKindOfClass:[NSString class]] ? info[@"CFBundleIdentifier"] : @"";
        if (![newBid isEqualToString:expectedBundleID]) {
            return NO;
        }
    }
    if (expectedVersion.length > 0) {
        NSString *shortVer = [info[@"CFBundleShortVersionString"] isKindOfClass:[NSString class]]
            ? mwNormalizeVersion(info[@"CFBundleShortVersionString"])
            : @"";
        if (![shortVer isEqualToString:mwNormalizeVersion(expectedVersion)]) {
            return NO;
        }
    }
    int rc = -1;
    return mwRunSubprocess(@"/usr/bin/codesign", @[ @"--verify", @"--deep", @"--strict", appPath ], 60, &rc);
}

static BOOL mwBundleIsReplaceableInPlace(NSString *bundlePath) {
    if (!bundlePath || bundlePath.length == 0) return NO;
    if (![bundlePath.pathExtension.lowercaseString isEqualToString:@"app"]) return NO;
    struct stat st;
    if (lstat(bundlePath.fileSystemRepresentation, &st) != 0 || !S_ISDIR(st.st_mode)) {
        return NO;
    }
    NSString *parentDir = [bundlePath stringByDeletingLastPathComponent];
    if (!parentDir || parentDir.length == 0) return NO;
    struct statfs sfs;
    if (statfs(parentDir.fileSystemRepresentation, &sfs) != 0) return NO;
    if ((sfs.f_flags & MNT_RDONLY) != 0) return NO;
    if (access(parentDir.fileSystemRepresentation, W_OK | X_OK) != 0) return NO;
    if (access(bundlePath.fileSystemRepresentation, W_OK) != 0) return NO;
    return YES;
}

static BOOL mwCopyFileAtomically(NSString *srcPath, NSString *destPath) {
    if (!srcPath || !destPath || srcPath.length == 0 || destPath.length == 0) return NO;
    NSString *destDir = [destPath stringByDeletingLastPathComponent];
    if (!destDir || destDir.length == 0) return NO;
    if (mw_mkdir_p(destDir.fileSystemRepresentation, 0755) != 0) return NO;

    char tmpl[PATH_MAX];
    int n = snprintf(tmpl, sizeof(tmpl), "%s/.markitai-upd-XXXXXX", destDir.fileSystemRepresentation);
    if (n <= 0 || (size_t)n >= sizeof(tmpl)) return NO;
    int dstFd = mkstemp(tmpl);
    if (dstFd < 0) return NO;
    (void)fcntl(dstFd, F_SETFD, FD_CLOEXEC);

    int srcFd = open(srcPath.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
    if (srcFd < 0) {
        close(dstFd);
        unlink(tmpl);
        return NO;
    }

    unsigned char buf[65536];
    BOOL ok = YES;
    for (;;) {
        ssize_t r = read(srcFd, buf, sizeof(buf));
        if (r > 0) {
            ssize_t off = 0;
            while (off < r) {
                ssize_t w = write(dstFd, buf + off, (size_t)(r - off));
                if (w > 0) {
                    off += w;
                } else if (w < 0 && errno == EINTR) {
                    continue;
                } else {
                    ok = NO;
                    break;
                }
            }
            if (!ok) break;
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            ok = NO;
            break;
        }
    }
    close(srcFd);
    if (ok) {
        (void)fchmod(dstFd, 0644);
        if (fsync(dstFd) != 0) ok = NO;
    }
    if (close(dstFd) != 0) ok = NO;
    if (!ok) {
        unlink(tmpl);
        return NO;
    }
    if (rename(tmpl, destPath.fileSystemRepresentation) != 0) {
        unlink(tmpl);
        return NO;
    }
    return YES;
}

static BOOL mwSpawnRelaunchHelper(pid_t selfPid, NSString *appPath, NSString *oldPath) {
    if (!appPath || appPath.length == 0 || !oldPath || oldPath.length == 0) return NO;
    char pidBuf[32];
    snprintf(pidBuf, sizeof(pidBuf), "%d", (int)selfPid);

    const char *script =
        "pid=\"$1\"; app=\"$2\"; old=\"$3\"; i=0; "
        "while kill -0 \"$pid\" 2>/dev/null && [ \"$i\" -lt 300 ]; do sleep 0.2; i=$((i+1)); done; "
        "if ! kill -0 \"$pid\" 2>/dev/null; then "
        "if open -n \"$app\"; then rm -rf -- \"$old\" 2>/dev/null || true; fi; "
        "fi";

    posix_spawn_file_actions_t actions;
    if (posix_spawn_file_actions_init(&actions) != 0) return NO;
    (void)posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    (void)posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    (void)posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);

    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr) != 0) {
        posix_spawn_file_actions_destroy(&actions);
        return NO;
    }
    short flags = POSIX_SPAWN_CLOEXEC_DEFAULT | POSIX_SPAWN_SETSID;
    (void)posix_spawnattr_setflags(&attr, flags);

    const char *appC = appPath.fileSystemRepresentation;
    const char *oldC = oldPath.fileSystemRepresentation;
    const char *argv[] = { "/bin/sh", "-c", script, "--", pidBuf, appC, oldC, NULL };

    pid_t child = 0;
    int rc = posix_spawn(&child, "/bin/sh", &actions, &attr, (char *const *)argv, environ);
    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&actions);
    return rc == 0;
}

static NSString *mwReleaseBaseURL(void) {
    const char *env = getenv("MARKITAI_DOWNLOAD_URL");
    if (env && env[0]) {
        NSString *raw = [[NSString stringWithUTF8String:env]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        while ([raw hasSuffix:@"/"]) {
            raw = [raw substringToIndex:raw.length - 1];
        }
        NSURLComponents *comps = [NSURLComponents componentsWithString:raw];
        BOOL hasDisallowed = (!comps ||
            comps.user != nil ||
            comps.password != nil ||
            comps.query != nil ||
            comps.fragment != nil ||
            [raw rangeOfString:@"?"].location != NSNotFound ||
            [raw rangeOfString:@"#"].location != NSNotFound);
        if (!hasDisallowed) {
            NSString *scheme = comps.scheme.lowercaseString;
            NSString *host = comps.host.lowercaseString;
            BOOL okHttps = [scheme isEqualToString:@"https"] && host.length > 0;
            BOOL okLoopback = [scheme isEqualToString:@"http"] && mwIsLoopbackHost(host);
            if (okHttps || okLoopback) {
                return raw;
            }
        }
    }
    return @"https://github.com/Ynewtime/markitai/releases";
}

static NSString *mwISO8601RetryAt(NSHTTPURLResponse *http) {
    NSDate *target = nil;
    NSString *retryAfter = [http valueForHTTPHeaderField:@"Retry-After"];
    if (retryAfter.length > 0) {
        double secs = [retryAfter doubleValue];
        if (secs > 0) {
            if (secs > 86400.0) secs = 86400.0;
            target = [NSDate dateWithTimeIntervalSinceNow:secs];
        }
    }
    if (!target) {
        NSString *reset = [http valueForHTTPHeaderField:@"X-RateLimit-Reset"];
        if (reset.length > 0) {
            double epoch = [reset doubleValue];
            double delta = epoch - [[NSDate date] timeIntervalSince1970];
            if (delta > 0) {
                if (delta > 86400.0) delta = 86400.0;
                target = [NSDate dateWithTimeIntervalSinceNow:delta];
            }
        }
    }
    if (!target) {
        target = [NSDate dateWithTimeIntervalSinceNow:3600.0];
    }
    NSISO8601DateFormatter *fmt = [[NSISO8601DateFormatter alloc] init];
    return [fmt stringFromDate:target];
}

/* ---- Sight & Print context ---- */
typedef struct {
    int paint;
    char token[MW_TOKEN_HEX_LEN + 1];
} mw_sight_t;

static bool sight_equal(const mw_sight_t *a, const mw_sight_t *b) {
    return a->paint == b->paint && strcmp(a->token, b->token) == 0;
}

typedef struct {
    char temp_path[1024];
    char title[512];
    BOOL had_bg_pref;
    BOOL prev_bg_pref;
} mw_print_ctx_t;

/* ---- MWAppController ---- */
@class MWRelayController;
@class MWSilentRelayCapture;
@class MWRootView;

@interface MWAppController () {
    mw_macos_config_t _cfg;
    mw_instance_t *_inst;
    mw_memory_t _memory;
    mw_sidecar_t *_sidecar;

    char _openPrint[128];
    mw_lang_t _pageLang;
    _Atomic int _choseLang;
    _Atomic int _activeLang;
    mw_theme_t _theme;
    mw_reports_t _reports;

    BOOL _leaving;
    _Atomic bool _asking;
    _Atomic bool _waitingSidecarStop;
    BOOL _hasPainted;
    int _paints;
    mw_sight_t _latest;
    BOOL _settled;

    BOOL _graceScheduled;
    mw_phase_t _gracePhase;
    BOOL _hasGracePhase;
    BOOL _checkingUpdates;
    BOOL _installingUpdate;
    BOOL _restartAfterQuit;

    dispatch_queue_t _memoryQueue;
    dispatch_group_t _quitWaitGroup;
    dispatch_source_t _sigTerm;
    dispatch_source_t _sigInt;
#ifdef MARKITAI_E2E
    MWAutomationServer *_automation;
#endif
}

@property (nonatomic, strong, readwrite) NSWindow *window;
@property (nonatomic, strong, readwrite) WKWebView *webView;
@property (nonatomic, assign, readwrite) BOOL isReadyForAutomation;
@property (nonatomic, strong) NSMutableSet<WKDownload *> *activeDownloads;
@property (nonatomic, strong) NSMapTable<WKDownload *, NSDictionary<NSString *, NSString *> *> *downloadTargets;
@property (nonatomic, strong) NSPrintOperation *activePrintOp;
@property (nonatomic, copy) NSString *pendingUpdateVersion;
@property (nonatomic, copy) NSString *pendingUpdateAsset;
@property (nonatomic, copy) NSString *pendingUpdateSha256;
@property (nonatomic, copy) NSString *pendingUpdateBaseURL;
@property (nonatomic, copy) NSString *pendingUpdateNotesURL;
@property (nonatomic, copy) NSString *stagedUpdateVersion;
@property (nonatomic, copy) NSString *stagedUpdateAppPath;
@property (nonatomic, copy) NSString *stagedUpdateTargetPath;
@property (nonatomic, copy) NSString *stagedUpdateBinarySha256;
@property (nonatomic, strong) MWRelayController *relayController;
@property (nonatomic, strong) MWRootView *rootView;
@property (nonatomic, strong) NSSplitView *splitView;
@property (nonatomic, strong) NSMutableDictionary<NSString *, MWSilentRelayCapture *> *silentCaptures;
@property (nonatomic, assign) BOOL relayPaneOpen;
@property (nonatomic, assign) BOOL didExpandForRelay;
@property (nonatomic, assign) BOOL animatingRelaySplit;
@property (nonatomic, assign) BOOL userDraggedRelayDivider;
@property (nonatomic, assign) NSUInteger relayAnimGen;
@property (nonatomic, assign) CGFloat preSplitLeftWidth;
@property (nonatomic, assign) NSRect preSplitWindowFrame;
@property (nonatomic, assign) NSSize preSplitMinSize;
@property (nonatomic, strong) NSMutableDictionary<NSString *, id> *ephemeralPrefs;

- (void)showPhase:(mw_phase_t)phase;
- (int)unfinishedCount:(int *)outN;
- (void)deliverRelayCapture:(NSDictionary *)payload;
- (void)openRelayPaneWithURL:(NSURL *)url operationId:(NSString *)operationId intent:(NSString *)intent reason:(NSString *)reason;
- (void)closeRelayPaneWithReason:(NSString *)reason;
- (void)closeRelayPane;
- (void)closeRelayPaneImmediate;
- (void)openCookieImportForDomain:(NSString *)domain;
- (void)dispatchWebEvent:(NSString *)eventName payload:(NSDictionary *)payload;

@end

/* ---- Interactive Browser Relay Window (dedicated persistent WKWebsiteDataStore) ---- */
static NSString *const MWRelayExtractJS = @""
    "(() => {"
    "  const css = (s) => { try { return Array.from(s.cssRules, (r) => r.cssText).join('\\n'); } catch { return null; } };"
    "  const root = document.documentElement;"
    "  if (!root) return null;"
    "  const clone = root.cloneNode(true);"
    "  let seen = 0;"
    "  const collect = (oRoot, cRoot) => {"
    "    const ow = document.createTreeWalker(oRoot, NodeFilter.SHOW_ELEMENT);"
    "    const cw = document.createTreeWalker(cRoot, NodeFilter.SHOW_ELEMENT);"
    "    const shadows = [], styles = [];"
    "    let on = oRoot, cn = cRoot;"
    "    while (on && cn) {"
    "      if (++seen > 200000) throw new Error('DOM limit');"
    "      if (on.shadowRoot) shadows.push([on.shadowRoot, cn]);"
    "      if (on.tagName === 'STYLE' && on.sheet) styles.push([on.sheet, cn]);"
    "      on = ow.nextNode(); cn = cw.nextNode();"
    "    }"
    "    return { shadows, styles };"
    "  };"
    "  const copyShadow = (shadow, target, depth) => {"
    "    if (depth > 8) return;"
    "    const frag = document.createDocumentFragment();"
    "    for (const s of shadow.adoptedStyleSheets || []) {"
    "      const t = css(s);"
    "      if (t) { const el = document.createElement('style'); el.textContent = t; frag.appendChild(el); }"
    "    }"
    "    const nested = [];"
    "    for (const ch of Array.from(shadow.childNodes)) {"
    "      const cl = ch.cloneNode(true);"
    "      if (ch.nodeType === Node.ELEMENT_NODE) {"
    "        const sub = collect(ch, cl);"
    "        for (const [sh, st] of sub.styles) {"
    "          const t = css(sh);"
    "          if (t !== null) st.textContent = t;"
    "        }"
    "        nested.push(...sub.shadows);"
    "      }"
    "      frag.appendChild(cl);"
    "    }"
    "    for (const [subSh, subTg] of nested) copyShadow(subSh, subTg, depth + 1);"
    "    target.appendChild(frag);"
    "  };"
    "  const top = collect(root, clone);"
    "  for (const [sh, st] of top.styles) {"
    "    const t = css(sh);"
    "    if (t !== null) st.textContent = t;"
    "  }"
    "  const head = clone.querySelector('head') || clone;"
    "  for (const s of document.adoptedStyleSheets || []) {"
    "    const t = css(s);"
    "    if (t) { const el = document.createElement('style'); el.textContent = t; head.appendChild(el); }"
    "  }"
    "  for (const [sh, tg] of top.shadows) copyShadow(sh, tg, 0);"
    "  const html = (document.doctype ? new XMLSerializer().serializeToString(document.doctype) : '') + clone.outerHTML;"
    "  return { url: location.href, title: document.title || '', html };"
    "})()";

static NSString *mw_system_safari_ua_suffix(void) {
    static NSString *cached = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        NSString *ver = nil;
        NSDictionary *info = [NSDictionary dictionaryWithContentsOfFile:@"/Applications/Safari.app/Contents/Info.plist"];
        id raw = info[@"CFBundleShortVersionString"];
        if ([raw isKindOfClass:[NSString class]]) {
            NSString *candidate = [(NSString *)raw stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
            NSCharacterSet *allowed = [NSCharacterSet characterSetWithCharactersInString:@"0123456789."];
            if (candidate.length >= 2 && candidate.length <= 16 &&
                [candidate rangeOfCharacterFromSet:allowed.invertedSet].location == NSNotFound &&
                ![candidate hasPrefix:@"."] && ![candidate hasSuffix:@"."]) {
                ver = candidate;
            }
        }
        if (ver.length == 0) {
            NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
            NSInteger major = MAX(17, os.majorVersion + 3);
            ver = [NSString stringWithFormat:@"%ld.0", (long)major];
        }
        cached = [NSString stringWithFormat:@"Version/%@ Safari/605.1.15", ver];
    });
    return cached;
}

static void mw_relay_configure_webview_config(WKWebViewConfiguration *wcfg) {
    wcfg.websiteDataStore = mw_shared_relay_data_store();
    wcfg.preferences.javaScriptCanOpenWindowsAutomatically = NO;
    /* WKWebView omits "Version/X Safari/605.1.15" by default, causing sites like Bilibili to
     * redirect to "browser version too old" pages. Append the real system Safari version token
     * via Apple's documented applicationNameForUserAgent API so WebKit emits a standard Safari UA. */
    wcfg.applicationNameForUserAgent = mw_system_safari_ua_suffix();
    if (@available(macOS 11.0, *)) {
        wcfg.defaultWebpagePreferences.preferredContentMode = WKContentModeDesktop;
    }
}

static BOOL mw_allow_relay_navigation(WKNavigationAction *navigationAction) {
    NSURL *u = navigationAction.request.URL;
    if (!u) return NO;
    NSString *scheme = u.scheme.lowercaseString ?: @"";
    if ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"]) {
        return YES;
    }
    NSString *abs = u.absoluteString.lowercaseString ?: @"";
    BOOL isMain = (!navigationAction.targetFrame || navigationAction.targetFrame.isMainFrame);
    if (isMain) {
        return [abs isEqualToString:@"about:blank"];
    }
    /* Interactive verification widgets (e.g. Cloudflare Turnstile) legitimately load
     * sandboxed about:srcdoc, blob:, and data: subframes; keep file: and external app schemes blocked. */
    return [abs isEqualToString:@"about:blank"] ||
           [abs isEqualToString:@"about:srcdoc"] ||
           [scheme isEqualToString:@"blob"] ||
           [scheme isEqualToString:@"data"];
}

static NSString *const MWSilentProbeJS = @""
    "(() => {"
    "  const title = (document.title || '').trim();"
    "  const bodyText = (document.body && document.body.innerText ? document.body.innerText : '').trim();"
    "  const lowerTitle = title.toLowerCase();"
    "  const lowerBody = bodyText.slice(0, 2000).toLowerCase();"
    "  const hasRichContent = Boolean(document.querySelector('.opus-module-content, article, main, [data-testid=\"tweet\"]'));"
    "  const looksLikeArticle = (hasRichContent && bodyText.length >= 500) || bodyText.length >= 1200;"
    "  const hasActiveChallengeShell = Boolean(document.querySelector('#challenge-running, #cf-challenge-running, #cf-chl-widget, #risk-captcha-app, .geetest_panel'));"
    "  const hasChallengeWidget = Boolean(document.querySelector('.geetest_holder, .cf-turnstile, iframe[src*=\"turnstile\"], iframe[src*=\"hcaptcha\"], iframe[src*=\"recaptcha\"]'));"
    "  const challengeTitle = lowerTitle.includes('just a moment')"
    "    || lowerTitle.includes('attention required')"
    "    || title.includes('\\u9a8c\\u8bc1\\u7801')"
    "    || title.includes('\\u5b89\\u5168\\u9a8c\\u8bc1');"
    "  const challengeCopy = lowerBody.includes('verify you are human')"
    "    || lowerBody.includes('checking your browser')"
    "    || lowerBody.includes('enable javascript and cookies to continue');"
    "  const interactiveCaptcha = hasActiveChallengeShell || challengeTitle || (!looksLikeArticle && (hasChallengeWidget || challengeCopy));"
    "  return { readyState: document.readyState || '', textLen: bodyText.length, title, interactiveCaptcha, hasRichContent };"
    "})()";

static NSButton *mw_make_toolbar_icon_button(NSString *symbolName, NSString *fallbackTitle, id target, SEL action) {
    NSButton *btn = [[NSButton alloc] initWithFrame:NSMakeRect(0, 0, 28, 28)];
    btn.bordered = NO;
    btn.buttonType = NSButtonTypeMomentaryChange;
    btn.target = target;
    btn.action = action;
    btn.imagePosition = NSImageOnly;
    if (@available(macOS 11.0, *)) {
        NSImage *img = [NSImage imageWithSystemSymbolName:symbolName accessibilityDescription:fallbackTitle];
        if (img) {
            NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:13.0 weight:NSFontWeightMedium];
            btn.image = [img imageWithSymbolConfiguration:cfg] ?: img;
            btn.contentTintColor = [NSColor secondaryLabelColor];
            return btn;
        }
    }
    btn.imagePosition = NSNoImage;
    btn.title = fallbackTitle;
    return btn;
}

@interface MWRootView : NSView
@property (nonatomic, strong) NSView *titleBarView;
@property (nonatomic, strong) NSTextField *titleLabel;
@property (nonatomic, strong) NSView *topSep;
@property (nonatomic, strong) NSSplitView *splitView;
@property (nonatomic, assign) BOOL windowActive;
- (instancetype)initWithFrame:(NSRect)frame splitView:(NSSplitView *)splitView;
- (void)setWindowTitle:(NSString *)title;
- (void)setWindowActive:(BOOL)active;
- (void)updateAppearanceColors;
@end

@implementation MWRootView

- (instancetype)initWithFrame:(NSRect)frame splitView:(NSSplitView *)splitView {
    self = [super initWithFrame:frame];
    if (!self) return nil;
    self.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    self.wantsLayer = YES;
    _windowActive = YES;
    _splitView = splitView;
    [self addSubview:splitView];

    NSView *titleBar = [[NSView alloc] initWithFrame:NSMakeRect(0, MAX(0, frame.size.height - 28.0), frame.size.width, 28.0)];
    titleBar.wantsLayer = YES;
    [self addSubview:titleBar];
    _titleBarView = titleBar;

    NSTextField *label = [[NSTextField alloc] initWithFrame:NSMakeRect(78.0, 5.0, MAX(0, frame.size.width - 156.0), 18.0)];
    label.editable = NO;
    label.selectable = NO;
    label.bordered = NO;
    label.drawsBackground = NO;
    label.alignment = NSTextAlignmentCenter;
    label.font = [NSFont systemFontOfSize:13.0 weight:NSFontWeightSemibold];
    label.lineBreakMode = NSLineBreakByTruncatingMiddle;
    label.usesSingleLineMode = YES;
    label.cell.truncatesLastVisibleLine = YES;
    label.stringValue = @"Markitai";
    [titleBar addSubview:label];
    _titleLabel = label;

    NSView *sep = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, frame.size.width, 1.0)];
    sep.wantsLayer = YES;
    [titleBar addSubview:sep];
    _topSep = sep;

    [self updateAppearanceColors];
    [self layout];
    return self;
}

- (void)setWindowTitle:(NSString *)title {
    self.titleLabel.stringValue = (title.length > 0) ? title : @"Markitai";
    [self setNeedsLayout:YES];
}

- (void)setWindowActive:(BOOL)active {
    _windowActive = active;
    [self updateAppearanceColors];
}

- (CGFloat)effectiveTitleBarHeight {
    if (self.window) {
        if ((self.window.styleMask & NSWindowStyleMaskFullScreen) != 0) {
            return 0.0;
        }
        CGFloat topInset = self.bounds.size.height - NSMaxY(self.window.contentLayoutRect);
        if (topInset >= 22.0 && topInset <= 44.0) {
            return topInset;
        }
    }
    return 28.0;
}

- (void)updateAppearanceColors {
    NSAppearance *appearance = self.effectiveAppearance ?: NSApp.effectiveAppearance;
    NSAppearanceName match = [appearance bestMatchFromAppearancesWithNames:@[
        NSAppearanceNameAqua, NSAppearanceNameDarkAqua
    ]];
    BOOL dark = [match isEqualToString:NSAppearanceNameDarkAqua];
    NSColor *bg = dark
        ? [NSColor colorWithSRGBRed:0x09 / 255.0 green:0x09 / 255.0 blue:0x0b / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xfa / 255.0 green:0xfa / 255.0 blue:0xfa / 255.0 alpha:1.0];
    NSColor *sepColor = dark
        ? [NSColor colorWithSRGBRed:0x27 / 255.0 green:0x27 / 255.0 blue:0x2a / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xe4 / 255.0 green:0xe4 / 255.0 blue:0xe7 / 255.0 alpha:1.0];
    NSColor *titleColor = self.windowActive
        ? (dark ? [NSColor colorWithSRGBRed:0xf4 / 255.0 green:0xf4 / 255.0 blue:0xf5 / 255.0 alpha:1.0]
                : [NSColor colorWithSRGBRed:0x18 / 255.0 green:0x18 / 255.0 blue:0x1b / 255.0 alpha:1.0])
        : [NSColor secondaryLabelColor];
    self.layer.backgroundColor = bg.CGColor;
    self.titleBarView.layer.backgroundColor = bg.CGColor;
    self.topSep.layer.backgroundColor = sepColor.CGColor;
    self.titleLabel.textColor = titleColor;
}

- (void)layout {
    [super layout];
    NSRect b = self.bounds;
    CGFloat barH = [self effectiveTitleBarHeight];
    if (barH <= 0.5) {
        self.titleBarView.hidden = YES;
        self.splitView.frame = b;
        return;
    }
    self.titleBarView.hidden = NO;
    self.titleBarView.frame = NSMakeRect(0, MAX(0, b.size.height - barH), b.size.width, barH);
    self.topSep.frame = NSMakeRect(0, 0, b.size.width, 1.0);

    const CGFloat safeMargin = 78.0;
    CGFloat labelW = MAX(0.0, b.size.width - safeMargin * 2.0);
    CGFloat labelH = MIN(barH - 2.0, ceil(self.titleLabel.fittingSize.height));
    if (labelH < 16.0) labelH = 16.0;
    CGFloat labelY = floor((barH - labelH) / 2.0);
    self.titleLabel.frame = NSMakeRect(safeMargin, labelY, labelW, labelH);
    self.titleLabel.hidden = (labelW < 40.0);

    self.splitView.frame = NSMakeRect(0, 0, b.size.width, MAX(0, b.size.height - barH));
}

- (NSView *)hitTest:(NSPoint)point {
    NSPoint local = [self convertPoint:point fromView:self.superview];
    CGFloat barH = [self effectiveTitleBarHeight];
    if (barH > 0.5 && local.y >= self.bounds.size.height - barH) {
        /* Let NSThemeFrame handle native titlebar window dragging, double-click zoom, and traffic lights. */
        return nil;
    }
    return [super hitTest:point];
}

- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    [self updateAppearanceColors];
}

@end

static BOOL mw_string_has_non_whitespace(NSString *s) {
    if (!s || s.length == 0) return NO;
    NSCharacterSet *nonWs = [[NSCharacterSet whitespaceAndNewlineCharacterSet] invertedSet];
    return [s rangeOfCharacterFromSet:nonWs].location != NSNotFound;
}

static NSString *mw_percent_encode_non_ascii(NSString *input) {
    if (!input || input.length == 0) return @"";
    const char *utf8 = input.UTF8String;
    if (!utf8) return input;
    BOOL hasNonAscii = NO;
    for (const unsigned char *p = (const unsigned char *)utf8; *p; p++) {
        if (*p >= 0x80) {
            hasNonAscii = YES;
            break;
        }
    }
    if (!hasNonAscii) return input;
    NSMutableString *out = [NSMutableString stringWithCapacity:input.length * 2];
    for (const unsigned char *p = (const unsigned char *)utf8; *p; p++) {
        unsigned char c = *p;
        if (c < 0x80) {
            [out appendFormat:@"%c", (char)c];
        } else {
            [out appendFormat:@"%%%02X", (unsigned int)c];
        }
    }
    return out;
}

static NSURL *mw_parse_relay_field_url(NSString *input) {
    if (!input) return nil;
    NSString *raw = [input stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (raw.length == 0) return nil;
    if ([raw rangeOfCharacterFromSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]].location != NSNotFound) {
        return nil;
    }
    BOOL hasExplicitScheme = NO;
    if (![raw hasPrefix:@"["]) {
        NSCharacterSet *pathDelims = [NSCharacterSet characterSetWithCharactersInString:@"/?#"];
        NSRange delimRange = [raw rangeOfCharacterFromSet:pathDelims];
        NSUInteger delimPos = (delimRange.location != NSNotFound) ? delimRange.location : raw.length;
        NSRange colonRange = [raw rangeOfString:@":" options:0 range:NSMakeRange(0, delimPos)];
        if (colonRange.location != NSNotFound) {
            if (colonRange.location == 0) return nil;
            NSString *afterColon = [raw substringFromIndex:colonRange.location + 1];
            if ([afterColon hasPrefix:@"//"]) {
                hasExplicitScheme = YES;
            } else {
                NSRange afterDelim = [afterColon rangeOfCharacterFromSet:pathDelims];
                NSUInteger portEnd = (afterDelim.location != NSNotFound) ? afterDelim.location : afterColon.length;
                NSString *maybePort = [afterColon substringToIndex:portEnd];
                BOOL allDigits = (maybePort.length > 0 && maybePort.length <= 5);
                for (NSUInteger i = 0; i < maybePort.length && allDigits; i++) {
                    unichar ch = [maybePort characterAtIndex:i];
                    if (ch < '0' || ch > '9') allDigits = NO;
                }
                if (!allDigits) {
                    /* Non-http(s) schemed URI such as javascript:, data:, mailto:, about: */
                    return nil;
                }
            }
        }
    }
    NSString *candidate = raw;
    if (hasExplicitScheme) {
        NSString *lower = raw.lowercaseString;
        if (![lower hasPrefix:@"http://"] && ![lower hasPrefix:@"https://"]) {
            return nil;
        }
    } else {
        candidate = [@"https://" stringByAppendingString:raw];
    }
    NSURLComponents *comps = [NSURLComponents componentsWithString:mw_percent_encode_non_ascii(candidate)];
    if (!comps) return nil;
    NSString *scheme = comps.scheme.lowercaseString;
    if (![scheme isEqualToString:@"http"] && ![scheme isEqualToString:@"https"]) return nil;
    NSString *host = comps.host;
    if (!host || host.length == 0) return nil;
    if ([host hasPrefix:@"."] || [host hasSuffix:@"."] || [host containsString:@".."]) return nil;
    if (comps.port && (comps.port.integerValue <= 0 || comps.port.integerValue > 65535)) return nil;
    if (!hasExplicitScheme) {
        NSString *lowerHost = host.lowercaseString;
        BOOL isLocalhost = [lowerHost isEqualToString:@"localhost"];
        BOOL isIPv6 = [host containsString:@":"];
        if (!isLocalhost && !isIPv6 && ![host containsString:@"."]) {
            return nil;
        }
    }
    NSURL *url = comps.URL;
    if (!url || !url.host || url.host.length == 0) return nil;
    return url;
}

typedef NS_ENUM(NSInteger, MWRelayBannerKind) {
    MWRelayBannerNone = 0,
    MWRelayBannerInfo,
    MWRelayBannerError,
};

typedef NS_ENUM(NSInteger, MWRelayBannerReason) {
    MWRelayBannerReasonNone = 0,
    MWRelayBannerReasonVerify,
    MWRelayBannerReasonInvalidURL,
    MWRelayBannerReasonExtractFailed,
    MWRelayBannerReasonExtractEmpty,
    MWRelayBannerReasonExtractTooLarge,
};

@interface MWRelayPaneView : NSView
@property (nonatomic, weak) MWRelayController *controller;
@end

@interface MWRelayController : NSObject <WKNavigationDelegate, WKUIDelegate, NSTextFieldDelegate>
@property (nonatomic, weak) MWAppController *owner;
@property (nonatomic, strong) MWRelayPaneView *paneView;
@property (nonatomic, strong) NSView *toolbarView;
@property (nonatomic, strong) NSView *toolbarSep;
@property (nonatomic, strong) NSView *bannerView;
@property (nonatomic, strong) NSView *bannerSep;
@property (nonatomic, strong) NSImageView *bannerIcon;
@property (nonatomic, strong) NSTextField *bannerLabel;
@property (nonatomic, assign) MWRelayBannerKind bannerKind;
@property (nonatomic, assign) MWRelayBannerReason bannerReason;
@property (nonatomic, assign) BOOL verificationPending;
@property (nonatomic, strong) WKWebView *webView;
@property (nonatomic, strong) NSView *urlBox;
@property (nonatomic, strong) NSTextField *urlField;
@property (nonatomic, copy) NSString *fullURLString;
@property (nonatomic, copy) NSString *invalidURLDraft;
@property (nonatomic, assign) BOOL keepingInvalidURL;
@property (nonatomic, assign) BOOL urlEditing;
@property (nonatomic, strong) NSButton *backButton;
@property (nonatomic, strong) NSButton *forwardButton;
@property (nonatomic, strong) NSButton *reloadButton;
@property (nonatomic, strong) NSButton *extractButton;
@property (nonatomic, strong) NSButton *moreButton;
@property (nonatomic, strong) NSButton *closeButton;
@property (nonatomic, copy) NSString *extractLabel;
@property (nonatomic, copy) NSString *extractShortLabel;
@property (nonatomic, copy) NSString *extractingLabel;
@property (nonatomic, copy) NSString *importCookiesLabel;
@property (nonatomic, copy) NSString *openExternalLabel;
@property (nonatomic, copy) NSString *verifyHintText;
@property (nonatomic, copy) NSString *invalidURLText;
@property (nonatomic, copy) NSString *extractFailedText;
@property (nonatomic, copy) NSString *extractEmptyText;
@property (nonatomic, copy) NSString *extractTooLargeText;
@property (nonatomic, assign) BOOL extracting;
@property (nonatomic, assign) BOOL loading;
@property (nonatomic, assign) NSUInteger navGen;
@property (nonatomic, assign) CGFloat naturalPageWidth;
@property (nonatomic, assign) BOOL userAdjustedZoom;
@property (nonatomic, copy) NSString *currentOperationId;
@property (nonatomic, copy) NSString *currentIntent;
@property (nonatomic, weak) WKNavigation *activeNavigation;
- (instancetype)initWithOwner:(MWAppController *)owner texts:(const mw_texts_t *)texts;
- (void)prepareOperationId:(NSString *)operationId intent:(NSString *)intent reason:(NSString *)reason texts:(const mw_texts_t *)texts;
- (void)loadPreparedURL:(NSURL *)url;
- (void)emitRelayState:(NSString *)phase code:(NSString *)code url:(NSString *)url closeReason:(NSString *)closeReason error:(NSString *)errorMsg;
- (void)showBannerForReason:(MWRelayBannerReason)reason;
- (void)clearBanner;
- (void)applyTexts:(const mw_texts_t *)texts;
- (void)resetPage;
- (void)layoutSubcontrols;
- (void)updateAppearanceColors;
- (void)reloadIfMatchingDomains:(NSArray<NSString *> *)domains;
- (void)scheduleAutoFitChecks;
@end

static NSString * const MWRelayFitProbeJS =
    @"(() => {"
    @"  const de = document.documentElement;"
    @"  const b = document.body;"
    @"  if (!de) return { cw: 0, sw: 0 };"
    @"  const cw = de.clientWidth || window.innerWidth || 0;"
    @"  let sw = Math.max(de.scrollWidth || 0, b ? (b.scrollWidth || 0) : 0);"
    @"  if (b) {"
    @"    const mw = parseFloat(getComputedStyle(b).minWidth);"
    @"    if (Number.isFinite(mw) && mw > sw) sw = mw;"
    @"  }"
    @"  const mwHtml = parseFloat(getComputedStyle(de).minWidth);"
    @"  if (Number.isFinite(mwHtml) && mwHtml > sw) sw = mwHtml;"
    @"  if (b && sw <= cw + 24) {"
    @"    const kids = b.children;"
    @"    for (let i = 0; i < kids.length && i < 16; i++) {"
    @"      const el = kids[i];"
    @"      const cs = getComputedStyle(el);"
    @"      if (cs.display === 'none' || cs.visibility === 'hidden' || cs.position === 'fixed') continue;"
    @"      const r = el.getBoundingClientRect();"
    @"      if (r.height >= 40 && r.width > sw && r.width <= 2400) sw = r.width;"
    @"      const cmw = parseFloat(cs.minWidth);"
    @"      if (Number.isFinite(cmw) && cmw > sw && cmw <= 2400) sw = cmw;"
    @"    }"
    @"  }"
    @"  return { cw: Math.round(cw), sw: Math.round(sw) };"
    @"})();";

@implementation MWRelayPaneView

- (void)layout {
    [super layout];
    [self.controller layoutSubcontrols];
}

- (void)viewDidChangeEffectiveAppearance {
    [super viewDidChangeEffectiveAppearance];
    [self.controller updateAppearanceColors];
}

@end

@implementation MWRelayController

- (instancetype)initWithOwner:(MWAppController *)owner texts:(const mw_texts_t *)texts {
    self = [super init];
    if (!self) return nil;
    _owner = owner;

    NSRect initFrame = NSMakeRect(0, 0, 560, 760);
    MWRelayPaneView *pane = [[MWRelayPaneView alloc] initWithFrame:initFrame];
    pane.controller = self;
    pane.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    pane.wantsLayer = YES;
    _paneView = pane;

    const CGFloat barH = 44.0;
    NSView *bar = [[NSView alloc] initWithFrame:NSMakeRect(0, initFrame.size.height - barH, initFrame.size.width, barH)];
    bar.wantsLayer = YES;
    [pane addSubview:bar];
    _toolbarView = bar;

    NSView *sep = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, initFrame.size.width, 1.0)];
    sep.wantsLayer = YES;
    [bar addSubview:sep];
    _toolbarSep = sep;

    NSView *banner = [[NSView alloc] initWithFrame:NSMakeRect(0, initFrame.size.height - barH, initFrame.size.width, 0.0)];
    banner.wantsLayer = YES;
    banner.hidden = YES;
    [pane addSubview:banner];
    _bannerView = banner;

    NSView *bannerSep = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, initFrame.size.width, 1.0)];
    bannerSep.wantsLayer = YES;
    [banner addSubview:bannerSep];
    _bannerSep = bannerSep;

    NSImageView *bannerIcon = [[NSImageView alloc] initWithFrame:NSMakeRect(12, 9, 14, 14)];
    bannerIcon.imageScaling = NSImageScaleProportionallyDown;
    [banner addSubview:bannerIcon];
    _bannerIcon = bannerIcon;

    NSTextField *bannerLabel = [[NSTextField alloc] initWithFrame:NSMakeRect(32, 8, initFrame.size.width - 44, 16)];
    bannerLabel.editable = NO;
    bannerLabel.selectable = NO;
    bannerLabel.bordered = NO;
    bannerLabel.drawsBackground = NO;
    bannerLabel.font = [NSFont systemFontOfSize:12.0 weight:NSFontWeightMedium];
    bannerLabel.lineBreakMode = NSLineBreakByTruncatingTail;
    bannerLabel.usesSingleLineMode = YES;
    bannerLabel.cell.truncatesLastVisibleLine = YES;
    [banner addSubview:bannerLabel];
    _bannerLabel = bannerLabel;

    _backButton = mw_make_toolbar_icon_button(@"chevron.left", @"\u2190", self, @selector(goBack:));
    [bar addSubview:_backButton];

    _forwardButton = mw_make_toolbar_icon_button(@"chevron.right", @"\u2192", self, @selector(goForward:));
    [bar addSubview:_forwardButton];

    _reloadButton = mw_make_toolbar_icon_button(@"arrow.clockwise", @"\u21BB", self, @selector(reloadPage:));
    [bar addSubview:_reloadButton];

    NSButton *extractBtn = [[NSButton alloc] initWithFrame:NSMakeRect(0, 8, 80, 28)];
    extractBtn.bordered = NO;
    extractBtn.wantsLayer = YES;
    extractBtn.layer.cornerRadius = 6.0;
    extractBtn.layer.masksToBounds = YES;
    extractBtn.buttonType = NSButtonTypeMomentaryChange;
    extractBtn.imagePosition = NSImageLeading;
    extractBtn.imageHugsTitle = YES;
    extractBtn.target = self;
    extractBtn.action = @selector(extractCurrentPage:);
    [bar addSubview:extractBtn];
    _extractButton = extractBtn;

    _moreButton = mw_make_toolbar_icon_button(@"ellipsis", @"\u22EF", self, @selector(openMoreMenu:));
    [bar addSubview:_moreButton];

    _closeButton = mw_make_toolbar_icon_button(@"xmark", @"\u00D7", self, @selector(closePane:));
    [bar addSubview:_closeButton];

    NSView *urlBox = [[NSView alloc] initWithFrame:NSMakeRect(100, 8, 200, 28)];
    urlBox.wantsLayer = YES;
    urlBox.layer.cornerRadius = 7.0;
    urlBox.layer.borderWidth = 1.0;
    [bar addSubview:urlBox];
    _urlBox = urlBox;

    _urlField = [[NSTextField alloc] initWithFrame:NSMakeRect(10, 5, 180, 18)];
    _urlField.bordered = NO;
    _urlField.drawsBackground = NO;
    _urlField.focusRingType = NSFocusRingTypeNone;
    _urlField.font = [NSFont systemFontOfSize:12.0];
    _urlField.lineBreakMode = NSLineBreakByTruncatingTail;
    _urlField.usesSingleLineMode = YES;
    _urlField.cell.scrollable = YES;
    _urlField.cell.wraps = NO;
    _urlField.placeholderString = @"https://";
    _urlField.delegate = self;
    _urlField.target = self;
    _urlField.action = @selector(navigateFromField:);
    [urlBox addSubview:_urlField];

    WKWebViewConfiguration *wcfg = [[WKWebViewConfiguration alloc] init];
    mw_relay_configure_webview_config(wcfg);

    WKWebView *wv = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, initFrame.size.width, initFrame.size.height - barH)
                                       configuration:wcfg];
    wv.navigationDelegate = self;
    wv.UIDelegate = self;
    wv.allowsBackForwardNavigationGestures = YES;
    [wv addObserver:self forKeyPath:@"URL" options:NSKeyValueObservingOptionNew context:NULL];
    [pane addSubview:wv];
    _webView = wv;

    [self applyTexts:texts];
    [self updateAppearanceColors];
    [self layoutSubcontrols];
    return self;
}

- (void)dealloc {
    if (_webView) {
        [_webView removeObserver:self forKeyPath:@"URL"];
    }
}

- (void)observeValueForKeyPath:(NSString *)keyPath
                      ofObject:(id)object
                        change:(NSDictionary<NSKeyValueChangeKey, id> *)change
                       context:(void *)context {
    (void)change;
    (void)context;
    if (object == self.webView && [keyPath isEqualToString:@"URL"]) {
        [self syncNavButtons];
        if ([self isAllowedWebURL:self.webView.URL]) {
            [self scheduleAutoFitChecks];
        }
    }
}

- (void)applyAutoFitZoom {
    if (self.userAdjustedZoom) return;
    if (@available(macOS 11.0, *)) {
        CGFloat paneW = self.webView.bounds.size.width;
        if (paneW < 200.0) return;
        CGFloat targetZoom = 1.0;
        if (self.naturalPageWidth > paneW + 24.0) {
            targetZoom = paneW / self.naturalPageWidth;
            if (targetZoom < 0.60) targetZoom = 0.60;
            if (targetZoom > 1.0) targetZoom = 1.0;
        }
        if (fabs(self.webView.pageZoom - targetZoom) > 0.015) {
            self.webView.pageZoom = targetZoom;
        }
    }
}

- (void)probeAndFitPageWidthForGen:(NSUInteger)gen {
    if (self.userAdjustedZoom || self.navGen != gen || ![self isAllowedWebURL:self.webView.URL]) return;
    CGFloat paneW = self.webView.bounds.size.width;
    if (paneW < 200.0) return;
    __weak typeof(self) weakSelf = self;
    void (^onProbe)(id, NSError *) = ^(id result, NSError *error) {
        MWRelayController *s = weakSelf;
        if (!s || s.userAdjustedZoom || s.navGen != gen || error || ![result isKindOfClass:[NSDictionary class]]) return;
        NSDictionary *dict = (NSDictionary *)result;
        CGFloat cw = [dict[@"cw"] respondsToSelector:@selector(doubleValue)] ? (CGFloat)[dict[@"cw"] doubleValue] : 0.0;
        CGFloat sw = [dict[@"sw"] respondsToSelector:@selector(doubleValue)] ? (CGFloat)[dict[@"sw"] doubleValue] : 0.0;
        if (cw < 160.0) return;
        if (sw > cw + 24.0) {
            CGFloat needed = MIN(1440.0, sw);
            if (fabs(needed - s.naturalPageWidth) > 16.0) {
                s.naturalPageWidth = needed;
                [s applyAutoFitZoom];
            }
        } else if (s.naturalPageWidth > 0.0 && sw <= paneW + 24.0) {
            /* Transient wide content disappeared or page reflowed cleanly: recover to 100%. */
            s.naturalPageWidth = 0.0;
            [s applyAutoFitZoom];
        }
    };
    if (@available(macOS 11.0, *)) {
        [self.webView evaluateJavaScript:MWRelayFitProbeJS
                                 inFrame:nil
                          inContentWorld:[WKContentWorld defaultClientWorld]
                       completionHandler:onProbe];
    } else {
        [self.webView evaluateJavaScript:MWRelayFitProbeJS completionHandler:onProbe];
    }
}

- (void)scheduleAutoFitChecks {
    NSUInteger gen = self.navGen;
    __weak typeof(self) weakSelf = self;
    const int64_t delaysMs[3] = { 160, 680, 1500 };
    for (int i = 0; i < 3; i++) {
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delaysMs[i] * NSEC_PER_MSEC),
                       dispatch_get_main_queue(), ^{
            MWRelayController *s = weakSelf;
            if (!s || s.navGen != gen) return;
            [s probeAndFitPageWidthForGen:gen];
        });
    }
}

- (BOOL)isDarkAppearance {
    NSAppearance *appearance = self.paneView.effectiveAppearance ?: NSApp.effectiveAppearance;
    NSAppearanceName match = [appearance bestMatchFromAppearancesWithNames:@[
        NSAppearanceNameAqua, NSAppearanceNameDarkAqua
    ]];
    return [match isEqualToString:NSAppearanceNameDarkAqua];
}

- (void)updateURLBoxAppearance {
    BOOL dark = [self isDarkAppearance];
    NSColor *boxBg = dark
        ? [NSColor colorWithSRGBRed:0x18 / 255.0 green:0x18 / 255.0 blue:0x1b / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xff / 255.0 green:0xff / 255.0 blue:0xff / 255.0 alpha:1.0];
    NSColor *boxBorder = self.urlEditing
        ? [NSColor colorWithSRGBRed:0x71 / 255.0 green:0x71 / 255.0 blue:0x7a / 255.0 alpha:1.0]
        : (dark
            ? [NSColor colorWithSRGBRed:0x27 / 255.0 green:0x27 / 255.0 blue:0x2a / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xd4 / 255.0 green:0xd4 / 255.0 blue:0xd8 / 255.0 alpha:1.0]);
    self.urlBox.layer.backgroundColor = boxBg.CGColor;
    self.urlBox.layer.borderColor = boxBorder.CGColor;
}

- (void)refreshURLDisplay {
    self.urlField.toolTip = self.fullURLString ?: @"";
    if (self.urlEditing) return;
    NSString *full = self.fullURLString ?: @"";
    if (full.length == 0) {
        self.urlField.stringValue = @"";
        return;
    }
    NSURL *u = [NSURL URLWithString:full];
    NSString *host = u.host;
    if (host.length == 0) {
        self.urlField.stringValue = full;
        return;
    }
    NSMutableAttributedString *attr = [[NSMutableAttributedString alloc] initWithString:host attributes:@{
        NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightMedium],
        NSForegroundColorAttributeName: [NSColor labelColor],
    }];
    NSMutableString *tail = [NSMutableString string];
    if (u.path.length > 1) [tail appendString:u.path];
    if (u.query.length > 0) [tail appendFormat:@"?%@", u.query];
    if (tail.length > 0) {
        NSAttributedString *tailAttr = [[NSAttributedString alloc] initWithString:tail attributes:@{
            NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightRegular],
            NSForegroundColorAttributeName: [NSColor tertiaryLabelColor],
        }];
        [attr appendAttributedString:tailAttr];
    }
    self.urlField.attributedStringValue = attr;
}

- (void)controlTextDidBeginEditing:(NSNotification *)notification {
    if (notification.object != self.urlField) return;
    self.urlEditing = YES;
    self.urlField.stringValue = self.invalidURLDraft ?: (self.fullURLString ?: @"");
    NSText *editor = self.urlField.currentEditor;
    if (editor) [editor selectAll:nil];
    [self updateURLBoxAppearance];
}

- (void)controlTextDidChange:(NSNotification *)notification {
    if (notification.object != self.urlField) return;
    if (self.invalidURLDraft) {
        self.invalidURLDraft = nil;
    }
}

- (void)controlTextDidEndEditing:(NSNotification *)notification {
    if (notification.object != self.urlField) return;
    NSNumber *movement = notification.userInfo[@"NSTextMovement"];
    if (self.keepingInvalidURL || (movement && movement.integerValue == NSTextMovementReturn)) {
        return;
    }
    self.invalidURLDraft = nil;
    self.urlEditing = NO;
    [self updateURLBoxAppearance];
    [self refreshURLDisplay];
}

- (NSString *)textForBannerReason:(MWRelayBannerReason)reason {
    switch (reason) {
        case MWRelayBannerReasonVerify:
            return self.verifyHintText.length > 0 ? self.verifyHintText : @"Finish verification, then click Extract.";
        case MWRelayBannerReasonInvalidURL:
            return self.invalidURLText.length > 0 ? self.invalidURLText : @"Enter a valid http or https address.";
        case MWRelayBannerReasonExtractFailed:
            return self.extractFailedText.length > 0 ? self.extractFailedText : @"Couldn't read this page. Try again after it loads.";
        case MWRelayBannerReasonExtractEmpty:
            return self.extractEmptyText.length > 0 ? self.extractEmptyText : @"This page has no content to extract.";
        case MWRelayBannerReasonExtractTooLarge:
            return self.extractTooLargeText.length > 0 ? self.extractTooLargeText : @"This page is over the 50 MiB limit.";
        case MWRelayBannerReasonNone:
        default:
            return @"";
    }
}

- (void)updateBannerAppearance {
    BOOL dark = [self isDarkAppearance];
    if (self.bannerKind == MWRelayBannerError) {
        NSColor *bg = dark
            ? [NSColor colorWithSRGBRed:0x2c / 255.0 green:0x15 / 255.0 blue:0x17 / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xfe / 255.0 green:0xf2 / 255.0 blue:0xf2 / 255.0 alpha:1.0];
        NSColor *sep = dark
            ? [NSColor colorWithSRGBRed:0x5c / 255.0 green:0x22 / 255.0 blue:0x26 / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xfe / 255.0 green:0xca / 255.0 blue:0xca / 255.0 alpha:1.0];
        NSColor *fg = dark
            ? [NSColor colorWithSRGBRed:0xfc / 255.0 green:0xa5 / 255.0 blue:0xa5 / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0x99 / 255.0 green:0x1b / 255.0 blue:0x1b / 255.0 alpha:1.0];
        NSColor *iconTint = dark
            ? [NSColor colorWithSRGBRed:0xf8 / 255.0 green:0x71 / 255.0 blue:0x71 / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xb9 / 255.0 green:0x1c / 255.0 blue:0x1c / 255.0 alpha:1.0];
        self.bannerView.layer.backgroundColor = bg.CGColor;
        self.bannerSep.layer.backgroundColor = sep.CGColor;
        self.bannerLabel.textColor = fg;
        if (@available(macOS 11.0, *)) {
            NSImage *img = [NSImage imageWithSystemSymbolName:@"exclamationmark.triangle" accessibilityDescription:self.bannerLabel.stringValue];
            NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:12.5 weight:NSFontWeightMedium];
            self.bannerIcon.image = img ? ([img imageWithSymbolConfiguration:cfg] ?: img) : nil;
            self.bannerIcon.contentTintColor = iconTint;
            self.bannerIcon.hidden = (self.bannerIcon.image == nil);
        } else {
            self.bannerIcon.hidden = YES;
        }
    } else {
        NSColor *bg = dark
            ? [NSColor colorWithSRGBRed:0x18 / 255.0 green:0x18 / 255.0 blue:0x1b / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xf4 / 255.0 green:0xf4 / 255.0 blue:0xf5 / 255.0 alpha:1.0];
        NSColor *sep = dark
            ? [NSColor colorWithSRGBRed:0x27 / 255.0 green:0x27 / 255.0 blue:0x2a / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0xe4 / 255.0 green:0xe4 / 255.0 blue:0xe7 / 255.0 alpha:1.0];
        NSColor *fg = dark
            ? [NSColor colorWithSRGBRed:0xf4 / 255.0 green:0xf4 / 255.0 blue:0xf5 / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0x27 / 255.0 green:0x27 / 255.0 blue:0x2a / 255.0 alpha:1.0];
        NSColor *iconTint = dark
            ? [NSColor colorWithSRGBRed:0xa1 / 255.0 green:0xa1 / 255.0 blue:0xaa / 255.0 alpha:1.0]
            : [NSColor colorWithSRGBRed:0x52 / 255.0 green:0x52 / 255.0 blue:0x5b / 255.0 alpha:1.0];
        self.bannerView.layer.backgroundColor = bg.CGColor;
        self.bannerSep.layer.backgroundColor = sep.CGColor;
        self.bannerLabel.textColor = fg;
        if (@available(macOS 11.0, *)) {
            NSImage *img = [NSImage imageWithSystemSymbolName:@"info.circle" accessibilityDescription:self.bannerLabel.stringValue];
            NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:12.5 weight:NSFontWeightMedium];
            self.bannerIcon.image = img ? ([img imageWithSymbolConfiguration:cfg] ?: img) : nil;
            self.bannerIcon.contentTintColor = iconTint;
            self.bannerIcon.hidden = (self.bannerIcon.image == nil);
        } else {
            self.bannerIcon.hidden = YES;
        }
    }
}

- (void)showBannerForReason:(MWRelayBannerReason)reason {
    if (reason == MWRelayBannerReasonNone) {
        [self clearBanner];
        return;
    }
    self.bannerReason = reason;
    self.bannerKind = (reason == MWRelayBannerReasonVerify) ? MWRelayBannerInfo : MWRelayBannerError;
    NSString *msg = [self textForBannerReason:reason];
    self.bannerLabel.stringValue = msg;
    self.bannerLabel.toolTip = msg;
    self.bannerView.hidden = NO;
    [self updateBannerAppearance];
    [self layoutSubcontrols];
}

- (void)clearBanner {
    self.bannerReason = MWRelayBannerReasonNone;
    self.bannerKind = MWRelayBannerNone;
    self.bannerLabel.stringValue = @"";
    self.bannerLabel.toolTip = @"";
    if (!self.bannerView.hidden) {
        self.bannerView.hidden = YES;
        [self layoutSubcontrols];
    }
}

- (void)clearTransientErrorBanner {
    if (self.bannerKind == MWRelayBannerError) {
        if (self.verificationPending) {
            [self showBannerForReason:MWRelayBannerReasonVerify];
        } else {
            [self clearBanner];
        }
    }
}

- (void)updateAppearanceColors {
    BOOL dark = [self isDarkAppearance];
    NSColor *bg = dark
        ? [NSColor colorWithSRGBRed:0x09 / 255.0 green:0x09 / 255.0 blue:0x0b / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xfa / 255.0 green:0xfa / 255.0 blue:0xfa / 255.0 alpha:1.0];
    NSColor *sepColor = dark
        ? [NSColor colorWithSRGBRed:0x27 / 255.0 green:0x27 / 255.0 blue:0x2a / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xe4 / 255.0 green:0xe4 / 255.0 blue:0xe7 / 255.0 alpha:1.0];
    self.paneView.layer.backgroundColor = bg.CGColor;
    self.toolbarView.layer.backgroundColor = bg.CGColor;
    self.toolbarSep.layer.backgroundColor = sepColor.CGColor;
    [self updateBannerAppearance];
    [self updateURLBoxAppearance];
    [self updateExtractButtonState];
}

- (CGFloat)extractButtonWidth {
    NSString *title = self.extracting
        ? (self.extractingLabel.length > 0 ? self.extractingLabel : @"Extracting\u2026")
        : (self.extractShortLabel.length > 0 ? self.extractShortLabel : @"Extract");
    NSSize sz = [title sizeWithAttributes:@{ NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightMedium] }];
    CGFloat w = ceil(sz.width) + 34.0; /* 10px left + 12px glyph + 4px gap + 8px right */
    if (w < 68.0) w = 68.0;
    if (w > 128.0) w = 128.0;
    return w;
}

- (void)layoutSubcontrols {
    NSRect bounds = self.paneView.bounds;
    const CGFloat barH = 44.0;
    const CGFloat bannerH = self.bannerView.hidden ? 0.0 : 32.0;
    CGFloat w = bounds.size.width;
    CGFloat h = bounds.size.height;
    self.toolbarView.frame = NSMakeRect(0, MAX(0, h - barH), w, barH);
    self.toolbarSep.frame = NSMakeRect(0, 0, w, 1.0);
    if (bannerH > 0.0) {
        self.bannerView.frame = NSMakeRect(0, MAX(0, h - barH - bannerH), w, bannerH);
        self.bannerSep.frame = NSMakeRect(0, 0, w, 1.0);
        const CGFloat iconSize = 14.0;
        CGFloat iconY = floor((bannerH - 1.0 - iconSize) / 2.0) + 1.0;
        self.bannerIcon.frame = NSMakeRect(12.0, iconY, iconSize, iconSize);
        CGFloat labelX = self.bannerIcon.hidden ? 12.0 : 32.0;
        CGFloat labelH = MIN(bannerH - 4.0, MAX(16.0, ceil(self.bannerLabel.fittingSize.height)));
        CGFloat labelY = floor((bannerH - 1.0 - labelH) / 2.0) + 1.0;
        self.bannerLabel.frame = NSMakeRect(labelX, labelY, MAX(0.0, w - labelX - 12.0), labelH);
    } else {
        self.bannerView.frame = NSMakeRect(0, MAX(0, h - barH), w, 0.0);
    }
    self.webView.frame = NSMakeRect(0, 0, w, MAX(0, h - barH - bannerH));

    self.backButton.frame = NSMakeRect(8, 8, 28, 28);
    self.forwardButton.frame = NSMakeRect(36, 8, 28, 28);
    self.reloadButton.frame = NSMakeRect(64, 8, 28, 28);

    CGFloat rightEdge = w - 8.0;
    self.closeButton.frame = NSMakeRect(rightEdge - 28.0, 8, 28, 28);
    rightEdge -= 30.0;

    self.moreButton.frame = NSMakeRect(rightEdge - 28.0, 8, 28, 28);
    rightEdge -= 34.0;

    CGFloat extractW = [self extractButtonWidth];
    self.extractButton.frame = NSMakeRect(rightEdge - extractW, 8, extractW, 28);
    rightEdge -= (extractW + 8.0);

    CGFloat fieldX = 98.0;
    CGFloat boxW = MAX(80.0, rightEdge - fieldX);
    self.urlBox.frame = NSMakeRect(fieldX, 8, boxW, 28);
    self.urlField.frame = NSMakeRect(10, 5, MAX(40.0, boxW - 20.0), 18);
    [self applyAutoFitZoom];
}

- (BOOL)isAllowedWebURL:(NSURL *)url {
    if (!url) return NO;
    NSString *scheme = url.scheme.lowercaseString;
    if (![scheme isEqualToString:@"http"] && ![scheme isEqualToString:@"https"]) return NO;
    return url.host.length > 0;
}

- (void)updateExtractButtonState {
    BOOL hasWebPage = [self isAllowedWebURL:self.webView.URL];
    BOOL enabled = (!self.extracting && !self.loading && hasWebPage);
    self.extractButton.enabled = enabled;
    BOOL dark = [self isDarkAppearance];
    NSColor *bgColor = dark
        ? [NSColor colorWithSRGBRed:0xfa / 255.0 green:0xfa / 255.0 blue:0xfa / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0x18 / 255.0 green:0x18 / 255.0 blue:0x1b / 255.0 alpha:1.0];
    NSColor *fgColor = dark
        ? [NSColor colorWithSRGBRed:0x18 / 255.0 green:0x18 / 255.0 blue:0x1b / 255.0 alpha:1.0]
        : [NSColor colorWithSRGBRed:0xff / 255.0 green:0xff / 255.0 blue:0xff / 255.0 alpha:1.0];
    self.extractButton.layer.backgroundColor = bgColor.CGColor;
    self.extractButton.alphaValue = enabled ? 1.0 : 0.38;

    NSString *title = self.extracting
        ? (self.extractingLabel.length > 0 ? self.extractingLabel : @"Extracting\u2026")
        : (self.extractShortLabel.length > 0 ? self.extractShortLabel : @"Extract");
    NSString *tip = self.extracting
        ? title
        : (self.extractLabel.length > 0 ? self.extractLabel : @"Extract Current Page");
    self.extractButton.toolTip = tip;

    NSMutableParagraphStyle *para = [[NSMutableParagraphStyle alloc] init];
    para.alignment = NSTextAlignmentCenter;
    self.extractButton.attributedTitle = [[NSAttributedString alloc] initWithString:title attributes:@{
        NSFontAttributeName: [NSFont systemFontOfSize:12.0 weight:NSFontWeightMedium],
        NSForegroundColorAttributeName: fgColor,
        NSParagraphStyleAttributeName: para,
    }];

    if (@available(macOS 11.0, *)) {
        NSString *sym = self.extracting ? @"ellipsis.circle" : @"arrow.down.doc";
        NSImage *img = [NSImage imageWithSystemSymbolName:sym accessibilityDescription:tip];
        if (img) {
            NSImageSymbolConfiguration *cfg = [NSImageSymbolConfiguration configurationWithPointSize:11.5 weight:NSFontWeightMedium];
            self.extractButton.image = [img imageWithSymbolConfiguration:cfg] ?: img;
            self.extractButton.contentTintColor = fgColor;
        }
    }
    [self layoutSubcontrols];
}

- (void)applyTexts:(const mw_texts_t *)texts {
    if (!texts) return;
    self.extractLabel = [NSString stringWithUTF8String:texts->relay_extract ?: "Extract Current Page"];
    self.extractShortLabel = [NSString stringWithUTF8String:texts->relay_extract_short ?: "Extract"];
    self.extractingLabel = [NSString stringWithUTF8String:texts->relay_extracting ?: "Extracting\xE2\x80\xA6"];
    self.importCookiesLabel = [NSString stringWithUTF8String:texts->relay_import_cookies ?: "Import Cookies"];
    self.openExternalLabel = [NSString stringWithUTF8String:texts->relay_open_external ?: "Open in System Browser"];
    self.verifyHintText = [NSString stringWithUTF8String:texts->relay_verify_hint ?: "Finish verification, then click Extract."];
    self.invalidURLText = [NSString stringWithUTF8String:texts->relay_invalid_url ?: "Enter a valid http or https address."];
    self.extractFailedText = [NSString stringWithUTF8String:texts->relay_extract_failed ?: "Couldn't read this page. Try again after it loads."];
    self.extractEmptyText = [NSString stringWithUTF8String:texts->relay_extract_empty ?: "This page has no content to extract."];
    self.extractTooLargeText = [NSString stringWithUTF8String:texts->relay_extract_too_large ?: "This page is over the 50 MiB limit."];
    self.backButton.toolTip = [NSString stringWithUTF8String:texts->relay_back ?: "Back"];
    self.forwardButton.toolTip = [NSString stringWithUTF8String:texts->relay_forward ?: "Forward"];
    self.reloadButton.toolTip = [NSString stringWithUTF8String:texts->relay_reload ?: "Reload"];
    self.moreButton.toolTip = [NSString stringWithUTF8String:texts->relay_more ?: "More Actions"];
    self.closeButton.toolTip = [NSString stringWithUTF8String:texts->relay_close ?: "Close Browser Pane"];
    if (self.bannerReason != MWRelayBannerReasonNone) {
        NSString *msg = [self textForBannerReason:self.bannerReason];
        self.bannerLabel.stringValue = msg;
        self.bannerLabel.toolTip = msg;
    }
    [self updateExtractButtonState];
}

- (void)emitRelayState:(NSString *)phase
                  code:(NSString *)code
                   url:(NSString *)url
           closeReason:(NSString *)closeReason
                 error:(NSString *)errorMsg {
    NSMutableDictionary *payload = [NSMutableDictionary dictionary];
    payload[@"phase"] = phase ?: @"";
    payload[@"navGen"] = @(self.navGen);
    if (self.currentOperationId.length > 0) payload[@"operationId"] = self.currentOperationId;
    if (self.currentIntent.length > 0) payload[@"intent"] = self.currentIntent;
    if (code.length > 0) payload[@"code"] = code;
    if (url.length > 0) payload[@"url"] = url;
    if (closeReason.length > 0) payload[@"closeReason"] = closeReason;
    if (errorMsg.length > 0) payload[@"error"] = errorMsg;
    [self.owner dispatchWebEvent:@"markitai:relay-state" payload:payload];
}

- (void)prepareOperationId:(NSString *)operationId
                    intent:(NSString *)intent
                    reason:(NSString *)reason
                     texts:(const mw_texts_t *)texts {
    [self applyTexts:texts];
    self.navGen += 1;
    self.extracting = NO;
    self.invalidURLDraft = nil;
    self.keepingInvalidURL = NO;
    self.currentOperationId = [operationId copy] ?: @"";
    self.currentIntent = (intent.length > 0) ? [intent copy] : @"browse";
    self.verificationPending = [reason isEqualToString:@"verification_required"];
    if (self.verificationPending) {
        [self showBannerForReason:MWRelayBannerReasonVerify];
    } else {
        [self clearBanner];
    }
}

- (void)loadPreparedURL:(NSURL *)url {
    if (url && [self isAllowedWebURL:url]) {
        self.loading = YES;
        self.fullURLString = url.absoluteString ?: @"";
        [self refreshURLDisplay];
        self.activeNavigation = [self.webView loadRequest:[NSURLRequest requestWithURL:url]];
        [self emitRelayState:@"navigating" code:nil url:url.absoluteString closeReason:nil error:nil];
    } else if (!self.webView.isLoading) {
        self.loading = NO;
    }
    [self updateExtractButtonState];
}

- (void)resetPage {
    self.navGen += 1;
    self.extracting = NO;
    self.loading = NO;
    self.naturalPageWidth = 0.0;
    self.userAdjustedZoom = NO;
    self.verificationPending = NO;
    self.invalidURLDraft = nil;
    self.keepingInvalidURL = NO;
    self.currentOperationId = @"";
    self.currentIntent = @"browse";
    self.activeNavigation = nil;
    self.urlEditing = NO;
    self.fullURLString = @"";
    [self clearBanner];
    if (@available(macOS 11.0, *)) {
        self.webView.pageZoom = 1.0;
    }
    [self.webView stopLoading];
    [self.webView loadHTMLString:@"" baseURL:nil];
    [self refreshURLDisplay];
    [self updateExtractButtonState];
}

- (void)reloadIfMatchingDomains:(NSArray<NSString *> *)domains {
    if (!self.owner.relayPaneOpen || domains.count == 0) return;
    NSURL *cur = self.webView.URL;
    if (![self isAllowedWebURL:cur] || cur.host.length == 0) return;
    for (NSString *dom in domains) {
        if (mw_host_matches_domain(cur.host, dom)) {
            [self.webView reload];
            return;
        }
    }
}

- (void)syncNavButtons {
    self.backButton.enabled = self.webView.canGoBack;
    self.forwardButton.enabled = self.webView.canGoForward;
    if ([self isAllowedWebURL:self.webView.URL]) {
        self.fullURLString = self.webView.URL.absoluteString ?: @"";
        [self refreshURLDisplay];
    }
    [self updateExtractButtonState];
}

- (void)goBack:(id)sender { (void)sender; [self.webView goBack]; }
- (void)goForward:(id)sender { (void)sender; [self.webView goForward]; }
- (void)reloadPage:(id)sender { (void)sender; [self.webView reload]; }
- (void)closePane:(id)sender { (void)sender; [self.owner closeRelayPaneWithReason:@"user"]; }

- (void)openMoreMenu:(id)sender {
    (void)sender;
    NSMenu *menu = [[NSMenu alloc] init];
    menu.autoenablesItems = NO;

    NSString *cookieTitle = self.importCookiesLabel.length > 0 ? self.importCookiesLabel : @"Import Cookies";
    NSMenuItem *cookieItem = [[NSMenuItem alloc] initWithTitle:cookieTitle action:@selector(importCookies:) keyEquivalent:@""];
    cookieItem.target = self;
    cookieItem.enabled = YES;
    if (@available(macOS 11.0, *)) {
        cookieItem.image = [NSImage imageWithSystemSymbolName:@"key.horizontal" accessibilityDescription:cookieTitle];
    }
    [menu addItem:cookieItem];

    NSString *extTitle = self.openExternalLabel.length > 0 ? self.openExternalLabel : @"Open in System Browser";
    NSMenuItem *extItem = [[NSMenuItem alloc] initWithTitle:extTitle action:@selector(openInSystemBrowser:) keyEquivalent:@""];
    extItem.target = self;
    extItem.enabled = [self isAllowedWebURL:self.webView.URL];
    if (@available(macOS 11.0, *)) {
        extItem.image = [NSImage imageWithSystemSymbolName:@"arrow.up.right.square" accessibilityDescription:extTitle];
    }
    [menu addItem:extItem];

    [menu popUpMenuPositioningItem:nil atLocation:NSMakePoint(0, -4) inView:self.moreButton];
}

- (void)openInSystemBrowser:(id)sender {
    (void)sender;
    NSURL *u = self.webView.URL;
    if (![self isAllowedWebURL:u]) return;
    [[NSWorkspace sharedWorkspace] openURL:u];
}

- (void)importCookies:(id)sender {
    (void)sender;
    NSString *host = [self isAllowedWebURL:self.webView.URL] ? self.webView.URL.host : nil;
    NSString *base = host.length > 0 ? mw_cookie_base_domain(host) : nil;
    [self.owner openCookieImportForDomain:base];
}

- (void)navigateFromField:(id)sender {
    (void)sender;
    NSString *typed = self.urlField.stringValue ?: @"";
    NSURL *u = mw_parse_relay_field_url(typed);
    if (!u || ![self isAllowedWebURL:u]) {
        self.invalidURLDraft = typed;
        self.keepingInvalidURL = YES;
        self.urlEditing = YES;
        self.urlField.stringValue = typed;
        [self updateURLBoxAppearance];
        [self showBannerForReason:MWRelayBannerReasonInvalidURL];
        [self emitRelayState:@"failed"
                        code:@"invalid_url"
                         url:nil
                 closeReason:nil
                       error:self.invalidURLText];
        if (self.owner.window) {
            [self.owner.window makeFirstResponder:self.urlField];
        }
        NSText *editor = self.urlField.currentEditor;
        if (editor) {
            editor.string = typed;
            [editor selectAll:nil];
        }
        __weak typeof(self) weakSelf = self;
        dispatch_async(dispatch_get_main_queue(), ^{
            MWRelayController *s = weakSelf;
            if (!s || !s.keepingInvalidURL) return;
            s.keepingInvalidURL = NO;
            if (s.owner.window && s.owner.relayPaneOpen) {
                NSString *draft = s.invalidURLDraft ?: @"";
                s.urlField.stringValue = draft;
                [s.owner.window makeFirstResponder:s.urlField];
                NSText *ed = s.urlField.currentEditor;
                if (ed) {
                    ed.string = draft;
                    [ed selectAll:nil];
                }
                s.urlEditing = YES;
                [s updateURLBoxAppearance];
            }
        });
        return;
    }

    self.invalidURLDraft = nil;
    self.keepingInvalidURL = NO;
    self.verificationPending = NO;
    [self clearBanner];
    if ([self.currentIntent isEqualToString:@"retry"] && self.currentOperationId.length > 0) {
        [self emitRelayState:@"closed" code:nil url:nil closeReason:@"replaced" error:nil];
        self.currentOperationId = @"";
        self.currentIntent = @"browse";
    }
    self.fullURLString = u.absoluteString ?: typed;
    self.urlEditing = NO;
    [self updateURLBoxAppearance];
    [self refreshURLDisplay];
    [self.owner.window makeFirstResponder:self.webView];
    self.activeNavigation = [self.webView loadRequest:[NSURLRequest requestWithURL:u]];
}

- (void)handleExtractResult:(id)result
                      error:(NSError *)error
                        gen:(NSUInteger)gen
                       opId:(NSString *)opId
                     intent:(NSString *)intent
                   startUrl:(NSString *)startUrl {
    if (self.navGen != gen) return;
    self.extracting = NO;
    [self updateExtractButtonState];
    NSURL *nativeURL = self.webView.URL;
    NSString *url = ([self isAllowedWebURL:nativeURL] && nativeURL.absoluteString.length > 0)
        ? nativeURL.absoluteString
        : @"";
    NSString *reportUrl = url.length > 0 ? url : startUrl;
    if (error || ![result isKindOfClass:[NSDictionary class]]) {
        [self showBannerForReason:MWRelayBannerReasonExtractFailed];
        [self emitRelayState:@"failed"
                        code:@"extract_failed"
                         url:reportUrl
                 closeReason:nil
                       error:(error.localizedDescription ?: self.extractFailedText)];
        return;
    }
    NSDictionary *raw = (NSDictionary *)result;
    NSString *html = [raw[@"html"] isKindOfClass:[NSString class]] ? raw[@"html"] : @"";
    NSString *title = [raw[@"title"] isKindOfClass:[NSString class]] ? raw[@"title"] : @"";
    NSUInteger utf8Bytes = [html lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    if (utf8Bytes > 50UL * 1024UL * 1024UL) {
        [self showBannerForReason:MWRelayBannerReasonExtractTooLarge];
        [self emitRelayState:@"failed"
                        code:@"too_large"
                         url:reportUrl
                 closeReason:nil
                       error:self.extractTooLargeText];
        return;
    }
    if (url.length == 0 || utf8Bytes == 0 || !mw_string_has_non_whitespace(html)) {
        [self showBannerForReason:MWRelayBannerReasonExtractEmpty];
        [self emitRelayState:@"failed"
                        code:@"empty"
                         url:reportUrl
                 closeReason:nil
                       error:self.extractEmptyText];
        return;
    }
    self.verificationPending = NO;
    [self clearBanner];
    NSMutableDictionary *sanitized = [NSMutableDictionary dictionaryWithDictionary:@{
        @"url": url,
        @"title": title,
        @"html": html,
        @"navGen": @(gen),
        @"intent": intent,
    }];
    if (opId.length > 0) {
        sanitized[@"operationId"] = opId;
    }
    [self.owner deliverRelayCapture:sanitized];
    [self.owner closeRelayPaneWithReason:@"extracted"];
}

- (void)extractCurrentPage:(id)sender {
    (void)sender;
    if (self.extracting || self.loading || ![self isAllowedWebURL:self.webView.URL]) return;
    [self clearTransientErrorBanner];
    self.extracting = YES;
    [self updateExtractButtonState];
    NSString *startUrl = self.webView.URL.absoluteString ?: @"";
    [self emitRelayState:@"extracting" code:nil url:startUrl closeReason:nil error:nil];
    NSUInteger gen = self.navGen;
    NSString *opId = [self.currentOperationId copy] ?: @"";
    NSString *intent = [self.currentIntent copy] ?: @"browse";
    __weak typeof(self) weakSelf = self;
    void (^handleResult)(id, NSError *) = ^(id result, NSError *error) {
        MWRelayController *strongSelf = weakSelf;
        if (!strongSelf) return;
        [strongSelf handleExtractResult:result error:error gen:gen opId:opId intent:intent startUrl:startUrl];
    };
    if (@available(macOS 11.0, *)) {
        [self.webView evaluateJavaScript:MWRelayExtractJS
                                 inFrame:nil
                          inContentWorld:[WKContentWorld defaultClientWorld]
                       completionHandler:handleResult];
    } else {
        [self.webView evaluateJavaScript:MWRelayExtractJS completionHandler:handleResult];
    }
}

- (void)webView:(WKWebView *)webView
decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction
decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    decisionHandler(mw_allow_relay_navigation(navigationAction)
                        ? WKNavigationActionPolicyAllow
                        : WKNavigationActionPolicyCancel);
}

- (void)webView:(WKWebView *)webView didStartProvisionalNavigation:(WKNavigation *)navigation {
    (void)webView;
    if (!self.owner.relayPaneOpen) return;
    self.activeNavigation = navigation;
    self.navGen += 1;
    self.extracting = NO;
    self.loading = YES;
    self.naturalPageWidth = 0.0;
    self.userAdjustedZoom = NO;
    [self clearTransientErrorBanner];
    if (@available(macOS 11.0, *)) {
        self.webView.pageZoom = 1.0;
    }
    [self syncNavButtons];
}

- (void)webView:(WKWebView *)webView didCommitNavigation:(WKNavigation *)navigation {
    (void)webView;
    if (!self.owner.relayPaneOpen) return;
    if (self.activeNavigation && navigation != self.activeNavigation) return;
    [self syncNavButtons];
}

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    (void)webView;
    if (!self.owner.relayPaneOpen) return;
    if (self.activeNavigation && navigation != self.activeNavigation) return;
    self.loading = NO;
    [self syncNavButtons];
    [self scheduleAutoFitChecks];
    if ([self isAllowedWebURL:self.webView.URL]) {
        [self emitRelayState:@"loaded" code:nil url:self.webView.URL.absoluteString closeReason:nil error:nil];
    }
}

- (void)webView:(WKWebView *)webView didFailNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    (void)webView;
    if (!self.owner.relayPaneOpen) return;
    if (self.activeNavigation && navigation != self.activeNavigation) return;
    if (error.code == NSURLErrorCancelled) return;
    self.loading = NO;
    [self syncNavButtons];
    NSString *failUrl = self.webView.URL.absoluteString.length > 0 ? self.webView.URL.absoluteString : self.fullURLString;
    [self emitRelayState:@"failed" code:@"navigation_failed" url:failUrl closeReason:nil error:error.localizedDescription];
}

- (void)webView:(WKWebView *)webView didFailProvisionalNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    (void)webView;
    if (!self.owner.relayPaneOpen) return;
    if (self.activeNavigation && navigation != self.activeNavigation) return;
    if (error.code == NSURLErrorCancelled) return;
    self.loading = NO;
    [self syncNavButtons];
    NSString *failUrl = self.webView.URL.absoluteString.length > 0 ? self.webView.URL.absoluteString : self.fullURLString;
    [self emitRelayState:@"failed" code:@"navigation_failed" url:failUrl closeReason:nil error:error.localizedDescription];
}

- (void)webView:(WKWebView *)webView
runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters
initiatedByFrame:(WKFrameInfo *)frame
completionHandler:(void (^)(NSArray<NSURL *> * _Nullable URLs))completionHandler {
    (void)webView;
    (void)frame;
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseDirectories = parameters.allowsDirectories;
    panel.canChooseFiles = !parameters.allowsDirectories;
    panel.allowsMultipleSelection = parameters.allowsMultipleSelection;
    panel.resolvesAliases = YES;
    NSWindow *host = self.owner.window;
    if (host && !host.attachedSheet) {
        [panel beginSheetModalForWindow:host completionHandler:^(NSModalResponse result) {
            completionHandler(result == NSModalResponseOK ? panel.URLs : nil);
        }];
    } else {
        NSModalResponse result = [panel runModal];
        completionHandler(result == NSModalResponseOK ? panel.URLs : nil);
    }
}

- (WKWebView *)webView:(WKWebView *)webView
createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
   forNavigationAction:(WKNavigationAction *)navigationAction
        windowFeatures:(WKWindowFeatures *)windowFeatures {
    (void)configuration; (void)windowFeatures;
    NSURL *u = navigationAction.request.URL;
    if ([self isAllowedWebURL:u]) {
        [webView loadRequest:navigationAction.request];
    }
    return nil;
}

@end

/* ---- Background Persistent-Session Capture (shares mw_shared_relay_data_store) ---- */
@interface MWSilentRelayCapture : NSObject <WKNavigationDelegate, WKUIDelegate>
@property (nonatomic, copy) NSString *requestId;
@property (nonatomic, strong) NSURL *targetURL;
@property (nonatomic, strong) WKWebView *webView;
@property (nonatomic, copy) void (^completion)(NSDictionary *result);
@property (nonatomic, assign) BOOL finished;
@property (nonatomic, assign) NSInteger settleTries;
@property (nonatomic, assign) NSInteger lastTextLen;
@property (nonatomic, assign) NSInteger lastHttpStatus;
@property (nonatomic, assign) NSUInteger navSeq;
- (instancetype)initWithRequestId:(NSString *)requestId
                              url:(NSURL *)url
                       completion:(void (^)(NSDictionary *result))completion;
- (void)start;
- (void)cancel;
@end

@implementation MWSilentRelayCapture

- (instancetype)initWithRequestId:(NSString *)requestId
                              url:(NSURL *)url
                       completion:(void (^)(NSDictionary *result))completion {
    self = [super init];
    if (!self) return nil;
    _requestId = [requestId copy];
    _targetURL = url;
    _completion = [completion copy];

    WKWebViewConfiguration *wcfg = [[WKWebViewConfiguration alloc] init];
    mw_relay_configure_webview_config(wcfg);

    WKWebView *wv = [[WKWebView alloc] initWithFrame:NSMakeRect(0, 0, 1280, 900) configuration:wcfg];
    wv.navigationDelegate = self;
    wv.UIDelegate = self;
    _webView = wv;
    return self;
}

- (void)finishWithPayload:(NSDictionary *)payload {
    if (self.finished) return;
    self.finished = YES;
    [self.webView stopLoading];
    self.webView.navigationDelegate = nil;
    self.webView.UIDelegate = nil;
    self.webView = nil;
    void (^cb)(NSDictionary *) = self.completion;
    self.completion = nil;
    if (cb) cb(payload);
}

- (void)cancel {
    [self finishWithPayload:@{
        @"requestId": self.requestId ?: @"",
        @"ok": @NO,
        @"reason": @"cancelled",
        @"url": self.targetURL.absoluteString ?: @"",
    }];
}

- (void)start {
    __weak typeof(self) weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(25 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        MWSilentRelayCapture *s = weakSelf;
        if (!s || s.finished) return;
        [s finishWithPayload:@{
            @"requestId": s.requestId ?: @"",
            @"ok": @NO,
            @"reason": @"timeout",
            @"url": s.targetURL.absoluteString ?: @"",
        }];
    });
    [self.webView loadRequest:[NSURLRequest requestWithURL:self.targetURL]];
}

- (void)extractNowForNav:(NSUInteger)seq {
    if (self.finished || !self.webView || self.navSeq != seq) return;
    __weak typeof(self) weakSelf = self;
    void (^done)(id, NSError *) = ^(id result, NSError *error) {
        MWSilentRelayCapture *s = weakSelf;
        if (!s || s.finished || s.navSeq != seq) return;
        if (error || ![result isKindOfClass:[NSDictionary class]]) {
            [s finishWithPayload:@{
                @"requestId": s.requestId ?: @"",
                @"ok": @NO,
                @"reason": @"extract_failed",
                @"url": s.targetURL.absoluteString ?: @"",
            }];
            return;
        }
        NSDictionary *raw = (NSDictionary *)result;
        NSString *html = [raw[@"html"] isKindOfClass:[NSString class]] ? raw[@"html"] : @"";
        NSString *title = [raw[@"title"] isKindOfClass:[NSString class]] ? raw[@"title"] : @"";
        NSURL *cur = s.webView.URL;
        NSString *scheme = cur.scheme.lowercaseString;
        NSString *finalUrl = (cur && ([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"]))
            ? cur.absoluteString
            : (s.targetURL.absoluteString ?: @"");
        NSUInteger utf8Bytes = [html lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
        if (utf8Bytes > 50UL * 1024UL * 1024UL) {
            [s finishWithPayload:@{
                @"requestId": s.requestId ?: @"",
                @"ok": @NO,
                @"reason": @"too_large",
                @"url": finalUrl,
            }];
            return;
        }
        if (utf8Bytes == 0 || !mw_string_has_non_whitespace(html)) {
            [s finishWithPayload:@{
                @"requestId": s.requestId ?: @"",
                @"ok": @NO,
                @"reason": @"empty",
                @"url": finalUrl,
            }];
            return;
        }
        [s finishWithPayload:@{
            @"requestId": s.requestId ?: @"",
            @"ok": @YES,
            @"url": finalUrl,
            @"title": title,
            @"html": html,
        }];
    };
    if (@available(macOS 11.0, *)) {
        [self.webView evaluateJavaScript:MWRelayExtractJS
                                 inFrame:nil
                          inContentWorld:[WKContentWorld defaultClientWorld]
                       completionHandler:done];
    } else {
        [self.webView evaluateJavaScript:MWRelayExtractJS completionHandler:done];
    }
}

- (void)pollSettleForNav:(NSUInteger)seq {
    if (self.finished || !self.webView || self.navSeq != seq) return;
    self.settleTries += 1;
    __weak typeof(self) weakSelf = self;
    void (^onProbe)(id, NSError *) = ^(id result, NSError *error) {
        MWSilentRelayCapture *s = weakSelf;
        if (!s || s.finished || s.navSeq != seq) return;
        if (error || ![result isKindOfClass:[NSDictionary class]]) {
            [s finishWithPayload:@{
                @"requestId": s.requestId ?: @"",
                @"ok": @NO,
                @"reason": @"probe_failed",
                @"url": s.targetURL.absoluteString ?: @"",
            }];
            return;
        }
        NSDictionary *info = (NSDictionary *)result;
        BOOL interactive = [info[@"interactiveCaptcha"] boolValue];
        NSInteger textLen = [info[@"textLen"] respondsToSelector:@selector(integerValue)] ? [info[@"textLen"] integerValue] : 0;
        BOOL httpBlocked = (s.lastHttpStatus == 403 || s.lastHttpStatus == 429 || s.lastHttpStatus == 503) && textLen < 800;

        /* Never wait out, solve, or bypass any captcha or anti-bot challenge in the background:
         * immediately stop and hand off to the user in the visible right-side browser pane. */
        if (interactive || httpBlocked) {
            [s finishWithPayload:@{
                @"requestId": s.requestId ?: @"",
                @"ok": @NO,
                @"reason": @"verification_required",
                @"url": s.targetURL.absoluteString ?: @"",
            }];
            return;
        }

        NSString *ready = [info[@"readyState"] isKindOfClass:[NSString class]] ? info[@"readyState"] : @"";
        BOOL hasRich = [info[@"hasRichContent"] boolValue];
        BOOL stable = (s.settleTries >= 2 && textLen >= 160 && textLen == s.lastTextLen);
        s.lastTextLen = textLen;
        if ([ready isEqualToString:@"complete"] && ((hasRich && textLen >= 120) || stable)) {
            [s extractNowForNav:seq];
            return;
        }
        if (s.settleTries >= 8) {
            if (textLen >= 120) {
                [s extractNowForNav:seq];
            } else {
                [s finishWithPayload:@{
                    @"requestId": s.requestId ?: @"",
                    @"ok": @NO,
                    @"reason": @"empty",
                    @"url": s.targetURL.absoluteString ?: @"",
                }];
            }
            return;
        }
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(350 * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
            [weakSelf pollSettleForNav:seq];
        });
    };
    if (@available(macOS 11.0, *)) {
        [self.webView evaluateJavaScript:MWSilentProbeJS
                                 inFrame:nil
                          inContentWorld:[WKContentWorld defaultClientWorld]
                       completionHandler:onProbe];
    } else {
        [self.webView evaluateJavaScript:MWSilentProbeJS completionHandler:onProbe];
    }
}

- (void)webView:(WKWebView *)webView
decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction
decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    decisionHandler(mw_allow_relay_navigation(navigationAction)
                        ? WKNavigationActionPolicyAllow
                        : WKNavigationActionPolicyCancel);
}

- (void)webView:(WKWebView *)webView
decidePolicyForNavigationResponse:(WKNavigationResponse *)navigationResponse
decisionHandler:(void (^)(WKNavigationResponsePolicy))decisionHandler {
    (void)webView;
    if (navigationResponse.isForMainFrame && [navigationResponse.response isKindOfClass:[NSHTTPURLResponse class]]) {
        self.lastHttpStatus = [(NSHTTPURLResponse *)navigationResponse.response statusCode];
    }
    decisionHandler(WKNavigationResponsePolicyAllow);
}

- (void)webView:(WKWebView *)webView didStartProvisionalNavigation:(WKNavigation *)navigation {
    (void)webView; (void)navigation;
    self.navSeq += 1;
    self.settleTries = 0;
    self.lastTextLen = 0;
    self.lastHttpStatus = 0;
}

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    (void)webView; (void)navigation;
    if (self.finished) return;
    NSUInteger seq = self.navSeq;
    __weak typeof(self) weakSelf = self;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(350 * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
        [weakSelf pollSettleForNav:seq];
    });
}

- (void)webView:(WKWebView *)webView didFailNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    (void)webView; (void)navigation;
    if (error.code == NSURLErrorCancelled) return;
    [self finishWithPayload:@{
        @"requestId": self.requestId ?: @"",
        @"ok": @NO,
        @"reason": @"navigation_failed",
        @"url": self.targetURL.absoluteString ?: @"",
    }];
}

- (void)webView:(WKWebView *)webView didFailProvisionalNavigation:(WKNavigation *)navigation withError:(NSError *)error {
    (void)webView; (void)navigation;
    if (error.code == NSURLErrorCancelled) return;
    [self finishWithPayload:@{
        @"requestId": self.requestId ?: @"",
        @"ok": @NO,
        @"reason": @"navigation_failed",
        @"url": self.targetURL.absoluteString ?: @"",
    }];
}

@end

static const mw_texts_t *cb_sidecar_texts(void *ctx) {
    MWAppController *self = (__bridge MWAppController *)ctx;
    return [self currentTexts];
}

static void cb_sidecar_show(const mw_phase_t *phase, void *ctx) {
    MWAppController *self = (__bridge MWAppController *)ctx;
    mw_phase_t copy = *phase;
    dispatch_async(dispatch_get_main_queue(), ^{
        [self showPhase:copy];
    });
}

static void cb_instance_cmd(mw_inst_cmd_t cmd, void *ctx) {
    MWAppController *self = (__bridge MWAppController *)ctx;
    dispatch_async(dispatch_get_main_queue(), ^{
        [self handleSecondInstanceCommand:cmd];
    });
}

static int cb_unfinished(void *ctx, int *out_n) {
    MWAppController *self = (__bridge MWAppController *)ctx;
    return [self unfinishedCount:out_n];
}

static mw_lang_t detect_first_preferred_lang(void) {
    CFArrayRef langs = CFLocaleCopyPreferredLanguages();
    mw_lang_t result = MW_LANG_EN;
    if (langs) {
        if (CFArrayGetCount(langs) > 0) {
            CFStringRef first = (CFStringRef)CFArrayGetValueAtIndex(langs, 0);
            if (first && CFGetTypeID(first) == CFStringGetTypeID()) {
                char buf[64];
                if (CFStringGetCString(first, buf, sizeof(buf), kCFStringEncodingUTF8)) {
                    result = mw_workbench_lang(buf);
                }
            }
        }
        CFRelease(langs);
    }
    return result;
}

static void persist_apple_language(const char *locale_tag) {
    if (!locale_tag || !locale_tag[0]) return;
    NSString *tag = [NSString stringWithUTF8String:locale_tag];
    NSArray<NSString *> *arr = @[ tag ];
    CFPreferencesSetValue(CFSTR("AppleLanguages"), (__bridge CFPropertyListRef)arr,
                          kCFPreferencesCurrentApplication, kCFPreferencesCurrentUser, kCFPreferencesAnyHost);
    CFPreferencesSynchronize(kCFPreferencesCurrentApplication, kCFPreferencesCurrentUser, kCFPreferencesAnyHost);
}

@implementation MWAppController

- (instancetype)initWithConfig:(const mw_macos_config_t *)cfg instance:(mw_instance_t *)inst {
    self = [super init];
    if (!self) return nil;
    _cfg = *cfg;
    _inst = inst;
    _activeDownloads = [NSMutableSet set];
    _downloadTargets = [NSMapTable strongToStrongObjectsMapTable];
    _memoryQueue = dispatch_queue_create("com.markitai.memory", DISPATCH_QUEUE_SERIAL);
    _quitWaitGroup = dispatch_group_create();
    atomic_store(&_waitingSidecarStop, false);

    char tok[MW_TOKEN_HEX_LEN + 1];
    if (!mw_new_token(tok)) {
        fprintf(stderr, "markitai: failed to generate random token\n");
        return nil;
    }
    snprintf(_openPrint, sizeof(_openPrint), "%s%s", MW_OPEN_PRINT_PREFIX, tok);

    _pageLang = detect_first_preferred_lang();
    atomic_store(&_choseLang, 0);
    atomic_store(&_activeLang, (int)_pageLang);
    mw_reports_init(&_reports);

    char mem_path[1100];
    snprintf(mem_path, sizeof(mem_path), "%s/web.json", _cfg.user_data_dir);
    mw_memory_open(&_memory, mem_path);
    _theme = mw_memory_get(&_memory).theme;

    return self;
}

- (int)unfinishedCount:(int *)outN {
    return mw_sidecar_unfinished(_sidecar, outN);
}

- (const mw_texts_t *)currentTexts {
    int lang = atomic_load(&_choseLang) ? atomic_load(&_activeLang) : (int)_pageLang;
    return mw_texts_for((mw_lang_t)lang);
}

- (NSColor *)defaultBackgroundColor {
    return [NSColor colorWithName:@"MarkitaiWebBg" dynamicProvider:^NSColor *(NSAppearance *appearance) {
        NSAppearanceName match = [appearance bestMatchFromAppearancesWithNames:@[
            NSAppearanceNameAqua, NSAppearanceNameDarkAqua
        ]];
        if ([match isEqualToString:NSAppearanceNameDarkAqua]) {
            return [NSColor colorWithSRGBRed:0x09 / 255.0 green:0x09 / 255.0 blue:0x0b / 255.0 alpha:1.0];
        }
        return [NSColor colorWithSRGBRed:0xfa / 255.0 green:0xfa / 255.0 blue:0xfa / 255.0 alpha:1.0];
    }];
}

- (void)applyTheme:(mw_theme_t)theme {
    _theme = theme;
    switch (theme) {
        case MW_THEME_LIGHT:
            NSApp.appearance = [NSAppearance appearanceNamed:NSAppearanceNameAqua];
            break;
        case MW_THEME_DARK:
            NSApp.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
            break;
        case MW_THEME_SYSTEM:
        default:
            NSApp.appearance = nil;
            break;
    }
    if (self.window) {
        self.window.backgroundColor = [self defaultBackgroundColor];
    }
    if (self.rootView) {
        [self.rootView updateAppearanceColors];
    }
    if (self.relayController) {
        [self.relayController updateAppearanceColors];
    }
}

- (void)buildMainMenu {
    const mw_texts_t *t = [self currentTexts];
    NSString *appName = [NSString stringWithUTF8String:_cfg.app_name];

    NSMenu *bar = [[NSMenu alloc] init];

    /* App menu */
    NSMenuItem *appItem = [[NSMenuItem alloc] init];
    [bar addItem:appItem];
    NSMenu *appMenu = [[NSMenu alloc] initWithTitle:appName];
    appItem.submenu = appMenu;

    char buf[256];
    snprintf(buf, sizeof(buf), t->menu_about_fmt, _cfg.app_name);
    [appMenu addItemWithTitle:[NSString stringWithUTF8String:buf]
                       action:@selector(orderFrontStandardAboutPanel:)
                keyEquivalent:@""];
    NSMenuItem *checkUpdates = [appMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_check_updates]
                                                  action:@selector(menuCheckForUpdates:)
                                           keyEquivalent:@""];
    checkUpdates.target = self;
    [appMenu addItem:[NSMenuItem separatorItem]];

    NSMenuItem *servicesItem = [appMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_services]
                                                  action:nil
                                           keyEquivalent:@""];
    NSMenu *servicesMenu = [[NSMenu alloc] initWithTitle:servicesItem.title];
    servicesItem.submenu = servicesMenu;
    NSApp.servicesMenu = servicesMenu;
    [appMenu addItem:[NSMenuItem separatorItem]];

    snprintf(buf, sizeof(buf), t->menu_hide_fmt, _cfg.app_name);
    [appMenu addItemWithTitle:[NSString stringWithUTF8String:buf]
                       action:@selector(hide:)
                keyEquivalent:@"h"];
    NSMenuItem *hideOthers = [appMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_hide_others]
                                                action:@selector(hideOtherApplications:)
                                         keyEquivalent:@"h"];
    hideOthers.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagOption;
    [appMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_show_all]
                       action:@selector(unhideAllApplications:)
                keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];

    snprintf(buf, sizeof(buf), t->menu_quit_fmt, _cfg.app_name);
    [appMenu addItemWithTitle:[NSString stringWithUTF8String:buf]
                       action:@selector(terminate:)
                keyEquivalent:@"q"];

    /* Edit menu */
    NSMenuItem *editItem = [[NSMenuItem alloc] init];
    [bar addItem:editItem];
    NSMenu *editMenu = [[NSMenu alloc] initWithTitle:[NSString stringWithUTF8String:t->menu_edit]];
    editItem.submenu = editMenu;
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_undo] action:@selector(undo:) keyEquivalent:@"z"];
    NSMenuItem *redoItem = [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_redo] action:@selector(redo:) keyEquivalent:@"Z"];
    redoItem.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagShift;
    [editMenu addItem:[NSMenuItem separatorItem]];
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_cut] action:@selector(cut:) keyEquivalent:@"x"];
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_copy] action:@selector(copy:) keyEquivalent:@"c"];
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_paste] action:@selector(paste:) keyEquivalent:@"v"];
    NSMenuItem *pasteMatch = [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_paste_match]
                                                 action:@selector(pasteAsPlainText:)
                                          keyEquivalent:@"V"];
    pasteMatch.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagOption | NSEventModifierFlagShift;
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_delete] action:@selector(delete:) keyEquivalent:@""];
    [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->ctx_select_all] action:@selector(selectAll:) keyEquivalent:@"a"];
    [editMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *findItem = [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_find]
                                               action:@selector(menuFind:)
                                        keyEquivalent:@"f"];
    findItem.target = self;
    NSMenuItem *findNext = [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_find_next]
                                               action:@selector(menuFindNext:)
                                        keyEquivalent:@"g"];
    findNext.target = self;
    NSMenuItem *findPrev = [editMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_find_prev]
                                               action:@selector(menuFindPrevious:)
                                        keyEquivalent:@"G"];
    findPrev.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagShift;
    findPrev.target = self;

    /* View menu */
    NSMenuItem *viewItem = [[NSMenuItem alloc] init];
    [bar addItem:viewItem];
    NSMenu *viewMenu = [[NSMenu alloc] initWithTitle:[NSString stringWithUTF8String:t->menu_view]];
    viewItem.submenu = viewMenu;
    NSMenuItem *actualSize = [viewMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_actual_size]
                                                 action:@selector(menuZoomReset:)
                                          keyEquivalent:@"0"];
    actualSize.target = self;
    NSMenuItem *zoomIn = [viewMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_zoom_in]
                                             action:@selector(menuZoomIn:)
                                      keyEquivalent:@"+"];
    zoomIn.target = self;
    NSMenuItem *zoomOut = [viewMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_zoom_out]
                                              action:@selector(menuZoomOut:)
                                       keyEquivalent:@"-"];
    zoomOut.target = self;
    [viewMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *fullScreen = [viewMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_fullscreen]
                                                 action:@selector(toggleFullScreen:)
                                          keyEquivalent:@"f"];
    fullScreen.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagControl;

    /* Window menu */
    NSMenuItem *winItem = [[NSMenuItem alloc] init];
    [bar addItem:winItem];
    NSMenu *winMenu = [[NSMenu alloc] initWithTitle:[NSString stringWithUTF8String:t->menu_window]];
    winItem.submenu = winMenu;
    [winMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_minimize] action:@selector(performMiniaturize:) keyEquivalent:@"m"];
    [winMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_zoom] action:@selector(performZoom:) keyEquivalent:@""];
    [winMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_close_window] action:@selector(performClose:) keyEquivalent:@"w"];
    [winMenu addItem:[NSMenuItem separatorItem]];
    [winMenu addItemWithTitle:[NSString stringWithUTF8String:t->menu_bring_all] action:@selector(arrangeInFront:) keyEquivalent:@""];
    NSApp.windowsMenu = winMenu;

    NSApp.mainMenu = bar;
}

- (BOOL)validateMenuItem:(NSMenuItem *)menuItem {
    SEL action = menuItem.action;
    if (action == @selector(menuFind:) ||
        action == @selector(menuFindNext:) ||
        action == @selector(menuFindPrevious:)) {
        return self.window != nil && NSApp.keyWindow == self.window && self.webView != nil;
    }
    return YES;
}

- (void)dispatchFindAction:(NSString *)action {
    if (!self.window || NSApp.keyWindow != self.window || !self.webView) {
        NSBeep();
        return;
    }
    NSString *script = [NSString stringWithFormat:
        @"(() => {"
        @"  const ev = new CustomEvent('markitai:find', { detail: { action: '%@' }, cancelable: true });"
        @"  window.dispatchEvent(ev);"
        @"  return ev.defaultPrevented;"
        @"})()",
        action];
    [self.webView evaluateJavaScript:script completionHandler:^(id result, NSError *error) {
        BOOL handled = (!error && [result isKindOfClass:[NSNumber class]] && [(NSNumber *)result boolValue]);
        if (!handled) {
            NSBeep();
        }
    }];
}

- (void)menuFind:(id)sender {
    (void)sender;
    [self dispatchFindAction:@"open"];
}

- (void)menuFindNext:(id)sender {
    (void)sender;
    [self dispatchFindAction:@"next"];
}

- (void)menuFindPrevious:(id)sender {
    (void)sender;
    [self dispatchFindAction:@"prev"];
}

- (void)dispatchZoomKey:(NSString *)key fallback:(void (^)(void))fallback {
    if (!self.webView) return;
    NSString *script = [NSString stringWithFormat:
        @"(() => {"
        @"  const owned = Boolean("
        @"    (document.activeElement instanceof Element && document.activeElement.closest('[data-zoom-owner]')) ||"
        @"    document.querySelector('[data-zoom-owner]:hover')"
        @"  );"
        @"  if (!owned) return false;"
        @"  const ev = new KeyboardEvent('keydown', { key: '%@', metaKey: true, cancelable: true, bubbles: true });"
        @"  window.dispatchEvent(ev);"
        @"  return ev.defaultPrevented;"
        @"})()",
        key];
    __weak typeof(self) weakSelf = self;
    [self.webView evaluateJavaScript:script completionHandler:^(id result, NSError *error) {
        MWAppController *s = weakSelf;
        if (!s || !s.webView) return;
        BOOL handled = (!error && [result isKindOfClass:[NSNumber class]] && [(NSNumber *)result boolValue]);
        if (!handled && fallback) {
            fallback();
        }
    }];
}

- (BOOL)isRelayPaneFocused {
    if (!self.relayPaneOpen || !self.relayController || !self.window) return NO;
    NSResponder *first = self.window.firstResponder;
    if ([first isKindOfClass:[NSView class]]) {
        return [(NSView *)first isDescendantOf:self.relayController.paneView];
    }
    return NO;
}

- (void)menuZoomReset:(id)sender {
    (void)sender;
    if ([self isRelayPaneFocused]) {
        self.relayController.userAdjustedZoom = NO;
        self.relayController.naturalPageWidth = 0.0;
        if (@available(macOS 11.0, *)) {
            self.relayController.webView.pageZoom = 1.0;
        }
        return;
    }
    __weak typeof(self) weakSelf = self;
    [self dispatchZoomKey:@"0" fallback:^{
        MWAppController *s = weakSelf;
        if (s.webView) s.webView.pageZoom = 1.0;
    }];
}

- (void)menuZoomIn:(id)sender {
    (void)sender;
    if ([self isRelayPaneFocused]) {
        self.relayController.userAdjustedZoom = YES;
        if (@available(macOS 11.0, *)) {
            self.relayController.webView.pageZoom = mw_next_zoom(self.relayController.webView.pageZoom, true);
        }
        return;
    }
    __weak typeof(self) weakSelf = self;
    [self dispatchZoomKey:@"+" fallback:^{
        MWAppController *s = weakSelf;
        if (s.webView) s.webView.pageZoom = mw_next_zoom(s.webView.pageZoom, true);
    }];
}

- (void)menuZoomOut:(id)sender {
    (void)sender;
    if ([self isRelayPaneFocused]) {
        self.relayController.userAdjustedZoom = YES;
        if (@available(macOS 11.0, *)) {
            self.relayController.webView.pageZoom = mw_next_zoom(self.relayController.webView.pageZoom, false);
        }
        return;
    }
    __weak typeof(self) weakSelf = self;
    [self dispatchZoomKey:@"-" fallback:^{
        MWAppController *s = weakSelf;
        if (s.webView) s.webView.pageZoom = mw_next_zoom(s.webView.pageZoom, false);
    }];
}

- (void)dispatchCheckUpdatesDetail:(NSDictionary *)detail
                        completion:(void (^)(BOOL handled))completion {
    if (!self.webView || !detail) {
        if (completion) completion(NO);
        return;
    }
    NSError *err = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:detail options:0 error:&err];
    if (!json || err) {
        if (completion) completion(NO);
        return;
    }
    NSString *jsonStr = [[NSString alloc] initWithData:json encoding:NSUTF8StringEncoding];
    if (!jsonStr) {
        if (completion) completion(NO);
        return;
    }
    NSString *script = [NSString stringWithFormat:
        @"(() => { const ev = new CustomEvent('markitai:check-updates', { detail: %@, cancelable: true }); "
        @"window.dispatchEvent(ev); return ev.defaultPrevented; })()",
        jsonStr];
    [self.webView evaluateJavaScript:script completionHandler:^(id result, NSError *jsErr) {
        BOOL handled = (!jsErr && [result isKindOfClass:[NSNumber class]] && [(NSNumber *)result boolValue]);
        if (completion) completion(handled);
    }];
}

- (void)clearPendingUpdate {
    self.pendingUpdateVersion = nil;
    self.pendingUpdateAsset = nil;
    self.pendingUpdateSha256 = nil;
    self.pendingUpdateBaseURL = nil;
    self.pendingUpdateNotesURL = nil;
}

- (void)clearStagedUpdateAndDelete:(BOOL)deleteFiles {
    if (deleteFiles && self.stagedUpdateAppPath.length > 0) {
        [[NSFileManager defaultManager] removeItemAtPath:self.stagedUpdateAppPath error:nil];
    }
    self.stagedUpdateVersion = nil;
    self.stagedUpdateAppPath = nil;
    self.stagedUpdateTargetPath = nil;
    self.stagedUpdateBinarySha256 = nil;
    _restartAfterQuit = NO;
}

- (void)showReadyToRestartAlertForVersion:(NSString *)version {
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) return;
#endif
    const mw_texts_t *t = [self currentTexts];
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleInformational;
    alert.messageText = mwFormatText(t->update_ready_fmt, version ?: @"");
    alert.informativeText = [NSString stringWithUTF8String:t->update_ready_detail];
    [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_restart_now]];
    [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_later]];

    __weak typeof(self) weakSelf = self;
    void (^onResponse)(NSModalResponse) = ^(NSModalResponse res) {
        MWAppController *s = weakSelf;
        if (!s) return;
        if (res == NSAlertFirstButtonReturn) {
            [s confirmDesktopUpdateRestart];
        }
    };
    if (self.window) {
        [alert beginSheetModalForWindow:self.window completionHandler:onResponse];
    } else {
        onResponse([alert runModal]);
    }
}

- (void)emitUpdateReadyForVersion:(NSString *)version {
    dispatch_async(dispatch_get_main_queue(), ^{
        mw_phase_t p = self->_sidecar ? mw_sidecar_phase(self->_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        if (self.webView && p.kind == MW_PHASE_READY) {
            __weak typeof(self) weakSelf = self;
            [self dispatchCheckUpdatesDetail:@{ @"phase": @"ready", @"latest": version ?: @"" }
                                  completion:^(BOOL handled) {
                MWAppController *s = weakSelf;
                if (s && !handled) {
                    [s showReadyToRestartAlertForVersion:version];
                }
            }];
        } else {
            [self showReadyToRestartAlertForVersion:version];
        }
    });
}

- (void)confirmDesktopUpdateRestart {
    if (_installingUpdate) {
        [self dispatchCheckUpdatesDetail:@{ @"phase": @"cancel" } completion:nil];
        return;
    }
    NSString *stagePath = self.stagedUpdateAppPath;
    NSString *targetPath = self.stagedUpdateTargetPath;
    NSString *version = self.stagedUpdateVersion ?: @"";
    if (stagePath.length == 0 || targetPath.length == 0) {
        [self dispatchCheckUpdatesDetail:@{ @"phase": @"cancel" } completion:nil];
        return;
    }
    NSString *expectedBundleID = [NSString stringWithUTF8String:_cfg.bundle_id];
    NSString *stagedLauncher = [stagePath stringByAppendingPathComponent:@"Contents/MacOS/Markitai"];
    char curLauncherSha[65];
    BOOL launcherMatch = (self.stagedUpdateBinarySha256.length == 64 &&
                          mwComputeFileSHA256Hex(stagedLauncher, curLauncherSha) &&
                          mw_sha256_hex_equal(curLauncherSha, self.stagedUpdateBinarySha256.UTF8String));
    if (![[NSFileManager defaultManager] fileExistsAtPath:stagePath] ||
        !launcherMatch ||
        !mwVerifyAppBundle(stagePath, expectedBundleID, version)) {
        [self clearStagedUpdateAndDelete:YES];
        const mw_texts_t *t = [self currentTexts];
        NSString *failedTitle = [NSString stringWithUTF8String:t->update_failed_title];
        NSString *detail = [NSString stringWithUTF8String:t->update_err_install];
        [self emitUpdateProgressDetail:@{ @"phase": @"error", @"latest": version, @"detail": detail }
                         fallbackTitle:failedTitle
                        fallbackDetail:detail
                               isError:YES];
        return;
    }
    _restartAfterQuit = YES;
    [NSApp terminate:nil];
}

- (void)commitStagedUpdateOnTerminate {
    NSString *stagePath = self.stagedUpdateAppPath;
    NSString *targetPath = self.stagedUpdateTargetPath;
    NSString *version = self.stagedUpdateVersion ?: @"";
    NSString *expectedSha = self.stagedUpdateBinarySha256 ?: @"";
    if (stagePath.length == 0 || targetPath.length == 0) {
        _restartAfterQuit = NO;
        return;
    }
    NSFileManager *fm = [NSFileManager defaultManager];
    if (!_restartAfterQuit) {
        [fm removeItemAtPath:stagePath error:nil];
        [self clearStagedUpdateAndDelete:NO];
        return;
    }
    NSString *expectedBundleID = [NSString stringWithUTF8String:_cfg.bundle_id];
    NSString *stagedLauncher = [stagePath stringByAppendingPathComponent:@"Contents/MacOS/Markitai"];
    char curLauncherSha[65];
    if (expectedSha.length != 64 ||
        !mwComputeFileSHA256Hex(stagedLauncher, curLauncherSha) ||
        !mw_sha256_hex_equal(curLauncherSha, expectedSha.UTF8String) ||
        !mwVerifyAppBundle(stagePath, expectedBundleID, version)) {
        [fm removeItemAtPath:stagePath error:nil];
        [self clearStagedUpdateAndDelete:NO];
        return;
    }
    NSString *oldPath = [NSString stringWithFormat:@"%@.old.%d", targetPath, (int)getpid()];
    [fm removeItemAtPath:oldPath error:nil];
    const char *stageC = stagePath.fileSystemRepresentation;
    const char *targetC = targetPath.fileSystemRepresentation;
    const char *oldC = oldPath.fileSystemRepresentation;
    if (renamex_np(stageC, targetC, RENAME_SWAP) == 0) {
        /* targetPath now holds the verified new app atomically; stagePath holds the previous app. */
        NSString *cleanupOld = stagePath;
        if (rename(stageC, oldC) == 0) {
            cleanupOld = oldPath;
        }
        if (!mwSpawnRelaunchHelper(getpid(), targetPath, cleanupOld)) {
            /* Rollback if relauncher could not be spawned. */
            if (renamex_np(cleanupOld.fileSystemRepresentation, targetC, RENAME_SWAP) == 0) {
                [fm removeItemAtPath:cleanupOld error:nil];
            }
        }
        [self clearStagedUpdateAndDelete:NO];
        return;
    }
    if (rename(targetC, oldC) == 0) {
        if (rename(stageC, targetC) == 0) {
            if (!mwSpawnRelaunchHelper(getpid(), targetPath, oldPath)) {
                /* Rollback if relauncher could not be spawned. */
                if (rename(targetC, stageC) == 0) {
                    (void)rename(oldC, targetC);
                }
                [fm removeItemAtPath:stagePath error:nil];
            }
            [self clearStagedUpdateAndDelete:NO];
            return;
        }
        /* Rollback current bundle on second rename failure. */
        (void)rename(oldC, targetC);
    }
    [fm removeItemAtPath:stagePath error:nil];
    [self clearStagedUpdateAndDelete:NO];
}

- (void)showUpdateNoticeTitle:(NSString *)title detail:(NSString *)detail isError:(BOOL)isError {
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) return;
#endif
    const mw_texts_t *t = [self currentTexts];
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = isError ? NSAlertStyleWarning : NSAlertStyleInformational;
    alert.messageText = title ?: @"";
    if (detail.length > 0) {
        alert.informativeText = detail;
    }
    [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_ok]];
    if (self.window) {
        [alert beginSheetModalForWindow:self.window completionHandler:nil];
    } else {
        [alert runModal];
    }
}

- (void)emitUpdateProgressDetail:(NSDictionary *)detail
                   fallbackTitle:(NSString *)fallbackTitle
                  fallbackDetail:(NSString *)fallbackDetail
                         isError:(BOOL)isError {
    dispatch_async(dispatch_get_main_queue(), ^{
        mw_phase_t cur = self->_sidecar ? mw_sidecar_phase(self->_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        BOOL webReady = (self.webView != nil && cur.kind == MW_PHASE_READY);
        if (webReady) {
            __weak typeof(self) weakSelf = self;
            [self dispatchCheckUpdatesDetail:detail completion:^(BOOL handled) {
                MWAppController *s = weakSelf;
                if (s && !handled && fallbackTitle.length > 0) {
                    [s showUpdateNoticeTitle:fallbackTitle detail:fallbackDetail isError:isError];
                }
            }];
        } else if (fallbackTitle.length > 0) {
            [self showUpdateNoticeTitle:fallbackTitle detail:fallbackDetail isError:isError];
        }
    });
}

- (void)finishUpdateCheckDetail:(NSDictionary *)detail
                  fallbackTitle:(NSString *)fallbackTitle
                  fallbackNotes:(NSString *)fallbackNotes
             fallbackCanInstall:(BOOL)canInstall {
    _checkingUpdates = NO;
    mw_phase_t cur = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    BOOL webReady = (self.webView != nil && cur.kind == MW_PHASE_READY);
    if (webReady) {
        __weak typeof(self) weakSelf = self;
        [self dispatchCheckUpdatesDetail:detail completion:^(BOOL handled) {
            MWAppController *s = weakSelf;
            if (s && !handled) {
                [s showFallbackUpdateAlertTitle:fallbackTitle notesURL:fallbackNotes canInstall:canInstall];
            }
        }];
    } else {
        if (self.webView) {
            [self dispatchCheckUpdatesDetail:@{ @"phase": @"cancel" } completion:nil];
        }
        [self showFallbackUpdateAlertTitle:fallbackTitle notesURL:fallbackNotes canInstall:canInstall];
    }
}

- (void)showFallbackUpdateAlertTitle:(NSString *)title
                            notesURL:(NSString *)notesURL
                          canInstall:(BOOL)canInstall {
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) return;
#endif
    const mw_texts_t *t = [self currentTexts];
    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleInformational;
    alert.messageText = title ?: @"";
    if (canInstall) {
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_now]];
        if (notesURL.length > 0) {
            [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_release_notes]];
        }
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->cancel]];
    } else if (notesURL.length > 0) {
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_download]];
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_ok]];
    } else {
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->update_ok]];
    }
    __weak typeof(self) weakSelf = self;
    void (^done)(NSModalResponse) = ^(NSModalResponse resp) {
        MWAppController *s = weakSelf;
        if (!s) return;
        if (canInstall) {
            if (resp == NSAlertFirstButtonReturn) {
                [s startDesktopUpdateInstall];
            } else if (notesURL.length > 0 && resp == NSAlertSecondButtonReturn) {
                [s openExternalURL:notesURL];
            }
        } else if (notesURL.length > 0 && resp == NSAlertFirstButtonReturn) {
            [s openExternalURL:notesURL];
        }
    };
    if (self.window) {
        [alert beginSheetModalForWindow:self.window completionHandler:done];
    } else {
        done([alert runModal]);
    }
}

- (void)completeUpdateCheckWithLatest:(NSString *)latest
                             notesURL:(NSString *)notesURL
                              baseURL:(NSString *)baseURL
                             sumsBody:(NSString *)sumsBody
                                 host:(NSString *)host {
    (void)host;
    id rawVer = [NSBundle.mainBundle.infoDictionary objectForKey:@"CFBundleShortVersionString"];
    NSString *currentVer = [rawVer isKindOfClass:[NSString class]] ? mwNormalizeVersion((NSString *)rawVer) : @"";
    const mw_texts_t *t = [self currentTexts];
    BOOL isNewer = (latest.length > 0 && (currentVer.length == 0 || mwCompareSemver(latest, currentVer) > 0));
    NSString *fallbackTitle = nil;
    NSString *fallbackNotes = nil;
    BOOL canInstall = NO;

    [self clearPendingUpdate];
    if (!isNewer) {
        fallbackTitle = mwFormatText(t->update_latest_fmt, currentVer.length > 0 ? currentVer : latest);
    } else {
        fallbackTitle = mwFormatText(t->update_available_fmt, latest);
        fallbackNotes = notesURL;
        NSString *asset = nil;
        NSString *sha256 = nil;
        if (sumsBody.length > 0 && mwFindMacOSDmgInSums(sumsBody, latest, &asset, &sha256)) {
            self.pendingUpdateVersion = latest;
            self.pendingUpdateAsset = asset;
            self.pendingUpdateSha256 = sha256;
            self.pendingUpdateBaseURL = baseURL;
            self.pendingUpdateNotesURL = notesURL;
            canInstall = YES;
        }
    }
    [self finishUpdateCheckDetail:@{
        @"phase": @"result",
        @"latest": latest,
        @"notesUrl": notesURL,
        @"current": currentVer ?: @"",
        @"canInstall": @(canInstall)
    }
                    fallbackTitle:fallbackTitle
                    fallbackNotes:fallbackNotes
               fallbackCanInstall:canInstall];
}

- (void)resolveUpdateAssetForLatest:(NSString *)latest
                           notesURL:(NSString *)notesURL
                            baseURL:(NSString *)baseURL
                               host:(NSString *)host {
    id rawVer = [NSBundle.mainBundle.infoDictionary objectForKey:@"CFBundleShortVersionString"];
    NSString *currentVer = [rawVer isKindOfClass:[NSString class]] ? mwNormalizeVersion((NSString *)rawVer) : @"";
    if ((currentVer.length > 0 && mwCompareSemver(latest, currentVer) <= 0) ||
        !mw_safe_version_str(latest.UTF8String)) {
        [self completeUpdateCheckWithLatest:latest notesURL:notesURL baseURL:baseURL sumsBody:nil host:host];
        return;
    }

    NSURL *sumsURL = [NSURL URLWithString:[baseURL stringByAppendingFormat:@"/download/v%@/SHA256SUMS", latest]];
    if (!sumsURL) {
        [self completeUpdateCheckWithLatest:latest notesURL:notesURL baseURL:baseURL sumsBody:nil host:host];
        return;
    }

    NSURLSessionConfiguration *scfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    scfg.timeoutIntervalForRequest = 8.0;
    scfg.timeoutIntervalForResource = 15.0;
    BOOL allowLoopback = [baseURL.lowercaseString hasPrefix:@"http://"];
    MWRedirectGuardDelegate *del = [[MWRedirectGuardDelegate alloc] initWithAllowLoopbackHTTP:allowLoopback];
    NSURLSession *session = [NSURLSession sessionWithConfiguration:scfg delegate:del delegateQueue:nil];

    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:sumsURL
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:8.0];
    req.HTTPMethod = @"GET";
    [req setValue:@"markitai" forHTTPHeaderField:@"User-Agent"];

    __weak typeof(self) weakSelf = self;
    NSURLSessionDataTask *task = [session dataTaskWithRequest:req completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        [session finishTasksAndInvalidate];
        NSString *body = nil;
        NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
        if (!error && http && http.statusCode == 200 && data && data.length > 0 && data.length <= 64 * 1024) {
            body = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            MWAppController *s = weakSelf;
            if (s) {
                [s completeUpdateCheckWithLatest:latest notesURL:notesURL baseURL:baseURL sumsBody:body host:host];
            }
        });
    }];
    [task resume];
}

- (void)startDesktopUpdateInstall {
    if (_installingUpdate || _checkingUpdates) return;
    [self clearStagedUpdateAndDelete:YES];
    NSString *version = self.pendingUpdateVersion;
    NSString *asset = self.pendingUpdateAsset;
    NSString *expectedSha = self.pendingUpdateSha256;
    NSString *baseURL = self.pendingUpdateBaseURL;
    if (version.length == 0 || asset.length == 0 || expectedSha.length != 64 || baseURL.length == 0) {
        return;
    }
    if (!mw_safe_version_str(version.UTF8String)) {
        return;
    }
    NSString *downloadURLStr = [baseURL stringByAppendingFormat:@"/download/v%@/%@", version, asset];
    NSURL *downloadURL = [NSURL URLWithString:downloadURLStr];
    if (!downloadURL) return;
    NSString *host = downloadURL.host ?: @"github.com";

    _installingUpdate = YES;
    BOOL allowLoopback = [baseURL.lowercaseString hasPrefix:@"http://"];
    NSString *expectedBundleID = [NSString stringWithUTF8String:_cfg.bundle_id];
    NSString *downloadsDir = [NSString stringWithUTF8String:_cfg.downloads_dir];
    NSString *currentBundlePath = [NSBundle.mainBundle bundlePath];
#ifdef MARKITAI_E2E
    BOOL isE2E = _cfg.is_e2e ? YES : NO;
    NSString *e2eDir = [NSString stringWithUTF8String:_cfg.e2e_dir];
#endif

    __weak typeof(self) weakSelf = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            MWAppController *s = weakSelf;
            if (!s) return;

            const mw_texts_t *t = [s currentTexts];
            NSString *failedTitle = [NSString stringWithUTF8String:t->update_failed_title];
            void (^failWith)(const char *) = ^(const char *errUtf8) {
                NSString *detail = [NSString stringWithUTF8String:errUtf8 ?: ""];
                dispatch_async(dispatch_get_main_queue(), ^{
                    MWAppController *ms = weakSelf;
                    if (ms) ms->_installingUpdate = NO;
                });
                [s emitUpdateProgressDetail:@{
                    @"phase": @"error",
                    @"host": host,
                    @"latest": version,
                    @"detail": detail
                }
                              fallbackTitle:failedTitle
                             fallbackDetail:detail
                                    isError:YES];
            };

            /* 1. Create private temp directory (0700). */
            NSString *sysTmp = NSTemporaryDirectory() ?: @"/tmp";
            while (sysTmp.length > 1 && [sysTmp hasSuffix:@"/"]) {
                sysTmp = [sysTmp substringToIndex:sysTmp.length - 1];
            }
            char tmpTmpl[PATH_MAX];
            int n = snprintf(tmpTmpl, sizeof(tmpTmpl), "%s/markitai-update-XXXXXX", sysTmp.fileSystemRepresentation);
            if (n <= 0 || (size_t)n >= sizeof(tmpTmpl) || mkdtemp(tmpTmpl) == NULL) {
                failWith(t->update_err_download);
                return;
            }
            NSString *tmpDir = [NSString stringWithUTF8String:tmpTmpl];
            NSString *dmgPath = [tmpDir stringByAppendingPathComponent:asset];
            NSString *mntDir = [tmpDir stringByAppendingPathComponent:@"mnt"];
            __block BOOL mounted = NO;

            void (^cleanup)(void) = ^{
                if (mounted) {
                    mwDetachDiskImage(mntDir);
                    mounted = NO;
                }
                [[NSFileManager defaultManager] removeItemAtPath:tmpDir error:nil];
            };

            /* 2. Download verified .dmg asset to private temp dir. */
            [s emitUpdateProgressDetail:@{ @"phase": @"downloading", @"latest": version }
                          fallbackTitle:nil
                         fallbackDetail:nil
                                isError:NO];

            NSURLSessionConfiguration *scfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
            scfg.timeoutIntervalForRequest = 30.0;
            scfg.timeoutIntervalForResource = 600.0;
            MWRedirectGuardDelegate *del = [[MWRedirectGuardDelegate alloc] initWithAllowLoopbackHTTP:allowLoopback];
            NSURLSession *session = [NSURLSession sessionWithConfiguration:scfg delegate:del delegateQueue:nil];

            NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:downloadURL
                                                               cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                           timeoutInterval:30.0];
            req.HTTPMethod = @"GET";
            [req setValue:@"markitai" forHTTPHeaderField:@"User-Agent"];

            dispatch_semaphore_t dlSem = dispatch_semaphore_create(0);
            __block BOOL dlOK = NO;
            NSURLSessionDownloadTask *dlTask = [session downloadTaskWithRequest:req
                                                              completionHandler:^(NSURL *location, NSURLResponse *response, NSError *error) {
                NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
                if (!error && http && http.statusCode == 200 && location != nil) {
                    struct stat st;
                    if (stat(location.fileSystemRepresentation, &st) == 0 &&
                        st.st_size > 0 && st.st_size <= (off_t)(512LL * 1024LL * 1024LL)) {
                        NSError *mvErr = nil;
                        if ([[NSFileManager defaultManager] moveItemAtURL:location
                                                                    toURL:[NSURL fileURLWithPath:dmgPath]
                                                                    error:&mvErr]) {
                            dlOK = YES;
                        }
                    }
                }
                dispatch_semaphore_signal(dlSem);
            }];
            [dlTask resume];
            dispatch_semaphore_wait(dlSem, DISPATCH_TIME_FOREVER);
            [session finishTasksAndInvalidate];

            if (!dlOK) {
                cleanup();
                failWith(t->update_err_download);
                return;
            }

            /* 3. Verify SHA-256 strictly against SHA256SUMS entry (fail closed). */
            [s emitUpdateProgressDetail:@{ @"phase": @"verifying", @"latest": version }
                          fallbackTitle:nil
                         fallbackDetail:nil
                                isError:NO];

            char actualHex[65];
            if (!mwComputeFileSHA256Hex(dmgPath, actualHex) ||
                !mw_sha256_hex_equal(actualHex, expectedSha.UTF8String)) {
                cleanup();
                failWith(t->update_err_checksum);
                return;
            }

            /* 4. Mount DMG read-only and verify Markitai.app signature. */
            if (mkdir(mntDir.fileSystemRepresentation, 0700) != 0) {
                cleanup();
                failWith(t->update_err_mount);
                return;
            }
            int rc = -1;
            BOOL attached = mwRunSubprocess(@"/usr/bin/hdiutil",
                                            @[ @"attach", @"-nobrowse", @"-readonly", @"-noautoopen",
                                               @"-mountpoint", mntDir, dmgPath ],
                                            90, &rc);
            if (!attached) {
                cleanup();
                failWith(t->update_err_mount);
                return;
            }
            mounted = YES;

            NSString *mountedApp = [mntDir stringByAppendingPathComponent:@"Markitai.app"];
            if (!mwVerifyAppBundle(mountedApp, expectedBundleID, version)) {
                cleanup();
                failWith(t->update_err_verify);
                return;
            }

            /* 5. Atomic in-place replace when running bundle is writable; else copy DMG to Downloads. */
            BOOL tryInPlace = mwBundleIsReplaceableInPlace(currentBundlePath);
#ifdef MARKITAI_E2E
            if (isE2E) {
                tryInPlace = NO;
            }
#endif

            if (tryInPlace) {
                [s emitUpdateProgressDetail:@{ @"phase": @"installing", @"latest": version }
                              fallbackTitle:nil
                             fallbackDetail:nil
                                    isError:NO];

                NSString *stagePath = [NSString stringWithFormat:@"%@.new.%d", currentBundlePath, (int)getpid()];
                NSFileManager *fm = [NSFileManager defaultManager];
                [fm removeItemAtPath:stagePath error:nil];

                int dittoRC = -1;
                BOOL copied = mwRunSubprocess(@"/usr/bin/ditto", @[ mountedApp, stagePath ], 180, &dittoRC);
                char stagedLauncherSha[65];
                NSString *stagedLauncher = [stagePath stringByAppendingPathComponent:@"Contents/MacOS/Markitai"];
                BOOL verifiedStage = (copied &&
                                      mwVerifyAppBundle(stagePath, expectedBundleID, version) &&
                                      mwComputeFileSHA256Hex(stagedLauncher, stagedLauncherSha));
                if (verifiedStage) {
                    NSString *launcherShaStr = [NSString stringWithUTF8String:stagedLauncherSha];
                    /* Stage succeeded without touching the running bundle: wait for explicit user
                     * confirmation before swapping and restarting so active conversions or unsaved
                     * edits are never interrupted mid-flight. */
                    cleanup();
                    dispatch_async(dispatch_get_main_queue(), ^{
                        MWAppController *ms = weakSelf;
                        if (!ms) return;
                        ms->_installingUpdate = NO;
                        ms->_restartAfterQuit = NO;
                        ms.stagedUpdateVersion = version;
                        ms.stagedUpdateAppPath = stagePath;
                        ms.stagedUpdateTargetPath = currentBundlePath;
                        ms.stagedUpdateBinarySha256 = launcherShaStr;
                        [ms emitUpdateReadyForVersion:version];
                    });
                    return;
                } else {
                    [fm removeItemAtPath:stagePath error:nil];
                    /* If ditto failed due to permissions, fall back to Downloads; otherwise fail if copy corrupted. */
                    if (copied) {
                        cleanup();
                        failWith(t->update_err_verify);
                        return;
                    }
                }
            }

            /* Read-only / non-writable fallback: copy verified DMG to ~/Downloads and open it in Finder. */
            NSString *destDmg = [downloadsDir stringByAppendingPathComponent:asset];
            BOOL saved = mwCopyFileAtomically(dmgPath, destDmg);
            cleanup();
            if (!saved) {
                failWith(t->update_err_install);
                return;
            }

            dispatch_async(dispatch_get_main_queue(), ^{
                MWAppController *ms = weakSelf;
                if (!ms) return;
                ms->_installingUpdate = NO;
#ifdef MARKITAI_E2E
                if (isE2E) {
                    char recPath[1100];
                    snprintf(recPath, sizeof(recPath), "%s/external", e2eDir.UTF8String);
                    FILE *f = fopen(recPath, "ab");
                    if (f) {
                        fprintf(f, "%s\n", destDmg.UTF8String);
                        fclose(f);
                    }
                } else {
                    NSURL *dmgURL = [NSURL fileURLWithPath:destDmg];
                    if (![[NSWorkspace sharedWorkspace] openURL:dmgURL]) {
                        [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[ dmgURL ]];
                    }
                }
#else
                NSURL *dmgURL = [NSURL fileURLWithPath:destDmg];
                if (![[NSWorkspace sharedWorkspace] openURL:dmgURL]) {
                    [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[ dmgURL ]];
                }
#endif
                const mw_texts_t *mt = [ms currentTexts];
                NSString *doneTitle = mwFormatText(mt->update_downloaded_fmt, version);
                NSString *doneDetail = [NSString stringWithUTF8String:mt->update_downloaded_detail];
                [ms emitUpdateProgressDetail:@{
                    @"phase": @"downloaded",
                    @"latest": version,
                    @"path": destDmg
                }
                               fallbackTitle:doneTitle
                              fallbackDetail:doneDetail
                                     isError:NO];
            });
        }
    });
}

- (void)checkDesktopUpdatesViaSumsBase:(NSString *)base
                                  host:(NSString *)host
                               session:(NSURLSession *)session {
    NSURL *sumsURL = [NSURL URLWithString:[base stringByAppendingString:@"/latest/download/SHA256SUMS"]];
    if (!sumsURL) {
        [session finishTasksAndInvalidate];
        const mw_texts_t *t = [self currentTexts];
        [self finishUpdateCheckDetail:@{ @"phase": @"error", @"host": host }
                        fallbackTitle:mwFormatText(t->update_offline_fmt, host)
                        fallbackNotes:nil
                   fallbackCanInstall:NO];
        return;
    }
    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:sumsURL
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:6.0];
    req.HTTPMethod = @"GET";
    [req setValue:@"markitai" forHTTPHeaderField:@"User-Agent"];

    __weak typeof(self) weakSelf = self;
    NSURLSessionDataTask *task = [session dataTaskWithRequest:req completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        [session finishTasksAndInvalidate];
        dispatch_async(dispatch_get_main_queue(), ^{
            MWAppController *s = weakSelf;
            if (!s) return;

            const mw_texts_t *t = [s currentTexts];
            NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
            if (!error && http && (http.statusCode == 429 || http.statusCode == 403)) {
                NSString *retryAt = mwISO8601RetryAt(http);
                [s finishUpdateCheckDetail:@{ @"phase": @"limited", @"retryAt": retryAt ?: @"" }
                             fallbackTitle:mwFormatText(t->update_offline_fmt, host)
                             fallbackNotes:nil
                        fallbackCanInstall:NO];
                return;
            }
            if (!error && http && http.statusCode >= 300 && http.statusCode < 400) {
                NSString *loc = [http valueForHTTPHeaderField:@"Location"];
                NSString *latest = mwExtractVersionFromLocation(loc);
                if (latest.length > 0 && mw_safe_version_str(latest.UTF8String)) {
                    NSString *notesURL = [base stringByAppendingFormat:@"/tag/v%@", latest];
                    [s resolveUpdateAssetForLatest:latest notesURL:notesURL baseURL:base host:host];
                    return;
                }
            }
            if (!error && http && http.statusCode == 200 && data && data.length > 0 && data.length <= 64 * 1024) {
                NSString *body = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
                NSString *latest = mwNewestVersionInSums(body);
                if (latest.length > 0 && mw_safe_version_str(latest.UTF8String)) {
                    NSString *notesURL = [base stringByAppendingFormat:@"/tag/v%@", latest];
                    [s completeUpdateCheckWithLatest:latest notesURL:notesURL baseURL:base sumsBody:body host:host];
                    return;
                }
            }
            [s finishUpdateCheckDetail:@{ @"phase": @"error", @"host": host }
                         fallbackTitle:mwFormatText(t->update_offline_fmt, host)
                         fallbackNotes:nil
                    fallbackCanInstall:NO];
        });
    }];
    [task resume];
}

- (void)checkDesktopUpdates {
    if (_checkingUpdates || _installingUpdate) return;
    if (self.stagedUpdateVersion.length > 0 && self.stagedUpdateAppPath.length > 0 &&
        [[NSFileManager defaultManager] fileExistsAtPath:self.stagedUpdateAppPath]) {
        [self emitUpdateReadyForVersion:self.stagedUpdateVersion];
        return;
    }
    _checkingUpdates = YES;

    mw_phase_t phase = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    if (self.webView && phase.kind == MW_PHASE_READY) {
        [self dispatchCheckUpdatesDetail:@{ @"phase": @"checking" } completion:nil];
    }

    NSString *base = mwReleaseBaseURL();
    NSURL *reqURL = [NSURL URLWithString:[base stringByAppendingString:@"/latest"]];
    NSString *host = reqURL.host ?: @"github.com";

    NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:reqURL
                                                       cachePolicy:NSURLRequestReloadIgnoringLocalCacheData
                                                   timeoutInterval:6.0];
    req.HTTPMethod = @"HEAD";
    [req setValue:@"markitai" forHTTPHeaderField:@"User-Agent"];

    NSURLSessionConfiguration *scfg = [NSURLSessionConfiguration ephemeralSessionConfiguration];
    scfg.timeoutIntervalForRequest = 6.0;
    scfg.timeoutIntervalForResource = 12.0;
    MWNoRedirectDelegate *del = [[MWNoRedirectDelegate alloc] init];
    NSURLSession *session = [NSURLSession sessionWithConfiguration:scfg delegate:del delegateQueue:nil];

    __weak typeof(self) weakSelf = self;
    NSURLSessionDataTask *task = [session dataTaskWithRequest:req completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
        (void)data;
        NSHTTPURLResponse *http = [response isKindOfClass:[NSHTTPURLResponse class]] ? (NSHTTPURLResponse *)response : nil;
        if (!error && http && !(http.statusCode == 429 || http.statusCode == 403)) {
            if (http.statusCode >= 300 && http.statusCode < 400) {
                NSString *loc = [http valueForHTTPHeaderField:@"Location"];
                NSString *latest = mwExtractVersionFromLocation(loc);
                if (latest.length > 0 && mw_safe_version_str(latest.UTF8String)) {
                    [session finishTasksAndInvalidate];
                    NSString *notesURL = ([loc hasPrefix:@"https://"] || [loc hasPrefix:@"http://"])
                        ? loc
                        : [base stringByAppendingFormat:@"/tag/v%@", latest];
                    dispatch_async(dispatch_get_main_queue(), ^{
                        MWAppController *s = weakSelf;
                        if (s) [s resolveUpdateAssetForLatest:latest notesURL:notesURL baseURL:base host:host];
                    });
                    return;
                }
            }
            /* No redirect version (e.g. static mirror serving /latest/download/SHA256SUMS): fall back. */
            dispatch_async(dispatch_get_main_queue(), ^{
                MWAppController *s = weakSelf;
                if (s) {
                    [s checkDesktopUpdatesViaSumsBase:base host:host session:session];
                } else {
                    [session finishTasksAndInvalidate];
                }
            });
            return;
        }

        [session finishTasksAndInvalidate];
        dispatch_async(dispatch_get_main_queue(), ^{
            MWAppController *s = weakSelf;
            if (!s) return;

            const mw_texts_t *t = [s currentTexts];
            if (!error && http && (http.statusCode == 429 || http.statusCode == 403)) {
                NSString *retryAt = mwISO8601RetryAt(http);
                [s finishUpdateCheckDetail:@{ @"phase": @"limited", @"retryAt": retryAt ?: @"" }
                             fallbackTitle:mwFormatText(t->update_offline_fmt, host)
                             fallbackNotes:nil
                        fallbackCanInstall:NO];
                return;
            }
            [s finishUpdateCheckDetail:@{ @"phase": @"error", @"host": host }
                         fallbackTitle:mwFormatText(t->update_offline_fmt, host)
                         fallbackNotes:nil
                    fallbackCanInstall:NO];
        });
    }];
    [task resume];
}

- (void)menuCheckForUpdates:(id)sender {
    (void)sender;
    [self focusWindow];
    mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    if (self.webView && p.kind == MW_PHASE_READY) {
        __weak typeof(self) weakSelf = self;
        NSString *script =
            @"(() => { const ev = new CustomEvent('markitai:check-updates', { cancelable: true }); "
            @"window.dispatchEvent(ev); return ev.defaultPrevented; })()";
        [self.webView evaluateJavaScript:script completionHandler:^(id result, NSError *err) {
            MWAppController *s = weakSelf;
            if (!s) return;
            if (!err && [result isKindOfClass:[NSNumber class]] && [(NSNumber *)result boolValue]) {
                return;
            }
            [s checkDesktopUpdates];
        }];
        return;
    }
    [self checkDesktopUpdates];
}

- (void)setupSignals {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGTERM, SIG_IGN);
    signal(SIGINT, SIG_IGN);

    __weak typeof(self) weakSelf = self;
    _sigTerm = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGTERM, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(_sigTerm, ^{
        MWAppController *s = weakSelf;
        if (s) [NSApp terminate:nil];
    });
    dispatch_resume(_sigTerm);

    _sigInt = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGINT, 0, dispatch_get_main_queue());
    dispatch_source_set_event_handler(_sigInt, ^{
        MWAppController *s = weakSelf;
        if (s) [NSApp terminate:nil];
    });
    dispatch_resume(_sigInt);
}

- (void)startAfterDataReady {
    [self setupSignals];
    [self applyTheme:_theme];
    [self buildMainMenu];

    if (_inst) {
        mw_instance_listen(_inst, cb_instance_cmd, (__bridge void *)self);
    }

    /* Window sizing clamped to main screen work area. */
    NSScreen *screen = NSScreen.mainScreen ?: NSScreen.screens.firstObject;
    int area_w = screen ? (int)screen.visibleFrame.size.width : 0;
    int area_h = screen ? (int)screen.visibleFrame.size.height : 0;
    int w = MW_START_WIDTH, h = MW_START_HEIGHT;
    mw_fit_size(MW_START_WIDTH, MW_START_HEIGHT, area_w, area_h, &w, &h);

    NSRect frame = NSMakeRect(0, 0, (CGFloat)w, (CGFloat)h);
    NSWindowStyleMask style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable |
                              NSWindowStyleMaskFullSizeContentView;
    self.window = [[NSWindow alloc] initWithContentRect:frame
                                              styleMask:style
                                                backing:NSBackingStoreBuffered
                                                  defer:NO];
    self.window.title = @"Markitai";
    self.window.titleVisibility = NSWindowTitleHidden;
    self.window.minSize = NSMakeSize(MW_MIN_WIDTH, MW_MIN_HEIGHT);
    self.window.backgroundColor = [self defaultBackgroundColor];
    self.window.titlebarAppearsTransparent = YES;
    self.window.delegate = self;
    [self.window center];
#ifdef MARKITAI_E2E
    if (!_cfg.is_e2e) {
        [self.window setFrameAutosaveName:@"MarkitaiWebMainWindow"];
    }
#else
    [self.window setFrameAutosaveName:@"MarkitaiWebMainWindow"];
#endif

    /* Configure WKWebView */
    WKWebViewConfiguration *wcfg = [[WKWebViewConfiguration alloc] init];
    char *preload_c = mw_build_preload_script(_openPrint);
    NSString *preload_ns = [NSString stringWithUTF8String:preload_c ?: ""];
    free(preload_c);

    WKUserScript *script = [[WKUserScript alloc] initWithSource:preload_ns
                                                  injectionTime:WKUserScriptInjectionTimeAtDocumentStart
                                               forMainFrameOnly:NO];
    [wcfg.userContentController addUserScript:script];
    [wcfg.userContentController addScriptMessageHandler:self name:@"markitaiWeb"];
    [wcfg.userContentController addScriptMessageHandler:self name:@"markitaiUpdate"];
    wcfg.preferences.javaScriptCanOpenWindowsAutomatically = YES;

    MWWebView *wv = [[MWWebView alloc] initWithFrame:self.window.contentView.bounds configuration:wcfg];
    wv.controller = self;
    wv.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    wv.navigationDelegate = self;
    wv.UIDelegate = self;
    wv.allowsBackForwardNavigationGestures = NO;
    [wv setValue:@NO forKey:@"drawsBackground"];
#ifdef MARKITAI_E2E
    if (@available(macOS 13.3, *)) {
        wv.inspectable = YES;
    }
#endif
    [wv addObserver:self forKeyPath:@"title" options:NSKeyValueObservingOptionNew context:NULL];

    self.webView = wv;
    self.silentCaptures = [NSMutableDictionary dictionary];

    NSSplitView *sv = [[NSSplitView alloc] initWithFrame:self.window.contentView.bounds];
    sv.vertical = YES;
    sv.dividerStyle = NSSplitViewDividerStyleThin;
    sv.delegate = self;
    sv.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [sv addSubview:wv];
    self.splitView = sv;
    MWRootView *root = [[MWRootView alloc] initWithFrame:self.window.contentView.bounds splitView:sv];
    [root setWindowTitle:self.window.title];
    self.rootView = root;
    self.window.contentView = root;
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    self.isReadyForAutomation = YES;

    /* Start sidecar supervisor */
    char log_path[1100], env_cache[1100];
    snprintf(log_path, sizeof(log_path), "%s/serve.log", _cfg.logs_dir);
    snprintf(env_cache, sizeof(env_cache), "%s/env-cache.json", _cfg.user_data_dir);

    mw_sidecar_cfg_t scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.program = _cfg.program_path;
    scfg.log_path = log_path;
    scfg.env_cache_path = env_cache;
    scfg.memory = &_memory;
    scfg.texts_fn = cb_sidecar_texts;
    scfg.texts_ctx = (__bridge void *)self;
    scfg.show_fn = cb_sidecar_show;
    scfg.show_ctx = (__bridge void *)self;
    _sidecar = mw_sidecar_new(&scfg);
    mw_sidecar_start(_sidecar);

#ifdef MARKITAI_E2E
    const char *sock_env = getenv("MYGO_AUTOMATION");
    if (sock_env && sock_env[0]) {
        _automation = [[MWAutomationServer alloc] initWithSocketPath:[NSString stringWithUTF8String:sock_env]
                                                          controller:self];
        [_automation start];
    }
#endif
}

- (void)applicationDidFinishLaunching:(NSNotification *)notification {
    (void)notification;
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) {
        /* Clear WKWebView website data before first load so scenarios are isolated. */
        NSSet<NSString *> *types = [WKWebsiteDataStore allWebsiteDataTypes];
        NSDate *since = [NSDate dateWithTimeIntervalSince1970:0];
        [[WKWebsiteDataStore defaultDataStore] removeDataOfTypes:types modifiedSince:since completionHandler:^{
            dispatch_async(dispatch_get_main_queue(), ^{
                [self startAfterDataReady];
            });
        }];
        return;
    }
#endif
    [self startAfterDataReady];
}

- (void)observeValueForKeyPath:(NSString *)keyPath
                      ofObject:(id)object
                        change:(NSDictionary<NSKeyValueChangeKey, id> *)change
                       context:(void *)context {
    (void)change;
    (void)context;
    if (object == self.webView && [keyPath isEqualToString:@"title"]) {
        NSString *raw = self.webView.title ?: @"";
        char title[512];
        mw_window_title(raw.UTF8String, title, sizeof(title));
        NSString *nextTitle = [NSString stringWithUTF8String:title];
        self.window.title = nextTitle;
        [self.rootView setWindowTitle:nextTitle];
    }
}

/* ---- Phase rendering with 150ms Starting grace timer ---- */

- (void)drawPhase:(mw_phase_t)phase {
    int paint = _paints + 1;
    mw_page_t pg;
    mw_render_page(&phase, [self currentTexts], paint, &pg);
    if (!pg.url && !pg.html) {
        mw_page_free(&pg);
        return;
    }

    mw_sight_t s;
    memset(&s, 0, sizeof(s));
    if (pg.url) {
        snprintf(s.token, sizeof(s.token), "%s", phase.child.token);
    } else {
        s.paint = paint;
        if (paint > _paints) _paints = paint;
    }
    _hasPainted = YES;
    _latest = s;
    _settled = NO;

    if (pg.url) {
        NSURL *u = [NSURL URLWithString:[NSString stringWithUTF8String:pg.url]];
        if (u) {
            [self.webView loadRequest:[NSURLRequest requestWithURL:u]];
        }
    } else {
        NSString *html = [NSString stringWithUTF8String:pg.html];
        [self.webView loadHTMLString:html baseURL:nil];
    }
    mw_page_free(&pg);
}

- (void)showPhase:(mw_phase_t)phase {
    if (!self.webView) return;
    BOOL firstPaint = (!_hasPainted && _paints == 0);
    if (firstPaint && (phase.kind == MW_PHASE_PREPARING || phase.kind == MW_PHASE_STARTING)) {
        _gracePhase = phase;
        _hasGracePhase = YES;
        if (!_graceScheduled) {
            _graceScheduled = YES;
            __weak typeof(self) weakSelf = self;
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)MW_STARTING_GRACE_MS * NSEC_PER_MSEC),
                           dispatch_get_main_queue(), ^{
                MWAppController *s = weakSelf;
                if (!s) return;
                s->_graceScheduled = NO;
                if (s->_hasGracePhase) {
                    mw_phase_t pending = s->_gracePhase;
                    s->_hasGracePhase = NO;
                    [s drawPhase:pending];
                }
            });
        }
        return;
    }
    _hasGracePhase = NO;
    [self drawPhase:phase];
}

/* ---- Preload JS message bridge ---- */

- (void)userContentController:(WKUserContentController *)userContentController
      didReceiveScriptMessage:(WKScriptMessage *)message {
    (void)userContentController;
    if (!message.frameInfo.isMainFrame) return;
    if (![message.body isKindOfClass:[NSDictionary class]]) return;
    NSDictionary *dict = (NSDictionary *)message.body;

    if ([message.name isEqualToString:@"markitaiUpdate"]) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *action = [dict[@"action"] isKindOfClass:[NSString class]] ? dict[@"action"] : @"";
        if ([action isEqualToString:@"check"]) {
            [self checkDesktopUpdates];
        } else if ([action isEqualToString:@"install"]) {
            NSString *reqVer = [dict[@"version"] isKindOfClass:[NSString class]]
                ? mwNormalizeVersion(dict[@"version"])
                : @"";
            if (reqVer.length > 0 && self.pendingUpdateVersion.length > 0 &&
                ![reqVer isEqualToString:self.pendingUpdateVersion]) {
                return;
            }
            [self startDesktopUpdateInstall];
        } else if ([action isEqualToString:@"restart"]) {
            NSString *reqVer = [dict[@"version"] isKindOfClass:[NSString class]]
                ? mwNormalizeVersion(dict[@"version"])
                : @"";
            if (reqVer.length > 0 && self.stagedUpdateVersion.length > 0 &&
                ![reqVer isEqualToString:self.stagedUpdateVersion]) {
                return;
            }
            [self confirmDesktopUpdateRestart];
        }
        return;
    }

    if (![message.name isEqualToString:@"markitaiWeb"]) return;
    if (![dict[@"method"] isKindOfClass:[NSString class]]) return;
    NSString *method = dict[@"method"];
    NSArray *args = [dict[@"args"] isKindOfClass:[NSArray class]] ? dict[@"args"] : @[];

    if ([method isEqualToString:@"Shown"] && args.count >= 2) {
        int paint = [args[0] respondsToSelector:@selector(intValue)] ? [args[0] intValue] : 0;
        NSString *tok = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        mw_sight_t s;
        memset(&s, 0, sizeof(s));
        s.paint = paint;
        snprintf(s.token, sizeof(s.token), "%s", tok.UTF8String ?: "");

        BOOL current = sight_equal(&s, &_latest);
        BOOL stale = (_settled && !current);
        _settled = current;
        if (stale && _sidecar) {
            [self showPhase:mw_sidecar_phase(_sidecar)];
        }
    } else if ([method isEqualToString:@"Look"] && args.count >= 4) {
        NSString *lang = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *theme = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        NSString *doc = [args[2] isKindOfClass:[NSString class]] ? args[2] : @"";
        int n = [args[3] respondsToSelector:@selector(intValue)] ? [args[3] intValue] : 0;

        if (!mw_reports_newer(&_reports, doc.UTF8String ?: "", n)) {
            return;
        }
        mw_look_t l = mw_look_of(lang.UTF8String ?: "", theme.UTF8String ?: "");
        if (l.has_lang) {
            mw_lang_t cur = (mw_lang_t)atomic_load(&_activeLang);
            atomic_store(&_activeLang, (int)l.lang);
            atomic_store(&_choseLang, 1);
            if (cur != l.lang) {
                persist_apple_language(mw_texts_for(l.lang)->locale_tag);
                [self buildMainMenu];
                if (self.relayController) {
                    [self.relayController applyTexts:[self currentTexts]];
                }
            } else {
                /* Still persist if not yet saved for next launch. */
                persist_apple_language(mw_texts_for(l.lang)->locale_tag);
            }
        }
        if (_theme != l.theme) {
            [self applyTheme:l.theme];
        }
        mw_memory_set_theme(&_memory, l.theme);
        dispatch_async(_memoryQueue, ^{
            (void)mw_memory_save(&self->_memory);
        });
    } else if ([method isEqualToString:@"OpenRelay"]) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *rawUrl = (args.count >= 1 && [args[0] isKindOfClass:[NSString class]]) ? args[0] : @"";
        NSString *opId = (args.count >= 2 && [args[1] isKindOfClass:[NSString class]]) ? args[1] : @"";
        NSString *intent = (args.count >= 3 && [args[2] isKindOfClass:[NSString class]]) ? args[2] : @"browse";
        NSString *reason = (args.count >= 4 && [args[3] isKindOfClass:[NSString class]]) ? args[3] : @"";
        NSURL *targetUrl = rawUrl.length > 0 ? [NSURL URLWithString:rawUrl] : nil;
        if (rawUrl.length > 0 && (!targetUrl ||
            (![targetUrl.scheme.lowercaseString isEqualToString:@"http"] &&
             ![targetUrl.scheme.lowercaseString isEqualToString:@"https"]) ||
            targetUrl.host.length == 0)) {
            return;
        }
        [self openRelayPaneWithURL:targetUrl operationId:opId intent:intent reason:reason];
    } else if ([method isEqualToString:@"CloseRelay"]) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqOpId = (args.count >= 1 && [args[0] isKindOfClass:[NSString class]]) ? args[0] : @"";
        if (reqOpId.length > 0) {
            NSString *curOpId = self.relayController.currentOperationId ?: @"";
            if (![curOpId isEqualToString:reqOpId]) {
                return;
            }
        }
        [self closeRelayPaneWithReason:@"programmatic"];
    } else if ([method isEqualToString:@"CancelSilentRelayCapture"] && args.count >= 1) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        MWSilentRelayCapture *cap = reqId.length > 0 ? self.silentCaptures[reqId] : nil;
        if (cap) {
            [self.silentCaptures removeObjectForKey:reqId];
            [cap cancel];
        }
    } else if ([method isEqualToString:@"SilentRelayCapture"] && args.count >= 2) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *rawUrl = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        NSURL *targetUrl = [NSURL URLWithString:rawUrl];
        if (reqId.length == 0 || !targetUrl ||
            (![targetUrl.scheme.lowercaseString isEqualToString:@"http"] &&
             ![targetUrl.scheme.lowercaseString isEqualToString:@"https"])) {
            [self dispatchWebEvent:@"markitai:silent-capture-result" payload:@{
                @"requestId": reqId,
                @"ok": @NO,
                @"reason": @"invalid_url",
                @"url": rawUrl,
            }];
            return;
        }
        __weak typeof(self) weakSelf = self;
        MWSilentRelayCapture *cap = [[MWSilentRelayCapture alloc] initWithRequestId:reqId
                                                                                url:targetUrl
                                                                         completion:^(NSDictionary *res) {
            MWAppController *s = weakSelf;
            if (!s) return;
            [s.silentCaptures removeObjectForKey:reqId];
            [s dispatchWebEvent:@"markitai:silent-capture-result" payload:res];
        }];
        self.silentCaptures[reqId] = cap;
        [cap start];
    } else if ([method isEqualToString:@"ListChromeProfiles"] && args.count >= 1) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *appSupport = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support"];
        __weak typeof(self) weakSelf = self;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            NSDictionary *res = mw_chrome_list_profiles_in(appSupport);
            NSMutableDictionary *out = [res mutableCopy];
            out[@"requestId"] = reqId;
            out[@"op"] = @"profiles";
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf dispatchWebEvent:@"markitai:cookie-import-result" payload:out];
            });
        });
    } else if ([method isEqualToString:@"ListChromeProfileSites"] && args.count >= 2) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *profileId = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        NSString *appSupport = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support"];
        __weak typeof(self) weakSelf = self;
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            NSDictionary *res = mw_chrome_list_sites_in(appSupport, profileId);
            NSMutableDictionary *out = [res mutableCopy];
            out[@"requestId"] = reqId;
            out[@"op"] = @"sites";
            dispatch_async(dispatch_get_main_queue(), ^{
                [weakSelf dispatchWebEvent:@"markitai:cookie-import-result" payload:out];
            });
        });
    } else if ([method isEqualToString:@"ImportChromeCookies"] && args.count >= 3) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *profileId = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        NSArray<NSString *> *domains = [args[2] isKindOfClass:[NSArray class]] ? args[2] : @[];
        NSString *appSupport = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support"];
        __weak typeof(self) weakSelf = self;
        mw_chrome_import_cookies_in(appSupport, profileId, domains, mw_shared_relay_data_store(), nil, ^(NSDictionary *res) {
            MWAppController *s = weakSelf;
            if (!s) return;
            if ([res[@"ok"] boolValue] && [res[@"importedCount"] integerValue] > 0) {
                NSArray<NSString *> *impDomains = [res[@"domains"] isKindOfClass:[NSArray class]] ? res[@"domains"] : @[];
                [s.relayController reloadIfMatchingDomains:impDomains];
            }
            NSMutableDictionary *out = [res mutableCopy];
            out[@"requestId"] = reqId;
            out[@"op"] = @"import";
            [s dispatchWebEvent:@"markitai:cookie-import-result" payload:out];
        });
    } else if ([method isEqualToString:@"ListRelayCookies"] && args.count >= 1) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        __weak typeof(self) weakSelf = self;
        mw_relay_list_cookie_domains(mw_shared_relay_data_store(), ^(NSDictionary *res) {
            NSMutableDictionary *out = [res mutableCopy];
            out[@"requestId"] = reqId;
            out[@"op"] = @"relay-cookies";
            [weakSelf dispatchWebEvent:@"markitai:cookie-import-result" payload:out];
        });
    } else if ([method isEqualToString:@"ClearRelayCookies"] && args.count >= 2) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSString *domain = [args[1] isKindOfClass:[NSString class]] ? args[1] : @"";
        __weak typeof(self) weakSelf = self;
        mw_relay_clear_cookies_for_domain(mw_shared_relay_data_store(), domain, ^(NSDictionary *res) {
            NSMutableDictionary *out = [res mutableCopy];
            out[@"requestId"] = reqId;
            out[@"op"] = @"clear-relay-cookies";
            [weakSelf dispatchWebEvent:@"markitai:cookie-import-result" payload:out];
        });
    } else if ([method isEqualToString:@"GetDesktopPrefs"] && args.count >= 1) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *reqId = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        NSArray<NSString *> *domains = @[];
        NSString *openMode = @"in_app";
        BOOL autoFallback = YES;
        BOOL useEphemeral = NO;
#ifdef MARKITAI_E2E
        useEphemeral = _cfg.is_e2e;
#endif
        if (useEphemeral) {
            id d = self.ephemeralPrefs[@"relayDomains"];
            if ([d isKindOfClass:[NSArray class]]) domains = (NSArray<NSString *> *)d;
            id m = self.ephemeralPrefs[@"openWebPageMode"];
            if ([m isKindOfClass:[NSString class]]) openMode = (NSString *)m;
            id af = self.ephemeralPrefs[@"relayAutoFallback"];
            if ([af isKindOfClass:[NSNumber class]]) autoFallback = [(NSNumber *)af boolValue];
        } else {
            NSUserDefaults *ud = [NSUserDefaults standardUserDefaults];
            id d = [ud arrayForKey:@"MarkitaiRelayDomains"];
            if ([d isKindOfClass:[NSArray class]]) {
                NSMutableArray<NSString *> *clean = [NSMutableArray array];
                for (id item in (NSArray *)d) {
                    if ([item isKindOfClass:[NSString class]] && [(NSString *)item length] > 0) {
                        [clean addObject:(NSString *)item];
                    }
                }
                domains = clean;
            }
            NSString *m = [ud stringForKey:@"MarkitaiOpenWebPageMode"];
            if ([m isEqualToString:@"system"] || [m isEqualToString:@"in_app"]) {
                openMode = m;
            }
            if ([ud objectForKey:@"MarkitaiRelayAutoFallback"] != nil) {
                autoFallback = [ud boolForKey:@"MarkitaiRelayAutoFallback"];
            }
        }
        [self dispatchWebEvent:@"markitai:desktop-prefs-result" payload:@{
            @"requestId": reqId,
            @"ok": @YES,
            @"relayDomains": domains,
            @"openWebPageMode": openMode,
            @"relayAutoFallback": @(autoFallback),
        }];
    } else if ([method isEqualToString:@"SetDesktopPref"] && args.count >= 2) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        NSString *prefKey = [args[0] isKindOfClass:[NSString class]] ? args[0] : @"";
        id prefVal = args[1];
        BOOL useEphemeral = NO;
#ifdef MARKITAI_E2E
        useEphemeral = _cfg.is_e2e;
#endif
        if (useEphemeral && !self.ephemeralPrefs) {
            self.ephemeralPrefs = [NSMutableDictionary dictionary];
        }
        if ([prefKey isEqualToString:@"relayDomains"] && [prefVal isKindOfClass:[NSArray class]]) {
            NSMutableArray<NSString *> *clean = [NSMutableArray array];
            for (id item in (NSArray *)prefVal) {
                if ([item isKindOfClass:[NSString class]] && [(NSString *)item length] > 0 && clean.count < 256) {
                    [clean addObject:(NSString *)item];
                }
            }
            if (useEphemeral) {
                self.ephemeralPrefs[@"relayDomains"] = clean;
            } else {
                [[NSUserDefaults standardUserDefaults] setObject:clean forKey:@"MarkitaiRelayDomains"];
            }
        } else if ([prefKey isEqualToString:@"openWebPageMode"] && [prefVal isKindOfClass:[NSString class]]) {
            NSString *m = [(NSString *)prefVal isEqualToString:@"system"] ? @"system" : @"in_app";
            if (useEphemeral) {
                self.ephemeralPrefs[@"openWebPageMode"] = m;
            } else {
                [[NSUserDefaults standardUserDefaults] setObject:m forKey:@"MarkitaiOpenWebPageMode"];
            }
        } else if ([prefKey isEqualToString:@"relayAutoFallback"] && [prefVal isKindOfClass:[NSNumber class]]) {
            BOOL enabled = [(NSNumber *)prefVal boolValue];
            if (useEphemeral) {
                self.ephemeralPrefs[@"relayAutoFallback"] = @(enabled);
            } else {
                [[NSUserDefaults standardUserDefaults] setBool:enabled forKey:@"MarkitaiRelayAutoFallback"];
            }
        }
    } else if ([method isEqualToString:@"FocusWindow"]) {
        mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
        NSString *frameURL = message.frameInfo.request.URL.absoluteString ?: @"";
        if (p.kind != MW_PHASE_READY || !mw_stays(&p, frameURL.UTF8String)) {
            return;
        }
        [self focusWindow];
    }
}

/* ---- External URL & File dialogs ---- */

- (void)openExternalURL:(NSString *)urlStr {
    if (!urlStr || urlStr.length == 0) return;
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) {
        char path[1100];
        snprintf(path, sizeof(path), "%s/external", _cfg.e2e_dir);
        FILE *f = fopen(path, "ab");
        if (f) {
            fprintf(f, "%s\n", urlStr.UTF8String);
            fclose(f);
        }
        return;
    }
#endif
    NSURL *u = [NSURL URLWithString:urlStr];
    if (u) {
        [[NSWorkspace sharedWorkspace] openURL:u];
    }
}

- (void)showLogInFinder {
    char log_path[1100];
    snprintf(log_path, sizeof(log_path), "%s/serve.log", _cfg.logs_dir);
    NSURL *u = [NSURL fileURLWithPath:[NSString stringWithUTF8String:log_path]];
    [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[ u ]];
}

- (void)showWarning:(NSString *)message detail:(NSString *)detail {
    dispatch_async(dispatch_get_main_queue(), ^{
        NSAlert *alert = [[NSAlert alloc] init];
        alert.alertStyle = NSAlertStyleWarning;
        alert.messageText = message ?: @"";
        alert.informativeText = detail ?: @"";
        [alert beginSheetModalForWindow:self.window completionHandler:nil];
    });
}

- (NSString *)saveAsSuggestedPath:(NSString *)suggested {
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) {
        const char *mode = getenv("MARKITAI_WEB_E2E_SAVE");
        if (mode && strcmp(mode, "cancel") == 0) return nil;
        char saved_dir[1100];
        snprintf(saved_dir, sizeof(saved_dir), "%s/saved", _cfg.e2e_dir);
        if (mw_mkdir_p(saved_dir, 0700) != 0) return nil;
        NSString *base = suggested.lastPathComponent;
        return [[NSString stringWithUTF8String:saved_dir] stringByAppendingPathComponent:base];
    }
#endif

    NSString *ext = suggested.pathExtension;
    NSString *dotExt = ext.length > 0 ? [@"." stringByAppendingString:ext] : @"";
    NSString *at = suggested;

    for (;;) {
        NSSavePanel *panel = [NSSavePanel savePanel];
        panel.canCreateDirectories = YES;
        panel.directoryURL = [NSURL fileURLWithPath:at.stringByDeletingLastPathComponent];
        panel.nameFieldStringValue = at.lastPathComponent;
        if (ext.length > 0) {
            UTType *ut = [UTType typeWithFilenameExtension:ext];
            if (ut) {
                panel.allowedContentTypes = @[ ut ];
            }
        }
        NSModalResponse res = [panel runModal];
        if (res != NSModalResponseOK || !panel.URL) {
            return nil;
        }
        NSString *chosen = panel.URL.path;
        NSString *chosenExt = chosen.pathExtension.length > 0
            ? [@"." stringByAppendingString:chosen.pathExtension]
            : @"";
        if (dotExt.length == 0 || mw_format_ext_matches(dotExt.UTF8String, chosenExt.UTF8String)) {
            return chosen;
        }
        NSString *withExt = [chosen stringByAppendingString:dotExt];
        struct stat st;
        if (lstat(withExt.UTF8String, &st) != 0) {
            return withExt;
        }
        const mw_texts_t *t = [self currentTexts];
        char msg[512];
        mw_fmt_exists(t, withExt.lastPathComponent.UTF8String, msg, sizeof(msg));
        NSAlert *alert = [[NSAlert alloc] init];
        alert.alertStyle = NSAlertStyleWarning;
        alert.messageText = [NSString stringWithUTF8String:msg];
        alert.informativeText = [NSString stringWithUTF8String:t->exists_detail];
        NSButton *rep = [alert addButtonWithTitle:[NSString stringWithUTF8String:t->replace]];
        if (@available(macOS 11.0, *)) rep.hasDestructiveAction = YES;
        [alert addButtonWithTitle:[NSString stringWithUTF8String:t->cancel]];
        if ([alert runModal] == NSAlertFirstButtonReturn) {
            return withExt;
        }
        at = withExt;
    }
}

/* ---- Programmatic A4 PDF export (exact parity with desktop/web/window.go) ---- */

- (void)exportPDF {
    if (!self.webView || self.activePrintOp) return;
    [self.webView evaluateJavaScript:@"document.title" completionHandler:^(id titleObj, NSError *err) {
        (void)err;
        NSString *title = [titleObj isKindOfClass:[NSString class]] ? titleObj : @"";
        self.window.backgroundColor = [NSColor whiteColor];
        [self.webView evaluateJavaScript:@"document.documentElement.style.setProperty('color-scheme', 'light', 'important')"
                       completionHandler:^(id r, NSError *e) {
            (void)r; (void)e;
            [self runPrintOperationWithTitle:title];
        }];
    }];
}

- (void)runPrintOperationWithTitle:(NSString *)title {
    NSString *tmpDir = NSTemporaryDirectory() ?: @"/tmp";
    while (tmpDir.length > 1 && [tmpDir hasSuffix:@"/"]) {
        tmpDir = [tmpDir substringToIndex:tmpDir.length - 1];
    }
    char tmpl[1024];
    snprintf(tmpl, sizeof(tmpl), "%s/markitai-pdf-XXXXXX.pdf", tmpDir.UTF8String);
    int fd = mkstemps(tmpl, 4);
    if (fd < 0) {
        [self restoreAfterPrint];
        const mw_texts_t *t = [self currentTexts];
        [self showWarning:[NSString stringWithUTF8String:t->save_failed] detail:@"could not create temporary file"];
        return;
    }
    close(fd);

    NSPrintInfo *info = [[NSPrintInfo sharedPrintInfo] copy];
    info.jobDisposition = NSPrintSaveJob;
    info.dictionary[NSPrintJobSavingURL] = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmpl]];
    /* A4 = 8.27 x 11.69 inches (595.28 x 841.89 pt), margins 14mm top/bottom, 12mm left/right */
    info.paperSize = NSMakeSize(595.28, 841.89);
    info.orientation = NSPaperOrientationPortrait;
    info.topMargin = (14.0 / 25.4) * 72.0;
    info.bottomMargin = (14.0 / 25.4) * 72.0;
    info.leftMargin = (12.0 / 25.4) * 72.0;
    info.rightMargin = (12.0 / 25.4) * 72.0;
    info.horizontalPagination = NSPrintingPaginationModeFit;
    info.verticalPagination = NSPrintingPaginationModeAutomatic;
    info.horizontallyCentered = NO;
    info.verticallyCentered = NO;

    mw_print_ctx_t *pctx = (mw_print_ctx_t *)calloc(1, sizeof(*pctx));
    snprintf(pctx->temp_path, sizeof(pctx->temp_path), "%s", tmpl);
    snprintf(pctx->title, sizeof(pctx->title), "%s", title.UTF8String ?: "");

    WKPreferences *prefs = self.webView.configuration.preferences;
    if ([prefs respondsToSelector:@selector(shouldPrintBackgrounds)] &&
        [prefs respondsToSelector:@selector(setShouldPrintBackgrounds:)]) {
        pctx->had_bg_pref = YES;
        pctx->prev_bg_pref = [[prefs valueForKey:@"shouldPrintBackgrounds"] boolValue];
        [prefs setValue:@YES forKey:@"shouldPrintBackgrounds"];
    }

    NSPrintOperation *op = [self.webView printOperationWithPrintInfo:info];
    op.showsPrintPanel = NO;
    op.showsProgressPanel = NO;
    op.view.frame = self.webView.bounds;
    self.activePrintOp = op;
    [op runOperationModalForWindow:self.window
                          delegate:self
                    didRunSelector:@selector(printOperationDidRun:success:contextInfo:)
                       contextInfo:pctx];
}

- (void)restoreAfterPrint {
    self.window.backgroundColor = [self defaultBackgroundColor];
    [self.webView evaluateJavaScript:
        @"document.documentElement.style.removeProperty('color-scheme'); dispatchEvent(new Event('afterprint'))"
                   completionHandler:nil];
}

- (void)printOperationDidRun:(NSPrintOperation *)op success:(BOOL)success contextInfo:(void *)contextInfo {
    (void)op;
    dispatch_async(dispatch_get_main_queue(), ^{
        self.activePrintOp = nil;
        mw_print_ctx_t *pctx = (mw_print_ctx_t *)contextInfo;
        if (pctx && pctx->had_bg_pref) {
            [self.webView.configuration.preferences setValue:@(pctx->prev_bg_pref) forKey:@"shouldPrintBackgrounds"];
        }
        [self restoreAfterPrint];
        if (!pctx) return;

        NSString *tempPath = [NSString stringWithUTF8String:pctx->temp_path];
        NSData *pdf = [NSData dataWithContentsOfFile:tempPath];
        unlink(pctx->temp_path);

        char safe_name[256];
        mw_file_name(pctx->title, safe_name, sizeof(safe_name));
        free(pctx);

        const mw_texts_t *t = [self currentTexts];
        if (!success || pdf.length == 0) {
            fprintf(stderr, "markitai: print to PDF failed (success=%d len=%lu)\n",
                    (int)success, (unsigned long)pdf.length);
            [self showWarning:[NSString stringWithUTF8String:t->save_failed] detail:@"printing to PDF failed"];
            return;
        }

        NSString *suggested = [[NSString stringWithUTF8String:self->_cfg.downloads_dir]
            stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.pdf", safe_name]];
        NSString *dest = [self saveAsSuggestedPath:suggested];
        if (!dest) return;

        NSError *writeErr = nil;
        if (![pdf writeToFile:dest options:NSDataWritingAtomic error:&writeErr]) {
            fprintf(stderr, "markitai: write PDF failed: %s\n",
                    writeErr ? writeErr.localizedDescription.UTF8String : "unknown");
            [self showWarning:[NSString stringWithUTF8String:t->save_failed]
                       detail:writeErr.localizedDescription ?: @"write failed"];
        }
    });
}

/* ---- WKNavigationDelegate & WKUIDelegate & WKDownloadDelegate ---- */

- (void)webView:(WKWebView *)webView
    decidePolicyForNavigationAction:(WKNavigationAction *)navigationAction
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    (void)webView;
    if (navigationAction.shouldPerformDownload) {
        decisionHandler(WKNavigationActionPolicyDownload);
        return;
    }
    if (!navigationAction.targetFrame || !navigationAction.targetFrame.isMainFrame) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    NSString *urlStr = navigationAction.request.URL.absoluteString ?: @"";
    mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    if (mw_stays(&p, urlStr.UTF8String)) {
        decisionHandler(WKNavigationActionPolicyAllow);
        return;
    }
    decisionHandler(WKNavigationActionPolicyCancel);
    BOOL userInitiated = (navigationAction.navigationType == WKNavigationTypeLinkActivated);
    if (userInitiated && mw_route(urlStr.UTF8String, _openPrint) == MW_REQ_EXTERNAL) {
        [self openExternalURL:urlStr];
    }
}

- (void)webView:(WKWebView *)webView
    decidePolicyForNavigationResponse:(WKNavigationResponse *)navigationResponse
                      decisionHandler:(void (^)(WKNavigationResponsePolicy))decisionHandler {
    (void)webView;
    if (!navigationResponse.canShowMIMEType) {
        decisionHandler(WKNavigationResponsePolicyDownload);
        return;
    }
    if ([navigationResponse.response isKindOfClass:[NSHTTPURLResponse class]]) {
        NSHTTPURLResponse *http = (NSHTTPURLResponse *)navigationResponse.response;
        NSString *disp = http.allHeaderFields[@"Content-Disposition"] ?: http.allHeaderFields[@"content-disposition"];
        if (disp && [disp.lowercaseString containsString:@"attachment"]) {
            decisionHandler(WKNavigationResponsePolicyDownload);
            return;
        }
    }
    decisionHandler(WKNavigationResponsePolicyAllow);
}

- (void)webView:(WKWebView *)webView navigationAction:(WKNavigationAction *)navigationAction didBecomeDownload:(WKDownload *)download {
    (void)webView; (void)navigationAction;
    download.delegate = self;
    [self.activeDownloads addObject:download];
}

- (void)webView:(WKWebView *)webView navigationResponse:(WKNavigationResponse *)navigationResponse didBecomeDownload:(WKDownload *)download {
    (void)webView; (void)navigationResponse;
    download.delegate = self;
    [self.activeDownloads addObject:download];
}

- (void)download:(WKDownload *)download
    decideDestinationUsingResponse:(NSURLResponse *)response
                 suggestedFilename:(NSString *)suggestedFilename
                 completionHandler:(void (^)(NSURL *))completionHandler {
    NSString *name = suggestedFilename.length > 0 ? suggestedFilename : (response.suggestedFilename ?: @"download");
    NSString *suggested = [[NSString stringWithUTF8String:_cfg.downloads_dir] stringByAppendingPathComponent:name];
    NSString *dest = [self saveAsSuggestedPath:suggested];
    if (!dest) {
        completionHandler(nil);
        return;
    }
    /* Download to a unique sibling temp file in the destination directory and
     * atomically rename over dest only after completion so cancel/error never
     * destroys an existing file. */
    NSString *dir = [dest stringByDeletingLastPathComponent];
    NSString *tempName = [NSString stringWithFormat:@".markitai-dl-%@", NSUUID.UUID.UUIDString];
    NSString *tempPath = [dir stringByAppendingPathComponent:tempName];
    [self.downloadTargets setObject:@{ @"temp": tempPath, @"dest": dest } forKey:download];
    completionHandler([NSURL fileURLWithPath:tempPath]);
}

- (void)downloadDidFinish:(WKDownload *)download {
    NSDictionary<NSString *, NSString *> *info = [self.downloadTargets objectForKey:download];
    [self.downloadTargets removeObjectForKey:download];
    [self.activeDownloads removeObject:download];
    if (info) {
        NSString *tempPath = info[@"temp"];
        NSString *destPath = info[@"dest"];
        if (tempPath.length > 0 && destPath.length > 0) {
            if (rename(tempPath.fileSystemRepresentation, destPath.fileSystemRepresentation) != 0) {
                int saved = errno;
                unlink(tempPath.fileSystemRepresentation);
                const mw_texts_t *t = [self currentTexts];
                [self showWarning:[NSString stringWithUTF8String:t->download_failed]
                           detail:[NSString stringWithUTF8String:strerror(saved)]];
            }
        }
    }
}

- (void)download:(WKDownload *)download didFailWithError:(NSError *)error resumeData:(NSData *)resumeData {
    (void)resumeData;
    NSDictionary<NSString *, NSString *> *info = [self.downloadTargets objectForKey:download];
    [self.downloadTargets removeObjectForKey:download];
    [self.activeDownloads removeObject:download];
    if (info) {
        NSString *tempPath = info[@"temp"];
        if (tempPath.length > 0) {
            unlink(tempPath.fileSystemRepresentation);
        }
    }
    if (error && !([error.domain isEqualToString:NSURLErrorDomain] && error.code == NSURLErrorCancelled)) {
        const mw_texts_t *t = [self currentTexts];
        [self showWarning:[NSString stringWithUTF8String:t->download_failed]
                   detail:error.localizedDescription ?: @"download error"];
    }
}

- (void)webView:(WKWebView *)webView
runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters
initiatedByFrame:(WKFrameInfo *)frame
completionHandler:(void (^)(NSArray<NSURL *> * _Nullable URLs))completionHandler {
    (void)webView;
    (void)frame;
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseDirectories = parameters.allowsDirectories;
    panel.canChooseFiles = !parameters.allowsDirectories;
    panel.allowsMultipleSelection = parameters.allowsMultipleSelection;
    panel.resolvesAliases = YES;
    NSWindow *host = self.window;
    if (host && !host.attachedSheet) {
        [panel beginSheetModalForWindow:host completionHandler:^(NSModalResponse result) {
            completionHandler(result == NSModalResponseOK ? panel.URLs : nil);
        }];
    } else {
        NSModalResponse result = [panel runModal];
        completionHandler(result == NSModalResponseOK ? panel.URLs : nil);
    }
}

- (WKWebView *)webView:(WKWebView *)webView
    createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
               forNavigationAction:(WKNavigationAction *)navigationAction
                    windowFeatures:(WKWindowFeatures *)windowFeatures {
    (void)webView; (void)configuration; (void)windowFeatures;
    NSString *urlStr = navigationAction.request.URL.absoluteString ?: @"";
    mw_req_t req = mw_route(urlStr.UTF8String, _openPrint);
    if (req == MW_REQ_EXTERNAL) {
        if (navigationAction.navigationType == WKNavigationTypeLinkActivated) {
            [self openExternalURL:urlStr];
        }
        return nil;
    }
    mw_phase_t p = _sidecar ? mw_sidecar_phase(_sidecar) : (mw_phase_t){ .kind = MW_PHASE_PREPARING };
    if (!mw_phase_offers(&p, req)) {
        return nil;
    }
    switch (req) {
        case MW_REQ_PRINT: {
            dispatch_async(dispatch_get_main_queue(), ^{
                [self exportPDF];
            });
            break;
        }
        case MW_REQ_RETRY:
            if (_sidecar) mw_sidecar_retry(_sidecar);
            break;
        case MW_REQ_STOP_NOW:
            if (_sidecar) mw_sidecar_stop(_sidecar, MW_STOP_NOW);
            break;
        case MW_REQ_SHOW_LOG:
            [self showLogInFinder];
            break;
        default:
            break;
    }
    return nil;
}

- (void)webViewWebContentProcessDidTerminate:(WKWebView *)webView {
    (void)webView;
    if (_sidecar) {
        [self showPhase:mw_sidecar_phase(_sidecar)];
    }
}

/* ---- Quit gate & Second instance & Window lifecycle ---- */

- (void)focusWindow {
    if (!self.window) return;
    if (self.window.isMiniaturized) {
        [self.window deminiaturize:nil];
    }
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)handleSecondInstanceCommand:(mw_inst_cmd_t)cmd {
    if (cmd == MW_INST_QUIT_NOW) {
        if (!_sidecar) {
            _leaving = YES;
            [NSApp terminate:nil];
            return;
        }
        atomic_store(&_asking, true);
        mw_sidecar_stop(_sidecar, MW_STOP_NOW);
        [self quitWhenSidecarStopped];
    } else if (cmd == MW_INST_FOCUS) {
        [self focusWindow];
    }
}

- (void)quitWhenSidecarStopped {
    if (atomic_exchange(&_waitingSidecarStop, true)) {
        return;
    }
    mw_sidecar_t *sc = _sidecar;
    if (!sc) {
        atomic_store(&_waitingSidecarStop, false);
        _leaving = YES;
        [NSApp terminate:nil];
        return;
    }
    dispatch_group_async(_quitWaitGroup, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        mw_sidecar_wait_done(sc, -1);
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_leaving = YES;
            [NSApp terminate:nil];
        });
    });
}

typedef enum {
    MW_QUIT_WHEN_DONE = 0,
    MW_QUIT_STOP_NOW,
    MW_QUIT_CANCEL
} mw_quit_choice_t;

- (mw_quit_choice_t)askQuitBusy:(mw_busy_t)b {
#ifdef MARKITAI_E2E
    if (_cfg.is_e2e) {
        char asked_path[1100];
        snprintf(asked_path, sizeof(asked_path), "%s/asked", _cfg.e2e_dir);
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

    const mw_texts_t *t = [self currentTexts];
    char msg[512];
    mw_fmt_unfinished(t, b, msg, sizeof(msg));

    NSAlert *alert = [[NSAlert alloc] init];
    alert.alertStyle = NSAlertStyleWarning;
    alert.messageText = [NSString stringWithUTF8String:msg];
    alert.informativeText = [NSString stringWithUTF8String:t->quit_detail];
    [alert addButtonWithTitle:[NSString stringWithUTF8String:t->quit_when_done]];
    NSButton *stopBtn = [alert addButtonWithTitle:[NSString stringWithUTF8String:t->stop_and_quit]];
    if (@available(macOS 11.0, *)) stopBtn.hasDestructiveAction = YES;
    [alert addButtonWithTitle:[NSString stringWithUTF8String:t->cancel]];

    NSModalResponse res = [alert runModal];
    if (res == NSAlertFirstButtonReturn) return MW_QUIT_WHEN_DONE;
    if (res == NSAlertSecondButtonReturn) return MW_QUIT_STOP_NOW;
    return MW_QUIT_CANCEL;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)sender {
    (void)sender;
    if (_leaving || !_sidecar) {
        _leaving = YES;
        return NSTerminateNow;
    }
    mw_phase_t p = mw_sidecar_phase(_sidecar);
    mw_busy_t b;
    mw_gate_t g = mw_quit_gate(&p, atomic_load(&_asking), false, cb_unfinished, (__bridge void *)self, &b);
    switch (g) {
        case MW_GATE_LEAVE:
            _leaving = YES;
            return NSTerminateNow;
        case MW_GATE_DRAIN:
            mw_sidecar_stop(_sidecar, MW_STOP_WHEN_DONE);
            if (mw_sidecar_wait_done(_sidecar, MW_IDLE_STOP_MS)) {
                _leaving = YES;
                return NSTerminateNow;
            }
            atomic_store(&_asking, true);
            [self quitWhenSidecarStopped];
            return NSTerminateCancel;
        case MW_GATE_ASK: {
            atomic_store(&_asking, true);
            dispatch_async(dispatch_get_main_queue(), ^{
                mw_quit_choice_t choice = [self askQuitBusy:b];
                if (choice == MW_QUIT_CANCEL) {
                    BOOL wasRestarting = self->_restartAfterQuit;
                    self->_restartAfterQuit = NO;
                    atomic_store(&self->_asking, false);
                    if (wasRestarting) {
                        if (self.stagedUpdateAppPath.length > 0 && self.stagedUpdateTargetPath.length > 0) {
                            [self dispatchCheckUpdatesDetail:@{
                                @"phase": @"ready",
                                @"latest": self.stagedUpdateVersion ?: @""
                            } completion:nil];
                        } else {
                            [self dispatchCheckUpdatesDetail:@{ @"phase": @"cancel" } completion:nil];
                        }
                    }
                    return;
                }
                mw_sidecar_stop(self->_sidecar, choice == MW_QUIT_STOP_NOW ? MW_STOP_NOW : MW_STOP_WHEN_DONE);
                [self quitWhenSidecarStopped];
            });
            return NSTerminateCancel;
        }
        case MW_GATE_FOCUS:
            [self focusWindow];
            return NSTerminateCancel;
        case MW_GATE_WAIT:
            [self quitWhenSidecarStopped];
            return NSTerminateCancel;
    }
    return NSTerminateNow;
}

- (void)windowDidBecomeKey:(NSNotification *)notification {
    (void)notification;
    [self.rootView setWindowActive:YES];
}

- (void)windowDidResignKey:(NSNotification *)notification {
    (void)notification;
    [self.rootView setWindowActive:NO];
}

- (void)windowDidEnterFullScreen:(NSNotification *)notification {
    (void)notification;
    [self.rootView setNeedsLayout:YES];
}

- (void)windowDidExitFullScreen:(NSNotification *)notification {
    (void)notification;
    [self.rootView setNeedsLayout:YES];
}

- (BOOL)windowShouldClose:(NSWindow *)sender {
    (void)sender;
    if (_leaving) return YES;
    [NSApp terminate:nil];
    return NO;
}

- (BOOL)applicationShouldHandleReopen:(NSApplication *)sender hasVisibleWindows:(BOOL)flag {
    (void)sender; (void)flag;
    [self focusWindow];
    return YES;
}

- (void)dispatchWebEvent:(NSString *)eventName payload:(NSDictionary *)payload {
    if (!self.webView || !eventName.length || !payload || ![NSJSONSerialization isValidJSONObject:payload]) return;
    NSError *err = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:payload options:0 error:&err];
    if (err || !data) return;
    NSString *json = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    if (!json) return;
    NSString *js = [NSString stringWithFormat:
        @"window.dispatchEvent(new CustomEvent('%@', { detail: %@ }));", eventName, json];
    [self.webView evaluateJavaScript:js completionHandler:nil];
}

- (void)openRelayPaneWithURL:(NSURL *)url operationId:(NSString *)operationId intent:(NSString *)intent reason:(NSString *)reason {
    const mw_texts_t *texts = [self currentTexts];
    if (!self.relayController) {
        self.relayController = [[MWRelayController alloc] initWithOwner:self texts:texts];
    }
    [self.relayController prepareOperationId:operationId intent:intent reason:reason texts:texts];
    BOOL wasOpen = self.relayPaneOpen;
    if (!wasOpen && self.splitView) {
        NSRect cur = self.window.frame;
        CGFloat leftW = self.webView.frame.size.width;
        CGFloat dividerW = self.splitView.dividerThickness;
        self.preSplitWindowFrame = cur;
        self.preSplitLeftWidth = leftW;
        self.preSplitMinSize = self.window.minSize;
        self.didExpandForRelay = NO;
        self.userDraggedRelayDivider = NO;

        BOOL isFull = (self.window.styleMask & NSWindowStyleMaskFullScreen) != 0;
        const CGFloat desiredRightW = 540.0;
        NSRect targetFrame = cur;
        CGFloat targetLeftW = leftW;

        if (!isFull) {
            NSScreen *screen = self.window.screen ?: NSScreen.mainScreen ?: NSScreen.screens.firstObject;
            NSRect vis = screen ? screen.visibleFrame : NSMakeRect(0, 0, 1440, 900);
            CGFloat neededW = cur.size.width + dividerW + desiredRightW;
            if (neededW <= vis.size.width) {
                /* Plenty of room: expand window by the exact right-pane width so the left pane never resizes. */
                targetFrame.size.width = neededW;
                if (NSMaxX(targetFrame) > NSMaxX(vis)) {
                    targetFrame.origin.x = MAX(vis.origin.x, NSMaxX(vis) - targetFrame.size.width);
                }
                self.didExpandForRelay = YES;
            } else {
                /* Near screen width: fill visible width first, keeping left pane untouched if >= 400 px remains. */
                targetFrame.size.width = vis.size.width;
                targetFrame.origin.x = vis.origin.x;
                self.didExpandForRelay = (vis.size.width > cur.size.width + 1.0);
                CGFloat availRight = vis.size.width - leftW - dividerW;
                if (availRight < 400.0) {
                    CGFloat rightW = MIN(540.0, MAX(480.0, round(vis.size.width * 0.36)));
                    CGFloat maxLeft = MAX(460.0, vis.size.width - rightW - dividerW);
                    targetLeftW = MIN(leftW, maxLeft);
                }
            }
        } else {
            CGFloat totalW = self.splitView.bounds.size.width;
            CGFloat rightW = MIN(560.0, MAX(420.0, round(totalW * 0.38)));
            targetLeftW = MAX(460.0, totalW - rightW - dividerW);
        }

        NSUInteger animGen = ++self.relayAnimGen;
        self.animatingRelaySplit = YES;
        self.relayPaneOpen = YES;
        CGFloat splitMinW = MAX(self.preSplitMinSize.width, 821.0);
        self.window.minSize = NSMakeSize(splitMinW, self.preSplitMinSize.height);

        NSView *paneView = self.relayController.paneView;
        if (paneView.superview != self.splitView) {
            NSRect bounds = self.splitView.bounds;
            self.webView.frame = NSMakeRect(0, 0, leftW, bounds.size.height);
            paneView.frame = NSMakeRect(leftW + dividerW, 0, 0, bounds.size.height);
            paneView.alphaValue = 0.0;
            [self.splitView addSubview:paneView];
        } else {
            paneView.alphaValue = 0.0;
        }

        BOOL expandWin = self.didExpandForRelay;
        BOOL adjustDivider = (!expandWin || fabs(targetLeftW - leftW) > 1.0);
        BOOL reduceMotion = NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
        __weak typeof(self) weakSelf = self;
        [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
            ctx.duration = reduceMotion ? 0.0 : 0.20;
            ctx.allowsImplicitAnimation = !reduceMotion;
            if (expandWin) {
                if (reduceMotion) [self.window setFrame:targetFrame display:YES];
                else [self.window.animator setFrame:targetFrame display:YES];
            }
            if (adjustDivider) {
                if (reduceMotion) [self.splitView setPosition:targetLeftW ofDividerAtIndex:0];
                else [self.splitView.animator setPosition:targetLeftW ofDividerAtIndex:0];
            }
            if (reduceMotion) paneView.alphaValue = 1.0;
            else paneView.animator.alphaValue = 1.0;
        } completionHandler:^{
            MWAppController *s = weakSelf;
            if (!s || s.relayAnimGen != animGen || !s.relayPaneOpen) return;
            s.relayController.paneView.alphaValue = 1.0;
            [s.splitView setPosition:targetLeftW ofDividerAtIndex:0];
            s.animatingRelaySplit = NO;
            s.userDraggedRelayDivider = NO;
            [s.relayController layoutSubcontrols];
            [s.relayController scheduleAutoFitChecks];
        }];
        [self.relayController emitRelayState:@"opened" code:nil url:nil closeReason:nil error:nil];
    }
    [self.relayController loadPreparedURL:url];
    [self focusWindow];
}

- (void)closeRelayPaneImmediate {
    self.relayAnimGen += 1;
    self.animatingRelaySplit = NO;
    self.relayPaneOpen = NO;
    self.didExpandForRelay = NO;
    self.userDraggedRelayDivider = NO;
    if (self.preSplitMinSize.width > 0) {
        self.window.minSize = self.preSplitMinSize;
    }
    if (self.relayController) {
        [self.relayController resetPage];
        [self.relayController.paneView removeFromSuperview];
        self.relayController.paneView.alphaValue = 1.0;
    }
    [self.splitView adjustSubviews];
}

- (void)closeRelayPane {
    [self closeRelayPaneWithReason:@"programmatic"];
}

- (void)closeRelayPaneWithReason:(NSString *)reason {
    if (!self.relayPaneOpen) return;
    NSString *closingOpId = [self.relayController.currentOperationId copy] ?: @"";
    NSString *closingIntent = [self.relayController.currentIntent copy] ?: @"browse";
    NSUInteger closingNavGen = self.relayController.navGen;
    NSString *closeReason = reason.length > 0 ? reason : @"programmatic";
    /* Immediately invalidate in-flight extractions and pending loads before the 0.20s fade-out. */
    self.relayController.navGen += 1;
    self.relayController.extracting = NO;
    self.relayController.loading = NO;
    self.relayController.verificationPending = NO;
    self.relayController.invalidURLDraft = nil;
    self.relayController.keepingInvalidURL = NO;
    self.relayController.currentOperationId = @"";
    self.relayController.currentIntent = @"browse";
    self.relayController.activeNavigation = nil;
    [self.relayController.webView stopLoading];
    [self.relayController clearBanner];
    NSUInteger animGen = ++self.relayAnimGen;
    self.relayPaneOpen = NO;
    BOOL isFull = (self.window.styleMask & NSWindowStyleMaskFullScreen) != 0;
    BOOL restoreWin = (self.didExpandForRelay && !isFull);
    BOOL userDragged = self.userDraggedRelayDivider;
    self.didExpandForRelay = NO;
    self.userDraggedRelayDivider = NO;
    if (self.preSplitMinSize.width > 0) {
        self.window.minSize = self.preSplitMinSize;
    }

    NSRect cur = self.window.frame;
    CGFloat currentLeftW = self.webView.frame.size.width;
    NSRect restoreFrame = cur;
    if (restoreWin) {
        NSScreen *screen = self.window.screen ?: NSScreen.mainScreen ?: NSScreen.screens.firstObject;
        NSRect vis = screen ? screen.visibleFrame : NSMakeRect(0, 0, 1440, 900);
        if (!userDragged) {
            /* Always restore the exact pre-split window geometry when the user did not manually drag the divider,
             * even if opening the pane temporarily narrowed the left pane to fit on screen. */
            restoreFrame = self.preSplitWindowFrame;
            restoreFrame.size.height = cur.size.height;
            restoreFrame.origin.y = cur.origin.y;
        } else {
            restoreFrame.size.width = MIN(vis.size.width, MAX((CGFloat)MW_MIN_WIDTH, currentLeftW));
        }
        if (NSMaxX(restoreFrame) > NSMaxX(vis)) {
            restoreFrame.origin.x = MAX(vis.origin.x, NSMaxX(vis) - restoreFrame.size.width);
        }
        if (restoreFrame.origin.x < vis.origin.x) {
            restoreFrame.origin.x = vis.origin.x;
        }
    }

    self.animatingRelaySplit = YES;
    BOOL reduceMotion = NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
    NSView *paneView = self.relayController.paneView;
    __weak typeof(self) weakSelf = self;
    [NSAnimationContext runAnimationGroup:^(NSAnimationContext *ctx) {
        ctx.duration = reduceMotion ? 0.0 : 0.20;
        ctx.allowsImplicitAnimation = !reduceMotion;
        if (restoreWin) {
            if (reduceMotion) [self.window setFrame:restoreFrame display:YES];
            else [self.window.animator setFrame:restoreFrame display:YES];
        } else {
            if (reduceMotion) [self.splitView setPosition:self.splitView.bounds.size.width ofDividerAtIndex:0];
            else [self.splitView.animator setPosition:self.splitView.bounds.size.width ofDividerAtIndex:0];
        }
        if (reduceMotion) paneView.alphaValue = 0.0;
        else paneView.animator.alphaValue = 0.0;
    } completionHandler:^{
        MWAppController *s = weakSelf;
        if (!s || s.relayAnimGen != animGen || s.relayPaneOpen) return;
        [s.relayController resetPage];
        [s.relayController.paneView removeFromSuperview];
        s.relayController.paneView.alphaValue = 1.0;
        s.animatingRelaySplit = NO;
        [s.splitView adjustSubviews];
    }];
    NSMutableDictionary *st = [NSMutableDictionary dictionaryWithDictionary:@{
        @"phase": @"closed",
        @"closeReason": closeReason,
        @"intent": closingIntent,
        @"navGen": @(closingNavGen),
    }];
    if (closingOpId.length > 0) st[@"operationId"] = closingOpId;
    [self dispatchWebEvent:@"markitai:relay-state" payload:st];
}

- (void)openCookieImportForDomain:(NSString *)domain {
    NSDictionary *payload = domain.length > 0 ? @{ @"domain": domain } : @{};
    [self dispatchWebEvent:@"markitai:open-cookie-import" payload:payload];
    [self focusWindow];
}

- (CGFloat)splitView:(NSSplitView *)splitView
constrainMinCoordinate:(CGFloat)proposedMinimumPosition
         ofSubviewAt:(NSInteger)dividerIndex {
    (void)splitView; (void)dividerIndex;
    if (self.animatingRelaySplit) return 0.0;
    return MAX(proposedMinimumPosition, 460.0);
}

- (CGFloat)splitView:(NSSplitView *)splitView
constrainMaxCoordinate:(CGFloat)proposedMaximumPosition
         ofSubviewAt:(NSInteger)dividerIndex {
    (void)dividerIndex;
    if (self.animatingRelaySplit) return splitView.bounds.size.width;
    CGFloat maxPos = splitView.bounds.size.width - 360.0;
    return MIN(proposedMaximumPosition, MAX(460.0, maxPos));
}

- (void)splitViewDidResizeSubviews:(NSNotification *)notification {
    (void)notification;
    if (self.relayPaneOpen && !self.animatingRelaySplit && self.splitView.subviews.count >= 2) {
        self.userDraggedRelayDivider = YES;
    }
}

- (BOOL)splitView:(NSSplitView *)splitView shouldAdjustSizeOfSubview:(NSView *)view {
    (void)splitView;
    if (self.animatingRelaySplit && self.relayController) {
        return view == self.relayController.paneView;
    }
    return view == self.webView;
}

- (void)deliverRelayCapture:(NSDictionary *)payload {
    [self dispatchWebEvent:@"markitai:desktop-capture" payload:payload];
    [self focusWindow];
}

- (void)applicationWillTerminate:(NSNotification *)notification {
    (void)notification;
#ifdef MARKITAI_E2E
    [_automation stop];
    _automation = nil;
#endif
    for (MWSilentRelayCapture *cap in [self.silentCaptures allValues]) {
        [cap cancel];
    }
    [self.silentCaptures removeAllObjects];
    if (self.relayController) {
        [self closeRelayPaneImmediate];
        self.relayController = nil;
    }
    if (self.webView) {
        [self.webView.configuration.userContentController removeScriptMessageHandlerForName:@"markitaiWeb"];
        [self.webView.configuration.userContentController removeScriptMessageHandlerForName:@"markitaiUpdate"];
        [self.webView removeObserver:self forKeyPath:@"title"];
    }
    if (_sidecar) {
        mw_sidecar_stop(_sidecar, MW_STOP_NOW);
        if (_quitWaitGroup) {
            (void)dispatch_group_wait(_quitWaitGroup, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(MW_KILL_GRACE_MS + 1500) * NSEC_PER_MSEC));
        }
        mw_sidecar_destroy(_sidecar);
        _sidecar = NULL;
    }
    if (_memoryQueue) {
        dispatch_sync(_memoryQueue, ^{});
    }
    mw_memory_destroy(&_memory);
    if (_inst) {
        mw_instance_release(_inst);
        _inst = NULL;
    }
    [self commitStagedUpdateOnTerminate];
}

@end

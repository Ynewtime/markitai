#import "mw_macos.h"
#import <CommonCrypto/CommonCryptor.h>
#import <CommonCrypto/CommonDigest.h>
#import <CommonCrypto/CommonKeyDerivation.h>
#import <Security/Security.h>
#include <errno.h>
#include <sqlite3.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Local macOS Chromium-family browser profile discovery and explicit user-authorized
 * cookie import into Markitai's isolated persistent WKWebsiteDataStore.
 *
 * Privacy & security invariants:
 * - Never writes cookie values to logs, disk caches, HTTP requests, or JS events.
 * - Uses macOS Keychain (`SecItemCopyMatching`) so macOS enforces explicit user consent.
 * - Copies SQLite database (+ optional -wal/-shm) into a 0700 temporary directory and
 *   deletes the copy immediately after reading so live browsers are never locked.
 * - Zeroizes derived keys and decrypted buffers with `memset_s` before freeing.
 */

static const int64_t MW_WEBKIT_EPOCH_OFFSET_SECS = 11644473600LL;
static const NSUInteger MW_MAX_IMPORT_DOMAINS = 64;

typedef struct {
    const char *browser_id;
    const char *display_name;
    const char *rel_dir;
    const char *keychain_service;
    const char *keychain_account;
    const char *keychain_fallback_service;
} mw_chrome_browser_t;

static const mw_chrome_browser_t MW_CHROME_BROWSERS[] = {
    { "chrome",        "Google Chrome",        "Google/Chrome",                "Chrome Safe Storage",         "Chrome",         NULL },
    { "chrome-beta",   "Google Chrome Beta",   "Google/Chrome Beta",           "Chrome Beta Safe Storage",    "Chrome Beta",    "Chrome Safe Storage" },
    { "chrome-canary", "Google Chrome Canary", "Google/Chrome Canary",         "Chrome Canary Safe Storage",  "Chrome Canary",  "Chrome Safe Storage" },
    { "edge",          "Microsoft Edge",       "Microsoft Edge",               "Microsoft Edge Safe Storage", "Microsoft Edge", NULL },
    { "brave",         "Brave Browser",        "BraveSoftware/Brave-Browser",  "Brave Safe Storage",          "Brave",          NULL },
    { "arc",           "Arc",                  "Arc/User Data",                "Arc Safe Storage",            "Arc",            NULL },
    { "chromium",      "Chromium",             "Chromium",                     "Chromium Safe Storage",       "Chromium",       NULL },
};

static const size_t MW_CHROME_BROWSER_COUNT =
    sizeof(MW_CHROME_BROWSERS) / sizeof(MW_CHROME_BROWSERS[0]);

WKWebsiteDataStore *mw_shared_relay_data_store(void) {
    static WKWebsiteDataStore *store = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
#ifdef MARKITAI_E2E
        if (getenv("MARKITAI_WEB_E2E_DIR") != NULL) {
            store = [WKWebsiteDataStore nonPersistentDataStore];
            return;
        }
#endif
        if (@available(macOS 14.0, *)) {
            NSUUID *storeId = [[NSUUID alloc] initWithUUIDString:@"7C2D9F4A-5B6E-4D1F-9A83-3E4F12C6A901"];
            store = [WKWebsiteDataStore dataStoreForIdentifier:storeId];
        } else {
            store = [WKWebsiteDataStore nonPersistentDataStore];
        }
    });
    return store;
}

typedef enum {
    MW_COL_ERROR = -1,
    MW_COL_ABSENT = 0,
    MW_COL_PRESENT = 1
} mw_col_state_t;

static mw_col_state_t mw_sqlite_table_has_column(sqlite3 *db, const char *table, const char *column) {
    if (!db || !table || !column) return MW_COL_ERROR;
    NSString *sql = [NSString stringWithFormat:@"PRAGMA table_info(%s)", table];
    sqlite3_stmt *stmt = NULL;
    if (sqlite3_prepare_v2(db, sql.UTF8String, -1, &stmt, NULL) != SQLITE_OK) {
        return MW_COL_ERROR;
    }
    mw_col_state_t found = MW_COL_ABSENT;
    int rc = SQLITE_OK;
    while ((rc = sqlite3_step(stmt)) == SQLITE_ROW) {
        const unsigned char *name = sqlite3_column_text(stmt, 1);
        if (name && strcmp((const char *)name, column) == 0) {
            found = MW_COL_PRESENT;
        }
    }
    sqlite3_finalize(stmt);
    return (rc == SQLITE_DONE) ? found : MW_COL_ERROR;
}

static NSString *mw_sqlite_column_nsstring(sqlite3_stmt *stmt, int col) {
    if (sqlite3_column_type(stmt, col) == SQLITE_NULL) return nil;
    const void *bytes = sqlite3_column_text(stmt, col);
    int len = sqlite3_column_bytes(stmt, col);
    if (!bytes || len < 0) return nil;
    if (len == 0) return @"";
    return [[NSString alloc] initWithBytes:bytes length:(NSUInteger)len encoding:NSUTF8StringEncoding];
}

static BOOL mw_is_multipart_tld(NSString *secondLast, NSString *last) {
    if (last.length != 2) return NO;
    static NSSet<NSString *> *s_common = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_common = [NSSet setWithArray:@[
            @"co", @"com", @"org", @"net", @"gov", @"edu", @"ac", @"ne", @"or", @"go"
        ]];
    });
    return [s_common containsObject:secondLast];
}

static BOOL mw_is_multitenant_public_suffix(NSString *twoLabelSuffix) {
    static NSSet<NSString *> *s_hosts = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        s_hosts = [NSSet setWithArray:@[
            @"github.io", @"gitlab.io", @"pages.dev", @"workers.dev",
            @"vercel.app", @"netlify.app", @"web.app", @"firebaseapp.com",
            @"herokuapp.com", @"fly.dev", @"onrender.com", @"appspot.com",
            @"cloudfront.net", @"azurewebsites.net", @"blogspot.com",
            @"wordpress.com", @"tumblr.com", @"substack.com",
            @"notion.site", @"myshopify.com", @"githubusercontent.com"
        ]];
    });
    return [s_hosts containsObject:twoLabelSuffix];
}

NSString *mw_cookie_base_domain(NSString *host) {
    if (!host || host.length == 0) return @"";
    NSString *clean = [host.lowercaseString stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    while ([clean hasPrefix:@"."]) {
        clean = [clean substringFromIndex:1];
    }
    while ([clean hasSuffix:@"."]) {
        clean = [clean substringToIndex:clean.length - 1];
    }
    if (clean.length == 0) return @"";

    NSArray<NSString *> *parts = [clean componentsSeparatedByString:@"."];
    if (parts.count <= 2) return clean;

    /* Preserve raw IPv4 addresses untouched. */
    BOOL allNumeric = YES;
    for (NSString *p in parts) {
        if (p.length == 0) {
            allNumeric = NO;
            break;
        }
        for (NSUInteger i = 0; i < p.length; i++) {
            unichar ch = [p characterAtIndex:i];
            if (ch < '0' || ch > '9') {
                allNumeric = NO;
                break;
            }
        }
        if (!allNumeric) break;
    }
    if (allNumeric) return clean;

    NSString *last = parts[parts.count - 1];
    NSString *secondLast = parts[parts.count - 2];
    NSString *twoLabel = [NSString stringWithFormat:@"%@.%@", secondLast, last];
    if (parts.count >= 3 && (mw_is_multipart_tld(secondLast, last) || mw_is_multitenant_public_suffix(twoLabel))) {
        return [NSString stringWithFormat:@"%@.%@", parts[parts.count - 3], twoLabel];
    }
    return twoLabel;
}

BOOL mw_host_matches_domain(NSString *host, NSString *domain) {
    if (!host || !domain) return NO;
    NSString *h = host.lowercaseString;
    NSString *d = domain.lowercaseString;
    while ([h hasPrefix:@"."]) h = [h substringFromIndex:1];
    while ([h hasSuffix:@"."]) h = [h substringToIndex:h.length - 1];
    while ([d hasPrefix:@"."]) d = [d substringFromIndex:1];
    while ([d hasSuffix:@"."]) d = [d substringToIndex:d.length - 1];
    if (h.length == 0 || d.length == 0) return NO;
    if ([h isEqualToString:d]) return YES;
    NSString *suffix = [@"." stringByAppendingString:d];
    return [h hasSuffix:suffix];
}

static const mw_chrome_browser_t *mw_find_browser(NSString *browserId) {
    if (!browserId || browserId.length == 0) return NULL;
    const char *cid = browserId.UTF8String;
    if (!cid) return NULL;
    for (size_t i = 0; i < MW_CHROME_BROWSER_COUNT; i++) {
        if (strcmp(MW_CHROME_BROWSERS[i].browser_id, cid) == 0) {
            return &MW_CHROME_BROWSERS[i];
        }
    }
    return NULL;
}

static BOOL mw_is_safe_profile_dir_name(NSString *name) {
    if (!name || name.length == 0 || name.length > 128) return NO;
    if ([name isEqualToString:@"."] || [name isEqualToString:@".."]) return NO;
    if ([name containsString:@"/"] || [name containsString:@"\\"] || [name containsString:@"\0"]) return NO;
    return YES;
}

static NSString * mw_cookie_db_path_for_profile(NSString *profilePath, BOOL *outPermDenied) {
    NSFileManager *fm = [NSFileManager defaultManager];
    /* Prefer Chromium 96+ `Network/Cookies` before legacy `Cookies` so upgraded profiles never read stale DBs. */
    NSArray<NSString *> *candidates = @[
        [[profilePath stringByAppendingPathComponent:@"Network"] stringByAppendingPathComponent:@"Cookies"],
        [profilePath stringByAppendingPathComponent:@"Cookies"],
    ];
    for (NSString *cand in candidates) {
        struct stat st;
        if (lstat(cand.UTF8String, &st) == 0) {
            if (S_ISREG(st.st_mode)) {
                if (access(cand.UTF8String, R_OK) == 0) {
                    return cand;
                }
                if ((errno == EACCES || errno == EPERM) && outPermDenied) {
                    *outPermDenied = YES;
                }
            }
        } else if ((errno == EACCES || errno == EPERM) && outPermDenied) {
            *outPermDenied = YES;
        }
    }
    (void)fm;
    return nil;
}

static BOOL mw_resolve_profile_id(NSString *appSupportDir,
                                  NSString *profileId,
                                  const mw_chrome_browser_t **outBrowser,
                                  NSString **outCookiePath,
                                  BOOL *outPermDenied) {
    if (!appSupportDir || !profileId) return NO;
    NSRange sep = [profileId rangeOfString:@"::"];
    if (sep.location == NSNotFound || sep.location == 0) return NO;
    NSString *browserId = [profileId substringToIndex:sep.location];
    NSString *profileDir = [profileId substringFromIndex:sep.location + sep.length];
    const mw_chrome_browser_t *browser = mw_find_browser(browserId);
    if (!browser || !mw_is_safe_profile_dir_name(profileDir)) return NO;

    NSString *browserPath = [appSupportDir stringByAppendingPathComponent:[NSString stringWithUTF8String:browser->rel_dir]];
    NSString *profilePath = [browserPath stringByAppendingPathComponent:profileDir];
    NSString *cookiePath = mw_cookie_db_path_for_profile(profilePath, outPermDenied);
    if (!cookiePath) return NO;
    if (outBrowser) *outBrowser = browser;
    if (outCookiePath) *outCookiePath = cookiePath;
    return YES;
}

/* Atomically copy a live Chromium SQLite cookie database (including active WAL frames) into
 * an isolated in-memory database via SQLite's official Online Backup API so we never observe
 * mismatched DB/WAL/SHM file copies and never write decrypted or raw copies to disk. */
static sqlite3 *mw_open_consistent_cookie_db(NSString *cookiePath, BOOL *outPermDenied) {
    if (!cookiePath || cookiePath.length == 0) return NULL;
    if (access(cookiePath.UTF8String, R_OK) != 0) {
        if ((errno == EACCES || errno == EPERM) && outPermDenied) {
            *outPermDenied = YES;
        }
        return NULL;
    }

    sqlite3 *srcDb = NULL;
    int openRc = sqlite3_open_v2(cookiePath.UTF8String, &srcDb, SQLITE_OPEN_READONLY, NULL);
    if (openRc != SQLITE_OK) {
        if (srcDb) sqlite3_close(srcDb);
        if ((openRc == SQLITE_PERM || openRc == SQLITE_CANTOPEN) &&
            (errno == EACCES || errno == EPERM) && outPermDenied) {
            *outPermDenied = YES;
        }
        return NULL;
    }
    sqlite3_busy_timeout(srcDb, 2000);

    sqlite3 *memDb = NULL;
    if (sqlite3_open_v2(":memory:", &memDb, SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE, NULL) != SQLITE_OK) {
        if (memDb) sqlite3_close(memDb);
        sqlite3_close(srcDb);
        return NULL;
    }

    sqlite3_backup *backup = sqlite3_backup_init(memDb, "main", srcDb, "main");
    if (!backup) {
        sqlite3_close(memDb);
        sqlite3_close(srcDb);
        return NULL;
    }
    int stepRc = SQLITE_OK;
    for (int tries = 0; tries < 20; tries++) {
        stepRc = sqlite3_backup_step(backup, -1);
        if (stepRc == SQLITE_DONE) break;
        if (stepRc == SQLITE_BUSY || stepRc == SQLITE_LOCKED) {
            sqlite3_sleep(50);
            continue;
        }
        break;
    }
    int finishRc = sqlite3_backup_finish(backup);
    sqlite3_close(srcDb);

    if (stepRc != SQLITE_DONE || finishRc != SQLITE_OK) {
        sqlite3_close(memDb);
        return NULL;
    }
    return memDb;
}

static int64_t mw_now_webkit_us(void) {
    NSTimeInterval nowSec = [[NSDate date] timeIntervalSince1970];
    return ((int64_t)nowSec + MW_WEBKIT_EPOCH_OFFSET_SECS) * 1000000LL;
}

NSDictionary *mw_chrome_list_profiles_in(NSString *appSupportDir) {
    NSMutableArray<NSDictionary *> *profiles = [NSMutableArray array];
    NSMutableArray<NSString *> *permissionBlocked = [NSMutableArray array];
    NSFileManager *fm = [NSFileManager defaultManager];

    for (size_t i = 0; i < MW_CHROME_BROWSER_COUNT; i++) {
        const mw_chrome_browser_t *b = &MW_CHROME_BROWSERS[i];
        NSString *browserId = [NSString stringWithUTF8String:b->browser_id];
        NSString *browserName = [NSString stringWithUTF8String:b->display_name];
        NSString *browserDir = [appSupportDir stringByAppendingPathComponent:[NSString stringWithUTF8String:b->rel_dir]];

        struct stat st;
        if (stat(browserDir.UTF8String, &st) != 0) {
            if (errno == EACCES || errno == EPERM) {
                [permissionBlocked addObject:browserName];
            }
            continue;
        }
        if (!S_ISDIR(st.st_mode)) continue;

        BOOL permDenied = NO;
        NSMutableDictionary<NSString *, NSDictionary *> *metaByDir = [NSMutableDictionary dictionary];
        NSString *localStatePath = [browserDir stringByAppendingPathComponent:@"Local State"];
        NSError *readErr = nil;
        NSData *stateData = [NSData dataWithContentsOfFile:localStatePath options:0 error:&readErr];
        if (!stateData && readErr && readErr.code == NSFileReadNoPermissionError) {
            permDenied = YES;
        } else if (stateData) {
            id parsed = [NSJSONSerialization JSONObjectWithData:stateData options:0 error:nil];
            if ([parsed isKindOfClass:[NSDictionary class]]) {
                id profObj = parsed[@"profile"];
                if ([profObj isKindOfClass:[NSDictionary class]]) {
                    id cache = profObj[@"info_cache"];
                    if ([cache isKindOfClass:[NSDictionary class]]) {
                        [(NSDictionary *)cache enumerateKeysAndObjectsUsingBlock:^(id key, id val, BOOL *stop) {
                            (void)stop;
                            if ([key isKindOfClass:[NSString class]] && [val isKindOfClass:[NSDictionary class]]) {
                                if (mw_is_safe_profile_dir_name((NSString *)key)) {
                                    metaByDir[(NSString *)key] = (NSDictionary *)val;
                                }
                            }
                        }];
                    }
                }
            }
        }

        /* Collect candidate profile directory names (Local State first, plus Default fallback). */
        NSMutableOrderedSet<NSString *> *dirNames = [NSMutableOrderedSet orderedSet];
        NSArray<NSString *> *sortedMeta = [[metaByDir allKeys] sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *bKey) {
            if ([a isEqualToString:@"Default"] && ![bKey isEqualToString:@"Default"]) return NSOrderedAscending;
            if (![a isEqualToString:@"Default"] && [bKey isEqualToString:@"Default"]) return NSOrderedDescending;
            return [a localizedStandardCompare:bKey];
        }];
        [dirNames addObjectsFromArray:sortedMeta];
        if ([fm fileExistsAtPath:[browserDir stringByAppendingPathComponent:@"Default"]]) {
            [dirNames addObject:@"Default"];
        }

        NSUInteger addedForBrowser = 0;
        for (NSString *dirName in dirNames) {
            NSString *profilePath = [browserDir stringByAppendingPathComponent:dirName];
            NSString *cookiePath = mw_cookie_db_path_for_profile(profilePath, &permDenied);
            if (!cookiePath) continue;

            NSDictionary *info = metaByDir[dirName];
            NSString *profName = ([info[@"name"] isKindOfClass:[NSString class]] && [(NSString *)info[@"name"] length] > 0)
                ? (NSString *)info[@"name"]
                : dirName;
            NSString *account = ([info[@"user_name"] isKindOfClass:[NSString class]] && [(NSString *)info[@"user_name"] length] > 0)
                ? (NSString *)info[@"user_name"]
                : @"";
            NSString *pid = [NSString stringWithFormat:@"%@::%@", browserId, dirName];
            [profiles addObject:@{
                @"id": pid,
                @"browserId": browserId,
                @"browserName": browserName,
                @"profileDir": dirName,
                @"profileName": profName,
                @"account": account,
            }];
            addedForBrowser += 1;
        }
        if (addedForBrowser == 0 && permDenied) {
            [permissionBlocked addObject:browserName];
        }
    }

    return @{
        @"ok": @YES,
        @"profiles": profiles,
        @"permissionBlocked": permissionBlocked,
    };
}

NSDictionary *mw_chrome_list_sites_in(NSString *appSupportDir, NSString *profileId) {
    const mw_chrome_browser_t *browser = NULL;
    NSString *cookiePath = nil;
    BOOL permDenied = NO;
    if (!mw_resolve_profile_id(appSupportDir, profileId, &browser, &cookiePath, &permDenied)) {
        return @{
            @"ok": @NO,
            @"errorCode": permDenied ? @"permission_denied" : @"profile_not_found",
            @"sites": @[],
        };
    }

    sqlite3 *db = mw_open_consistent_cookie_db(cookiePath, &permDenied);
    if (!db) {
        return @{
            @"ok": @NO,
            @"errorCode": permDenied ? @"permission_denied" : @"db_copy_failed",
            @"sites": @[],
        };
    }

    NSMutableDictionary<NSString *, NSNumber *> *counts = [NSMutableDictionary dictionary];
    NSMutableDictionary<NSString *, NSMutableOrderedSet<NSString *> *> *hostsByDomain = [NSMutableDictionary dictionary];
    BOOL dbOk = NO;

    mw_col_state_t topFrameState = mw_sqlite_table_has_column(db, "cookies", "top_frame_site_key");
    if (topFrameState != MW_COL_ERROR) {
        const char *sql = (topFrameState == MW_COL_PRESENT)
            ? "SELECT host_key, COUNT(*) FROM cookies "
              "WHERE (has_expires = 0 OR expires_utc = 0 OR expires_utc > ?1) "
              "AND (top_frame_site_key = '' OR top_frame_site_key IS NULL) "
              "GROUP BY host_key"
            : "SELECT host_key, COUNT(*) FROM cookies "
              "WHERE has_expires = 0 OR expires_utc = 0 OR expires_utc > ?1 "
              "GROUP BY host_key";
        sqlite3_stmt *stmt = NULL;
        if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) == SQLITE_OK) {
            sqlite3_bind_int64(stmt, 1, mw_now_webkit_us());
            int stepRc = SQLITE_OK;
            while ((stepRc = sqlite3_step(stmt)) == SQLITE_ROW) {
                NSString *host = mw_sqlite_column_nsstring(stmt, 0);
                int count = sqlite3_column_int(stmt, 1);
                if (!host || host.length == 0 || count <= 0) continue;
                NSString *base = mw_cookie_base_domain(host);
                if (base.length == 0) continue;
                NSInteger prev = [counts[base] integerValue];
                counts[base] = @(prev + count);
                NSMutableOrderedSet<NSString *> *hset = hostsByDomain[base];
                if (!hset) {
                    hset = [NSMutableOrderedSet orderedSet];
                    hostsByDomain[base] = hset;
                }
                if (hset.count < 8) {
                    [hset addObject:host];
                }
            }
            sqlite3_finalize(stmt);
            dbOk = (stepRc == SQLITE_DONE);
        }
    }
    sqlite3_close(db);

    if (!dbOk) {
        return @{
            @"ok": @NO,
            @"errorCode": @"db_read_failed",
            @"sites": @[],
        };
    }

    NSArray<NSString *> *sortedDomains = [[counts allKeys] sortedArrayUsingComparator:^NSComparisonResult(NSString *a, NSString *b) {
        NSInteger ca = [counts[a] integerValue];
        NSInteger cb = [counts[b] integerValue];
        if (ca != cb) return ca > cb ? NSOrderedAscending : NSOrderedDescending;
        return [a compare:b];
    }];

    NSMutableArray<NSDictionary *> *sites = [NSMutableArray arrayWithCapacity:sortedDomains.count];
    for (NSString *dom in sortedDomains) {
        NSArray<NSString *> *hosts = hostsByDomain[dom] ? [hostsByDomain[dom] array] : @[];
        [sites addObject:@{
            @"domain": dom,
            @"cookieCount": counts[dom] ?: @0,
            @"hosts": hosts,
        }];
    }
    return @{
        @"ok": @YES,
        @"profileId": profileId ?: @"",
        @"sites": sites,
        @"maxDomains": @(MW_MAX_IMPORT_DOMAINS),
    };
}

static NSData * mw_fetch_keychain_password(const char *serviceName, const char *accountName, OSStatus *outStatus) {
    if (!serviceName || !serviceName[0]) return nil;
    NSMutableDictionary *query = [NSMutableDictionary dictionaryWithDictionary:@{
        (__bridge id)kSecClass: (__bridge id)kSecClassGenericPassword,
        (__bridge id)kSecAttrService: [NSString stringWithUTF8String:serviceName],
        (__bridge id)kSecReturnData: @YES,
        (__bridge id)kSecMatchLimit: (__bridge id)kSecMatchLimitOne,
    }];
    if (accountName && accountName[0]) {
        query[(__bridge id)kSecAttrAccount] = [NSString stringWithUTF8String:accountName];
    }
    CFTypeRef result = NULL;
    OSStatus status = SecItemCopyMatching((__bridge CFDictionaryRef)query, &result);
    if (outStatus) *outStatus = status;
    if (status == errSecSuccess && result != NULL) {
        return (__bridge_transfer NSData *)result;
    }
    if (result != NULL) CFRelease(result);
    return nil;
}

NSData * mw_chrome_derive_aes_key(NSData *keychainPassword) {
    if (!keychainPassword || keychainPassword.length == 0) return nil;
    uint8_t keyBuf[16];
    memset(keyBuf, 0, sizeof(keyBuf));
    static const uint8_t salt[] = "saltysalt";
    int rc = CCKeyDerivationPBKDF(
        kCCPBKDF2,
        (const char *)keychainPassword.bytes,
        keychainPassword.length,
        salt,
        sizeof(salt) - 1,
        kCCPRFHmacAlgSHA1,
        1003,
        keyBuf,
        sizeof(keyBuf)
    );
    if (rc != kCCSuccess) {
        memset_s(keyBuf, sizeof(keyBuf), 0, sizeof(keyBuf));
        return nil;
    }
    NSData *out = [NSData dataWithBytes:keyBuf length:sizeof(keyBuf)];
    memset_s(keyBuf, sizeof(keyBuf), 0, sizeof(keyBuf));
    return out;
}

NSData * mw_chrome_decrypt_cookie_value(NSData *encryptedValue,
                                                  NSString *hostKey,
                                                  NSData *derivedAesKey,
                                                  int dbVersion) {
    if (!encryptedValue || encryptedValue.length <= 3 || !derivedAesKey || derivedAesKey.length != 16) {
        return nil;
    }
    const uint8_t *raw = (const uint8_t *)encryptedValue.bytes;
    if (raw[0] != 'v' || raw[1] != '1' || raw[2] != '0') {
        return nil;
    }
    const uint8_t *cipher = raw + 3;
    size_t cipherLen = encryptedValue.length - 3;
    if (cipherLen == 0 || (cipherLen % kCCBlockSizeAES128) != 0) {
        return nil;
    }

    uint8_t iv[kCCBlockSizeAES128];
    memset(iv, ' ', sizeof(iv));

    size_t outCap = cipherLen + kCCBlockSizeAES128;
    uint8_t *plain = (uint8_t *)calloc(1, outCap);
    if (!plain) return nil;

    size_t outLen = 0;
    CCCryptorStatus st = CCCrypt(
        kCCDecrypt,
        kCCAlgorithmAES128,
        kCCOptionPKCS7Padding,
        derivedAesKey.bytes,
        kCCKeySizeAES128,
        iv,
        cipher,
        cipherLen,
        plain,
        outCap,
        &outLen
    );
    if (st != kCCSuccess) {
        memset_s(plain, outCap, 0, outCap);
        free(plain);
        return nil;
    }

    size_t startOffset = 0;
    /* Chromium SQLite cookie DB v24+ prepends SHA-256(host_key) (32 bytes) before encryption. */
    if (dbVersion >= 24) {
        if (outLen < CC_SHA256_DIGEST_LENGTH || hostKey.length == 0 || !hostKey.UTF8String) {
            memset_s(plain, outCap, 0, outCap);
            free(plain);
            return nil;
        }
        const char *hkUtf8 = hostKey.UTF8String;
        uint8_t expectedHash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(hkUtf8, (CC_LONG)strlen(hkUtf8), expectedHash);
        if (memcmp(plain, expectedHash, CC_SHA256_DIGEST_LENGTH) != 0) {
            memset_s(plain, outCap, 0, outCap);
            free(plain);
            return nil;
        }
        startOffset = CC_SHA256_DIGEST_LENGTH;
    } else if (outLen >= CC_SHA256_DIGEST_LENGTH && hostKey.length > 0 && hostKey.UTF8String) {
        const char *hkUtf8 = hostKey.UTF8String;
        uint8_t expectedHash[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(hkUtf8, (CC_LONG)strlen(hkUtf8), expectedHash);
        if (memcmp(plain, expectedHash, CC_SHA256_DIGEST_LENGTH) == 0) {
            startOffset = CC_SHA256_DIGEST_LENGTH;
        }
    }

    NSData *result = [NSData dataWithBytes:(plain + startOffset) length:(outLen - startOffset)];
    memset_s(plain, outCap, 0, outCap);
    free(plain);
    return result;
}

static NSString * mw_sanitize_cookie_value(NSData *valueBytes) {
    if (!valueBytes) return nil;
    NSString *str = [[NSString alloc] initWithData:valueBytes encoding:NSUTF8StringEncoding];
    if (!str) return nil;
    /* Reject control characters that NSHTTPCookie rejects or that could corrupt headers. */
    for (NSUInteger i = 0; i < str.length; i++) {
        unichar ch = [str characterAtIndex:i];
        if (ch < 0x20 || ch == 0x7f) return nil;
    }
    return str;
}

void mw_chrome_import_cookies_in(NSString *appSupportDir,
                                 NSString *profileId,
                                 NSArray<NSString *> *domains,
                                 WKWebsiteDataStore *store,
                                 NSData * overrideKeychainPassword,
                                 void (^completion)(NSDictionary *result)) {
    NSString *appDirCopy = [appSupportDir copy];
    NSString *profileCopy = [profileId copy];

    NSMutableArray<NSString *> *cleanDomains = [NSMutableArray array];
    NSMutableSet<NSString *> *seenDomains = [NSMutableSet set];
    for (id raw in domains) {
        if (![raw isKindOfClass:[NSString class]]) continue;
        NSString *d = mw_cookie_base_domain((NSString *)raw);
        if (d.length > 0 && ![seenDomains containsObject:d]) {
            [seenDomains addObject:d];
            [cleanDomains addObject:d];
        }
    }

    if (cleanDomains.count == 0) {
        dispatch_async(dispatch_get_main_queue(), ^{
            completion(@{ @"ok": @NO, @"errorCode": @"no_domains", @"importedCount": @0, @"domains": @[] });
        });
        return;
    }

    if (cleanDomains.count > MW_MAX_IMPORT_DOMAINS) {
        dispatch_async(dispatch_get_main_queue(), ^{
            completion(@{
                @"ok": @NO,
                @"errorCode": @"too_many_domains",
                @"maxDomains": @(MW_MAX_IMPORT_DOMAINS),
                @"importedCount": @0,
                @"domains": @[],
            });
        });
        return;
    }

    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        const mw_chrome_browser_t *browser = NULL;
        NSString *cookiePath = nil;
        BOOL permDenied = NO;
        if (!mw_resolve_profile_id(appDirCopy, profileCopy, &browser, &cookiePath, &permDenied)) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@{
                    @"ok": @NO,
                    @"errorCode": permDenied ? @"permission_denied" : @"profile_not_found",
                    @"importedCount": @0,
                    @"domains": @[],
                });
            });
            return;
        }

        sqlite3 *db = mw_open_consistent_cookie_db(cookiePath, &permDenied);
        if (!db) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@{
                    @"ok": @NO,
                    @"errorCode": permDenied ? @"permission_denied" : @"db_copy_failed",
                    @"importedCount": @0,
                    @"domains": @[],
                });
            });
            return;
        }

        int dbVersion = 0;
        {
            sqlite3_stmt *mstmt = NULL;
            if (sqlite3_prepare_v2(db, "SELECT value FROM meta WHERE key = 'version'", -1, &mstmt, NULL) == SQLITE_OK) {
                if (sqlite3_step(mstmt) == SQLITE_ROW) {
                    dbVersion = sqlite3_column_int(mstmt, 0);
                }
                sqlite3_finalize(mstmt);
            }
        }
        if (dbVersion <= 0) {
            sqlite3_close(db);
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@{ @"ok": @NO, @"errorCode": @"db_read_failed", @"importedCount": @0, @"domains": @[] });
            });
            return;
        }

        mw_col_state_t topFrameState = mw_sqlite_table_has_column(db, "cookies", "top_frame_site_key");
        mw_col_state_t lastUpdateState = mw_sqlite_table_has_column(db, "cookies", "last_update_utc");
        mw_col_state_t creationState = mw_sqlite_table_has_column(db, "cookies", "creation_utc");
        if (topFrameState == MW_COL_ERROR || lastUpdateState == MW_COL_ERROR || creationState == MW_COL_ERROR) {
            sqlite3_close(db);
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@{ @"ok": @NO, @"errorCode": @"db_read_failed", @"importedCount": @0, @"domains": @[] });
            });
            return;
        }

        /* First collect matching rows so we only touch macOS Keychain if encrypted rows exist.
         * Filter out CHIPS third-party partitioned cookies and order oldest-to-newest so the latest
         * primary cookie wins when duplicate keys exist. */
        NSMutableArray<NSDictionary *> *matchedRows = [NSMutableArray array];
        BOOL needsDecryption = NO;
        NSMutableString *sqlStr = [NSMutableString stringWithString:
            @"SELECT host_key, name, value, encrypted_value, path, expires_utc, "
             "is_secure, is_httponly, has_expires, samesite "
             "FROM cookies "
             "WHERE (has_expires = 0 OR expires_utc = 0 OR expires_utc > ?1)"];
        if (topFrameState == MW_COL_PRESENT) {
            [sqlStr appendString:@" AND (top_frame_site_key = '' OR top_frame_site_key IS NULL)"];
        }
        if (lastUpdateState == MW_COL_PRESENT) {
            [sqlStr appendString:@" ORDER BY last_update_utc ASC"];
        } else if (creationState == MW_COL_PRESENT) {
            [sqlStr appendString:@" ORDER BY creation_utc ASC"];
        }
        sqlite3_stmt *stmt = NULL;
        BOOL queryOk = NO;
        if (sqlite3_prepare_v2(db, sqlStr.UTF8String, -1, &stmt, NULL) == SQLITE_OK) {
            sqlite3_bind_int64(stmt, 1, mw_now_webkit_us());
            int stepRc = SQLITE_OK;
            while ((stepRc = sqlite3_step(stmt)) == SQLITE_ROW) {
                NSString *hostKey = mw_sqlite_column_nsstring(stmt, 0);
                NSString *name = mw_sqlite_column_nsstring(stmt, 1);
                if (!hostKey || hostKey.length == 0 || !name || name.length == 0) continue;
                BOOL matched = NO;
                for (NSString *dom in cleanDomains) {
                    if (mw_host_matches_domain(hostKey, dom)) {
                        matched = YES;
                        break;
                    }
                }
                if (!matched) continue;

                NSString *plainVal = mw_sqlite_column_nsstring(stmt, 2) ?: @"";
                const void *encBytes = sqlite3_column_blob(stmt, 3);
                int encLen = sqlite3_column_bytes(stmt, 3);
                NSData *encData = (encBytes && encLen > 0) ? [NSData dataWithBytes:encBytes length:(NSUInteger)encLen] : [NSData data];
                if (plainVal.length == 0 && encData.length > 0) {
                    needsDecryption = YES;
                }
                NSString *rawPathStr = mw_sqlite_column_nsstring(stmt, 4);
                NSString *cookiePathStr = (rawPathStr && rawPathStr.length > 0) ? rawPathStr : @"/";
                int64_t expiresUtc = sqlite3_column_int64(stmt, 5);
                int isSecure = sqlite3_column_int(stmt, 6);
                int isHttpOnly = sqlite3_column_int(stmt, 7);
                int hasExpires = sqlite3_column_int(stmt, 8);
                int sameSite = sqlite3_column_int(stmt, 9);

                [matchedRows addObject:@{
                    @"host": hostKey,
                    @"name": name,
                    @"value": plainVal,
                    @"enc": encData,
                    @"path": cookiePathStr,
                    @"expires": @(expiresUtc),
                    @"secure": @(isSecure != 0),
                    @"httponly": @(isHttpOnly != 0),
                    @"hasExpires": @(hasExpires != 0),
                    @"samesite": @(sameSite),
                }];
            }
            sqlite3_finalize(stmt);
            queryOk = (stepRc == SQLITE_DONE);
        }
        sqlite3_close(db);
        if (!queryOk) {
            dispatch_async(dispatch_get_main_queue(), ^{
                completion(@{ @"ok": @NO, @"errorCode": @"db_read_failed", @"importedCount": @0, @"domains": @[] });
            });
            return;
        }

        NSMutableData *derivedKey = nil;
        if (needsDecryption) {
            NSData *kcPass = overrideKeychainPassword;
            OSStatus kcStatus = errSecSuccess;
            if (!kcPass) {
                kcPass = mw_fetch_keychain_password(browser->keychain_service, browser->keychain_account, &kcStatus);
                if (!kcPass && kcStatus == errSecItemNotFound && browser->keychain_fallback_service) {
                    kcPass = mw_fetch_keychain_password(browser->keychain_fallback_service, "Chrome", &kcStatus);
                }
            }
            if (!kcPass || kcPass.length == 0) {
                NSString *code = @"keychain_error";
                if (kcStatus == errSecUserCanceled || kcStatus == errSecAuthFailed) {
                    code = @"keychain_denied";
                } else if (kcStatus == errSecItemNotFound) {
                    code = @"keychain_not_found";
                }
                dispatch_async(dispatch_get_main_queue(), ^{
                    completion(@{ @"ok": @NO, @"errorCode": code, @"importedCount": @0, @"domains": @[] });
                });
                return;
            }
            NSData *rawKey = mw_chrome_derive_aes_key(kcPass);
            if (rawKey) {
                derivedKey = [rawKey mutableCopy];
            }
        }

        NSMutableArray<NSHTTPCookie *> *cookiesToSet = [NSMutableArray arrayWithCapacity:matchedRows.count];
        NSUInteger skippedCount = 0;
        NSTimeInterval nowSec = [[NSDate date] timeIntervalSince1970];
        NSTimeInterval maxFutureSec = nowSec + 10.0 * 365.0 * 86400.0;

        for (NSDictionary *row in matchedRows) {
            NSString *host = row[@"host"];
            NSString *name = row[@"name"];
            NSString *val = row[@"value"];
            NSData *enc = row[@"enc"];
            if (val.length == 0 && enc.length > 0) {
                NSData *dec = derivedKey ? mw_chrome_decrypt_cookie_value(enc, host, derivedKey, dbVersion) : nil;
                val = dec ? mw_sanitize_cookie_value(dec) : nil;
            }
            if (!val) {
                skippedCount += 1;
                continue;
            }
            NSMutableDictionary<NSHTTPCookiePropertyKey, id> *props = [NSMutableDictionary dictionary];
            props[NSHTTPCookieName] = name;
            props[NSHTTPCookieValue] = val;
            props[NSHTTPCookieDomain] = host;
            props[NSHTTPCookiePath] = row[@"path"];
            if ([row[@"secure"] boolValue]) {
                props[NSHTTPCookieSecure] = @"TRUE";
            }
            if ([row[@"httponly"] boolValue]) {
                props[(NSHTTPCookiePropertyKey)@"HttpOnly"] = @"TRUE";
            }
            BOOL hasExp = [row[@"hasExpires"] boolValue];
            int64_t expUs = [row[@"expires"] longLongValue];
            if (hasExp && expUs > 0) {
                NSTimeInterval unixSec = (double)(expUs / 1000000LL - MW_WEBKIT_EPOCH_OFFSET_SECS);
                if (unixSec <= nowSec) {
                    skippedCount += 1;
                    continue;
                }
                if (unixSec > maxFutureSec) unixSec = maxFutureSec;
                props[NSHTTPCookieExpires] = [NSDate dateWithTimeIntervalSince1970:unixSec];
            }
            int sameSite = [row[@"samesite"] intValue];
            if (sameSite == 1) {
                props[NSHTTPCookieSameSitePolicy] = NSHTTPCookieSameSiteLax;
            } else if (sameSite == 2) {
                props[NSHTTPCookieSameSitePolicy] = NSHTTPCookieSameSiteStrict;
            }

            NSHTTPCookie *cookie = [NSHTTPCookie cookieWithProperties:props];
            if (cookie) {
                [cookiesToSet addObject:cookie];
            } else {
                skippedCount += 1;
            }
        }

        if (derivedKey && derivedKey.length > 0) {
            memset_s(derivedKey.mutableBytes, derivedKey.length, 0, derivedKey.length);
            derivedKey = nil;
        }

        dispatch_async(dispatch_get_main_queue(), ^{
            if (!store || cookiesToSet.count == 0) {
                completion(@{
                    @"ok": @YES,
                    @"importedCount": @0,
                    @"skippedCount": @(skippedCount),
                    @"domains": @[],
                });
                return;
            }
            WKHTTPCookieStore *cookieStore = store.httpCookieStore;
            dispatch_group_t grp = dispatch_group_create();
            for (NSHTTPCookie *ck in cookiesToSet) {
                dispatch_group_enter(grp);
                [cookieStore setCookie:ck completionHandler:^{
                    dispatch_group_leave(grp);
                }];
            }
            dispatch_group_notify(grp, dispatch_get_main_queue(), ^{
                /* Read-back barrier + verification: confirm which cookies actually committed
                 * inside the out-of-process WebKit NetworkProcess before reporting counts/domains. */
                [cookieStore getAllCookies:^(NSArray<NSHTTPCookie *> *committed) {
                    NSMutableSet<NSString *> *committedKeys = [NSMutableSet setWithCapacity:committed.count];
                    for (NSHTTPCookie *c in committed) {
                        NSString *dom = (c.domain ?: @"").lowercaseString;
                        while ([dom hasPrefix:@"."]) dom = [dom substringFromIndex:1];
                        [committedKeys addObject:[NSString stringWithFormat:@"%@\t%@\t%@", c.name ?: @"", dom, c.path ?: @"/"]];
                    }
                    NSMutableSet<NSString *> *verifiedKeys = [NSMutableSet set];
                    NSMutableOrderedSet<NSString *> *verifiedDomains = [NSMutableOrderedSet orderedSet];
                    NSUInteger verifiedCount = 0;
                    for (NSHTTPCookie *ck in cookiesToSet) {
                        NSString *dom = (ck.domain ?: @"").lowercaseString;
                        while ([dom hasPrefix:@"."]) dom = [dom substringFromIndex:1];
                        NSString *k = [NSString stringWithFormat:@"%@\t%@\t%@", ck.name ?: @"", dom, ck.path ?: @"/"];
                        if ([committedKeys containsObject:k] && ![verifiedKeys containsObject:k]) {
                            [verifiedKeys addObject:k];
                            verifiedCount += 1;
                            NSString *base = mw_cookie_base_domain(ck.domain);
                            if (base.length > 0) [verifiedDomains addObject:base];
                        }
                    }
                    completion(@{
                        @"ok": @YES,
                        @"importedCount": @(verifiedCount),
                        @"skippedCount": @(skippedCount),
                        @"domains": [verifiedDomains array],
                    });
                }];
            });
        });
    });
}

void mw_relay_list_cookie_domains(WKWebsiteDataStore *store,
                                  void (^completion)(NSDictionary *result)) {
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!store) {
            completion(@{ @"ok": @YES, @"domains": @[] });
            return;
        }
        [store.httpCookieStore getAllCookies:^(NSArray<NSHTTPCookie *> *cookies) {
            NSMutableDictionary<NSString *, NSNumber *> *counts = [NSMutableDictionary dictionary];
            for (NSHTTPCookie *ck in cookies) {
                NSString *base = mw_cookie_base_domain(ck.domain);
                if (base.length == 0) continue;
                counts[base] = @([counts[base] integerValue] + 1);
            }
            NSArray<NSString *> *sorted = [[counts allKeys] sortedArrayUsingSelector:@selector(compare:)];
            NSMutableArray<NSDictionary *> *out = [NSMutableArray arrayWithCapacity:sorted.count];
            for (NSString *dom in sorted) {
                [out addObject:@{
                    @"domain": dom,
                    @"cookieCount": counts[dom] ?: @0,
                }];
            }
            completion(@{ @"ok": @YES, @"domains": out });
        }];
    });
}

void mw_relay_clear_cookies_for_domain(WKWebsiteDataStore *store,
                                       NSString *domain,
                                       void (^completion)(NSDictionary *result)) {
    NSString *target = mw_cookie_base_domain(domain);
    dispatch_async(dispatch_get_main_queue(), ^{
        if (!store || target.length == 0) {
            completion(@{ @"ok": @NO, @"deletedCount": @0, @"domain": target ?: @"" });
            return;
        }
        WKHTTPCookieStore *cookieStore = store.httpCookieStore;
        dispatch_group_t allGrp = dispatch_group_create();
        __block NSUInteger deletedCookies = 0;

        dispatch_group_enter(allGrp);
        [cookieStore getAllCookies:^(NSArray<NSHTTPCookie *> *cookies) {
            NSMutableArray<NSHTTPCookie *> *matches = [NSMutableArray array];
            for (NSHTTPCookie *ck in cookies) {
                if (mw_host_matches_domain(ck.domain, target)) {
                    [matches addObject:ck];
                }
            }
            deletedCookies = matches.count;
            if (matches.count == 0) {
                dispatch_group_leave(allGrp);
                return;
            }
            dispatch_group_t delGrp = dispatch_group_create();
            for (NSHTTPCookie *ck in matches) {
                dispatch_group_enter(delGrp);
                [cookieStore deleteCookie:ck completionHandler:^{
                    dispatch_group_leave(delGrp);
                }];
            }
            dispatch_group_notify(delGrp, dispatch_get_main_queue(), ^{
                dispatch_group_leave(allGrp);
            });
        }];

        /* Also clear matching WebKit website storage records (localStorage, IndexedDB, caches, etc.). */
        dispatch_group_enter(allGrp);
        NSSet<NSString *> *allTypes = [WKWebsiteDataStore allWebsiteDataTypes];
        [store fetchDataRecordsOfTypes:allTypes completionHandler:^(NSArray<WKWebsiteDataRecord *> *records) {
            NSMutableArray<WKWebsiteDataRecord *> *matchedRecords = [NSMutableArray array];
            for (WKWebsiteDataRecord *rec in records) {
                if (mw_host_matches_domain(rec.displayName, target)) {
                    [matchedRecords addObject:rec];
                }
            }
            if (matchedRecords.count == 0) {
                dispatch_group_leave(allGrp);
                return;
            }
            [store removeDataOfTypes:allTypes forDataRecords:matchedRecords completionHandler:^{
                dispatch_group_leave(allGrp);
            }];
        }];

        dispatch_group_notify(allGrp, dispatch_get_main_queue(), ^{
            completion(@{ @"ok": @YES, @"deletedCount": @(deletedCookies), @"domain": target });
        });
    });
}

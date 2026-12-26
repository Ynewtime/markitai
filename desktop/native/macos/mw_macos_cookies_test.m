#import "mw_macos.h"
#import <CommonCrypto/CommonCryptor.h>
#import <CommonCrypto/CommonDigest.h>
#include <assert.h>
#include <sqlite3.h>
#include <stdio.h>
#include <string.h>

/* Synthetic test helper: encrypts `plaintext` with Chromium macOS v10 AES-128-CBC
 * (16-space IV), optionally prepending SHA-256(hostKey) for Chromium DB v24+. */
static NSData *encrypt_v10(NSString *plaintext, NSString *hostKey, NSData *aesKey, BOOL includeV24Prefix) {
    NSMutableData *payload = [NSMutableData data];
    if (includeV24Prefix) {
        const char *hk = hostKey.UTF8String;
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(hk, (CC_LONG)strlen(hk), digest);
        [payload appendBytes:digest length:sizeof(digest)];
    }
    NSData *plainBytes = [plaintext dataUsingEncoding:NSUTF8StringEncoding];
    [payload appendData:plainBytes];

    uint8_t iv[kCCBlockSizeAES128];
    memset(iv, ' ', sizeof(iv));

    size_t outCap = payload.length + kCCBlockSizeAES128;
    uint8_t *buf = (uint8_t *)calloc(1, outCap);
    size_t outLen = 0;
    CCCryptorStatus st = CCCrypt(
        kCCEncrypt,
        kCCAlgorithmAES128,
        kCCOptionPKCS7Padding,
        aesKey.bytes,
        kCCKeySizeAES128,
        iv,
        payload.bytes,
        payload.length,
        buf,
        outCap,
        &outLen
    );
    assert(st == kCCSuccess);

    NSMutableData *wrapped = [NSMutableData dataWithBytes:"v10" length:3];
    [wrapped appendBytes:buf length:outLen];
    free(buf);
    return wrapped;
}

static void create_synthetic_cookie_db(NSString *dbPath, NSData *aesKey) {
    sqlite3 *db = NULL;
    assert(sqlite3_open(dbPath.UTF8String, &db) == SQLITE_OK);
    const char *schema =
        "PRAGMA journal_mode=WAL;"
        "CREATE TABLE meta(key LONGVARCHAR NOT NULL UNIQUE PRIMARY KEY, value LONGVARCHAR);"
        "INSERT INTO meta(key, value) VALUES ('version', '24');"
        "CREATE TABLE cookies("
        "  host_key TEXT NOT NULL,"
        "  name TEXT NOT NULL,"
        "  value TEXT NOT NULL,"
        "  encrypted_value BLOB NOT NULL,"
        "  path TEXT NOT NULL,"
        "  expires_utc INTEGER NOT NULL,"
        "  is_secure INTEGER NOT NULL,"
        "  is_httponly INTEGER NOT NULL,"
        "  has_expires INTEGER NOT NULL,"
        "  samesite INTEGER NOT NULL"
        ");";
    assert(sqlite3_exec(db, schema, NULL, NULL, NULL) == SQLITE_OK);

    int64_t futureUs = ((int64_t)[[NSDate date] timeIntervalSince1970] + 86400LL + 11644473600LL) * 1000000LL;
    int64_t expiredUs = ((int64_t)[[NSDate date] timeIntervalSince1970] - 86400LL + 11644473600LL) * 1000000LL;

    NSData *encSess = encrypt_v10(@"sess_synthetic_value_123", @".bilibili.com", aesKey, YES);
    NSData *encBuvid = encrypt_v10(@"buvid_synthetic_456", @"www.bilibili.com", aesKey, YES);
    NSData *encBadHash = encrypt_v10(@"tampered_value", @"evil.example", aesKey, YES);
    NSData *encOther = encrypt_v10(@"other_site_tok", @".example.org", aesKey, YES);

    const char *ins =
        "INSERT INTO cookies VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10);";
    sqlite3_stmt *stmt = NULL;

    /* Row 1: valid encrypted v24 cookie on .bilibili.com */
    assert(sqlite3_prepare_v2(db, ins, -1, &stmt, NULL) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, ".bilibili.com", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, "SESSDATA", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, "", -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 4, encSess.bytes, (int)encSess.length, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, "/", -1, SQLITE_STATIC);
    sqlite3_bind_int64(stmt, 6, futureUs);
    sqlite3_bind_int(stmt, 7, 1);
    sqlite3_bind_int(stmt, 8, 1);
    sqlite3_bind_int(stmt, 9, 1);
    sqlite3_bind_int(stmt, 10, 1);
    assert(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    /* Row 2: valid encrypted v24 cookie on www.bilibili.com */
    assert(sqlite3_prepare_v2(db, ins, -1, &stmt, NULL) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, "www.bilibili.com", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, "buvid3", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, "", -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 4, encBuvid.bytes, (int)encBuvid.length, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, "/", -1, SQLITE_STATIC);
    sqlite3_bind_int64(stmt, 6, futureUs);
    sqlite3_bind_int(stmt, 7, 1);
    sqlite3_bind_int(stmt, 8, 0);
    sqlite3_bind_int(stmt, 9, 1);
    sqlite3_bind_int(stmt, 10, 1);
    assert(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    /* Row 3: expired cookie on .bilibili.com (must be skipped) */
    assert(sqlite3_prepare_v2(db, ins, -1, &stmt, NULL) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, ".bilibili.com", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, "old_cookie", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, "expired_val", -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 4, "", 0, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 5, "/", -1, SQLITE_STATIC);
    sqlite3_bind_int64(stmt, 6, expiredUs);
    sqlite3_bind_int(stmt, 7, 1);
    sqlite3_bind_int(stmt, 8, 0);
    sqlite3_bind_int(stmt, 9, 1);
    sqlite3_bind_int(stmt, 10, 1);
    assert(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    /* Row 4: tampered host_key SHA-256 prefix on .bilibili.com (must be rejected) */
    assert(sqlite3_prepare_v2(db, ins, -1, &stmt, NULL) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, ".bilibili.com", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, "tampered", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, "", -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 4, encBadHash.bytes, (int)encBadHash.length, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, "/", -1, SQLITE_STATIC);
    sqlite3_bind_int64(stmt, 6, futureUs);
    sqlite3_bind_int(stmt, 7, 1);
    sqlite3_bind_int(stmt, 8, 0);
    sqlite3_bind_int(stmt, 9, 1);
    sqlite3_bind_int(stmt, 10, 1);
    assert(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    /* Row 5: unrelated site .example.org (must not be imported when only bilibili.com selected) */
    assert(sqlite3_prepare_v2(db, ins, -1, &stmt, NULL) == SQLITE_OK);
    sqlite3_bind_text(stmt, 1, ".example.org", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 2, "other", -1, SQLITE_STATIC);
    sqlite3_bind_text(stmt, 3, "", -1, SQLITE_STATIC);
    sqlite3_bind_blob(stmt, 4, encOther.bytes, (int)encOther.length, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, "/", -1, SQLITE_STATIC);
    sqlite3_bind_int64(stmt, 6, futureUs);
    sqlite3_bind_int(stmt, 7, 1);
    sqlite3_bind_int(stmt, 8, 0);
    sqlite3_bind_int(stmt, 9, 1);
    sqlite3_bind_int(stmt, 10, 1);
    assert(sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);

    sqlite3_close(db);
}

int main(void) {
    @autoreleasepool {
        /* 1. Domain grouping & matching (including multi-tenant PSL suffixes) */
        assert([mw_cookie_base_domain(@".bilibili.com") isEqualToString:@"bilibili.com"]);
        assert([mw_cookie_base_domain(@"passport.bilibili.com") isEqualToString:@"bilibili.com"]);
        assert([mw_cookie_base_domain(@"mp.weixin.qq.com") isEqualToString:@"qq.com"]);
        assert([mw_cookie_base_domain(@"news.sina.com.cn") isEqualToString:@"sina.com.cn"]);
        assert([mw_cookie_base_domain(@"www.bbc.co.uk") isEqualToString:@"bbc.co.uk"]);
        assert([mw_cookie_base_domain(@"a.github.io") isEqualToString:@"a.github.io"]);
        assert([mw_cookie_base_domain(@"b.github.io") isEqualToString:@"b.github.io"]);
        assert([mw_cookie_base_domain(@"docs.app.vercel.app") isEqualToString:@"app.vercel.app"]);
        assert([mw_cookie_base_domain(@"127.0.0.1") isEqualToString:@"127.0.0.1"]);
        assert(mw_host_matches_domain(@".bilibili.com", @"bilibili.com"));
        assert(mw_host_matches_domain(@"api.bilibili.com", @"bilibili.com"));
        assert(!mw_host_matches_domain(@"notbilibili.com", @"bilibili.com"));
        assert(!mw_host_matches_domain(@"b.github.io", @"a.github.io"));

        /* 2. PBKDF2-SHA1 key derivation + AES-128-CBC v10 + v24 host-hash decryption */
        NSData *pw = [@"synthetic-safe-storage-passphrase" dataUsingEncoding:NSUTF8StringEncoding];
        NSData *key = mw_chrome_derive_aes_key(pw);
        assert(key != nil && key.length == 16);

        NSData *encV24 = encrypt_v10(@"hello-v24-cookie", @".bilibili.com", key, YES);
        NSData *decV24 = mw_chrome_decrypt_cookie_value(encV24, @".bilibili.com", key, 24);
        assert(decV24 != nil);
        assert([[[NSString alloc] initWithData:decV24 encoding:NSUTF8StringEncoding] isEqualToString:@"hello-v24-cookie"]);

        /* Mismatched host_key or truncated (<32B) plaintext on v24 must fail strictly */
        NSData *badV24 = mw_chrome_decrypt_cookie_value(encV24, @".other.com", key, 24);
        assert(badV24 == nil);
        NSData *shortV24 = encrypt_v10(@"short", @".bilibili.com", key, NO);
        assert(mw_chrome_decrypt_cookie_value(shortV24, @".bilibili.com", key, 24) == nil);

        /* Legacy v23 (no SHA-256 prefix) still decrypts cleanly */
        NSData *encV23 = encrypt_v10(@"hello-v23-cookie", @".bilibili.com", key, NO);
        NSData *decV23 = mw_chrome_decrypt_cookie_value(encV23, @".bilibili.com", key, 23);
        assert(decV23 != nil);
        assert([[[NSString alloc] initWithData:decV23 encoding:NSUTF8StringEncoding] isEqualToString:@"hello-v23-cookie"]);

        /* 3. Synthetic Application Support profile & site discovery + traversal defense */
        NSString *root = [NSTemporaryDirectory() stringByAppendingPathComponent:
                          [NSString stringWithFormat:@"mw-cookies-test-%@", [[NSUUID UUID] UUIDString]]];
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *chromeDir = [root stringByAppendingPathComponent:@"Google/Chrome"];
        NSString *profDir = [chromeDir stringByAppendingPathComponent:@"Profile 1"];
        assert([fm createDirectoryAtPath:profDir withIntermediateDirectories:YES attributes:nil error:nil]);

        NSString *localState = @"{\"profile\":{\"info_cache\":{\"Profile 1\":{\"name\":\"Work\",\"user_name\":\"work@example.test\"}}}}";
        assert([[localState dataUsingEncoding:NSUTF8StringEncoding]
                writeToFile:[chromeDir stringByAppendingPathComponent:@"Local State"]
                atomically:YES]);

        create_synthetic_cookie_db([profDir stringByAppendingPathComponent:@"Cookies"], key);

        NSDictionary *profRes = mw_chrome_list_profiles_in(root);
        assert([profRes[@"ok"] boolValue]);
        NSArray *profiles = profRes[@"profiles"];
        assert(profiles.count == 1);
        assert([profiles[0][@"id"] isEqualToString:@"chrome::Profile 1"]);
        assert([profiles[0][@"profileName"] isEqualToString:@"Work"]);
        assert([profiles[0][@"browserName"] isEqualToString:@"Google Chrome"]);

        /* Path traversal profile IDs must be rejected */
        NSDictionary *travRes = mw_chrome_list_sites_in(root, @"chrome::../Profile 1");
        assert(![travRes[@"ok"] boolValue]);
        NSDictionary *unknownBrowser = mw_chrome_list_sites_in(root, @"safari::Default");
        assert(![unknownBrowser[@"ok"] boolValue]);

        /* Site listing groups subdomains, excludes expired rows, requires no Keychain, reports maxDomains=64 */
        NSDictionary *sitesRes = mw_chrome_list_sites_in(root, @"chrome::Profile 1");
        assert([sitesRes[@"ok"] boolValue]);
        assert([sitesRes[@"maxDomains"] integerValue] == 64);
        NSArray *sites = sitesRes[@"sites"];
        assert(sites.count == 2);
        assert([sites[0][@"domain"] isEqualToString:@"bilibili.com"]);
        assert([sites[0][@"cookieCount"] integerValue] == 3); /* SESSDATA + buvid3 + tampered (all non-expired) */
        assert([sites[1][@"domain"] isEqualToString:@"example.org"]);
        assert([sites[1][@"cookieCount"] integerValue] == 1);

        /* 4. Network/Cookies takes precedence over legacy Cookies, and partitioned rows are excluded */
        NSString *netDir = [profDir stringByAppendingPathComponent:@"Network"];
        assert([fm createDirectoryAtPath:netDir withIntermediateDirectories:YES attributes:nil error:nil]);
        NSString *netDbPath = [netDir stringByAppendingPathComponent:@"Cookies"];
        {
            sqlite3 *ndb = NULL;
            assert(sqlite3_open(netDbPath.UTF8String, &ndb) == SQLITE_OK);
            int64_t futureUs = ((int64_t)[[NSDate date] timeIntervalSince1970] + 86400LL + 11644473600LL) * 1000000LL;
            const char *nschema =
                "CREATE TABLE meta(key LONGVARCHAR NOT NULL UNIQUE PRIMARY KEY, value LONGVARCHAR);"
                "INSERT INTO meta(key, value) VALUES ('version', '24');"
                "CREATE TABLE cookies("
                "  host_key TEXT NOT NULL, name TEXT NOT NULL, value TEXT NOT NULL, encrypted_value BLOB NOT NULL,"
                "  path TEXT NOT NULL, expires_utc INTEGER NOT NULL, is_secure INTEGER NOT NULL,"
                "  is_httponly INTEGER NOT NULL, has_expires INTEGER NOT NULL, samesite INTEGER NOT NULL,"
                "  top_frame_site_key TEXT NOT NULL DEFAULT '', last_update_utc INTEGER NOT NULL DEFAULT 0"
                ");";
            assert(sqlite3_exec(ndb, nschema, NULL, NULL, NULL) == SQLITE_OK);
            sqlite3_stmt *nst = NULL;
            const char *nins = "INSERT INTO cookies VALUES (?1, ?2, ?3, X'', '/', ?4, 1, 1, 1, 1, ?5, ?6);";
            /* Primary unpartitioned cookie on .fresh.example */
            assert(sqlite3_prepare_v2(ndb, nins, -1, &nst, NULL) == SQLITE_OK);
            sqlite3_bind_text(nst, 1, ".fresh.example", -1, SQLITE_STATIC);
            sqlite3_bind_text(nst, 2, "sid", -1, SQLITE_STATIC);
            sqlite3_bind_text(nst, 3, "primary", -1, SQLITE_STATIC);
            sqlite3_bind_int64(nst, 4, futureUs);
            sqlite3_bind_text(nst, 5, "", -1, SQLITE_STATIC);
            sqlite3_bind_int64(nst, 6, 200);
            assert(sqlite3_step(nst) == SQLITE_DONE);
            sqlite3_finalize(nst);
            /* Partitioned cookie (must be filtered out) */
            assert(sqlite3_prepare_v2(ndb, nins, -1, &nst, NULL) == SQLITE_OK);
            sqlite3_bind_text(nst, 1, ".partitioned.example", -1, SQLITE_STATIC);
            sqlite3_bind_text(nst, 2, "chips", -1, SQLITE_STATIC);
            sqlite3_bind_text(nst, 3, "part", -1, SQLITE_STATIC);
            sqlite3_bind_int64(nst, 4, futureUs);
            sqlite3_bind_text(nst, 5, "https://embedder.example", -1, SQLITE_STATIC);
            sqlite3_bind_int64(nst, 6, 100);
            assert(sqlite3_step(nst) == SQLITE_DONE);
            sqlite3_finalize(nst);
            sqlite3_close(ndb);
        }
        NSDictionary *netSitesRes = mw_chrome_list_sites_in(root, @"chrome::Profile 1");
        assert([netSitesRes[@"ok"] boolValue]);
        NSArray *netSites = netSitesRes[@"sites"];
        assert(netSites.count == 1);
        assert([netSites[0][@"domain"] isEqualToString:@"fresh.example"]);

        /* 5. Active WAL writer kept open concurrently: Online Backup API reads live committed WAL rows cleanly */
        {
            sqlite3 *liveWriter = NULL;
            assert(sqlite3_open(netDbPath.UTF8String, &liveWriter) == SQLITE_OK);
            assert(sqlite3_exec(liveWriter, "PRAGMA journal_mode=WAL;", NULL, NULL, NULL) == SQLITE_OK);
            int64_t futureUs = ((int64_t)[[NSDate date] timeIntervalSince1970] + 86400LL + 11644473600LL) * 1000000LL;
            sqlite3_stmt *wst = NULL;
            const char *wins = "INSERT INTO cookies VALUES (?1, 'live', 'ok', X'', '/', ?2, 1, 1, 1, 1, '', 300);";
            assert(sqlite3_prepare_v2(liveWriter, wins, -1, &wst, NULL) == SQLITE_OK);
            sqlite3_bind_text(wst, 1, "tenant1.github.io", -1, SQLITE_STATIC);
            sqlite3_bind_int64(wst, 2, futureUs);
            assert(sqlite3_step(wst) == SQLITE_DONE);
            sqlite3_finalize(wst);

            /* Keep liveWriter open (uncheckpointed WAL!) while listing sites */
            NSDictionary *walRes = mw_chrome_list_sites_in(root, @"chrome::Profile 1");
            assert([walRes[@"ok"] boolValue]);
            NSArray *walSites = walRes[@"sites"];
            assert(walSites.count == 2);
            BOOL sawTenant = NO;
            for (NSDictionary *entry in walSites) {
                if ([entry[@"domain"] isEqualToString:@"tenant1.github.io"]) sawTenant = YES;
            }
            assert(sawTenant);
            sqlite3_close(liveWriter);
        }

        /* 6. Unbounded site listing (>64 sites) + explicit too_many_domains rejection on >64 unique domains */
        {
            sqlite3 *manyDb = NULL;
            assert(sqlite3_open(netDbPath.UTF8String, &manyDb) == SQLITE_OK);
            int64_t futureUs = ((int64_t)[[NSDate date] timeIntervalSince1970] + 86400LL + 11644473600LL) * 1000000LL;
            sqlite3_stmt *mst = NULL;
            const char *mins = "INSERT INTO cookies VALUES (?1, 'k', 'v', X'', '/', ?2, 1, 1, 1, 1, '', 400);";
            for (int i = 1; i <= 70; i++) {
                NSString *host = [NSString stringWithFormat:@".site%02d.example", i];
                assert(sqlite3_prepare_v2(manyDb, mins, -1, &mst, NULL) == SQLITE_OK);
                sqlite3_bind_text(mst, 1, host.UTF8String, -1, SQLITE_TRANSIENT);
                sqlite3_bind_int64(mst, 2, futureUs);
                assert(sqlite3_step(mst) == SQLITE_DONE);
                sqlite3_finalize(mst);
            }
            sqlite3_close(manyDb);

            /* list_sites must return all matching domains without truncating at 64, and report maxDomains=64 */
            NSDictionary *manyRes = mw_chrome_list_sites_in(root, @"chrome::Profile 1");
            assert([manyRes[@"ok"] boolValue]);
            assert([manyRes[@"maxDomains"] integerValue] == 64);
            NSArray *manySites = manyRes[@"sites"];
            assert(manySites.count == 72); /* fresh.example + tenant1.github.io + 70 synthetic domains */

            /* 65 unique domains must fail explicitly with too_many_domains (no silent truncation) */
            NSMutableArray<NSString *> *tooMany = [NSMutableArray arrayWithCapacity:65];
            for (int i = 1; i <= 65; i++) {
                [tooMany addObject:[NSString stringWithFormat:@"site%02d.example", i]];
            }
            __block NSDictionary *overResult = nil;
            mw_chrome_import_cookies_in(root, @"chrome::Profile 1", tooMany, nil, pw, ^(NSDictionary *res) {
                overResult = res;
            });
            for (int spin = 0; spin < 100 && overResult == nil; spin++) {
                [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.01]];
            }
            assert(overResult != nil);
            assert(![overResult[@"ok"] boolValue]);
            assert([overResult[@"errorCode"] isEqualToString:@"too_many_domains"]);
            assert([overResult[@"maxDomains"] integerValue] == 64);
            assert([overResult[@"importedCount"] integerValue] == 0);
            assert([overResult[@"domains"] isKindOfClass:[NSArray class]] && [(NSArray *)overResult[@"domains"] count] == 0);

            /* 68 raw inputs that deduplicate to exactly 64 unique base domains must NOT trigger too_many_domains */
            NSMutableArray<NSString *> *dedup64 = [NSMutableArray arrayWithCapacity:68];
            for (int i = 1; i <= 64; i++) {
                [dedup64 addObject:[NSString stringWithFormat:@"site%02d.example", i]];
            }
            for (int i = 1; i <= 4; i++) {
                [dedup64 addObject:[NSString stringWithFormat:@"sub.site%02d.example", i]];
            }
            __block NSDictionary *exactResult = nil;
            mw_chrome_import_cookies_in(root, @"chrome::Profile 1", dedup64, nil, pw, ^(NSDictionary *res) {
                exactResult = res;
            });
            for (int spin = 0; spin < 200 && exactResult == nil; spin++) {
                [[NSRunLoop mainRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
            }
            assert(exactResult != nil);
            assert([exactResult[@"ok"] boolValue]);
        }

        [fm removeItemAtPath:root error:nil];
        printf("mw_macos_cookies_test: all assertions passed\n");
    }
    return 0;
}

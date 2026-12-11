#include "mw_core.h"

#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <bcrypt.h>
#include <iphlpapi.h>
#else
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#if defined(__linux__)
#include <sys/random.h>
#endif
#include <sys/socket.h>
#include <unistd.h>
#endif

bool mw_new_token(char out[MW_TOKEN_HEX_LEN + 1]) {
    if (!out) return false;
    out[0] = '\0';
    unsigned char raw[32];
#ifdef _WIN32
    if (BCryptGenRandom(NULL, raw, (ULONG)sizeof(raw), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
        return false;
    }
#elif defined(__APPLE__)
    arc4random_buf(raw, sizeof(raw));
#elif defined(__linux__)
    size_t got = 0;
    while (got < sizeof(raw)) {
        ssize_t r = getrandom(raw + got, sizeof(raw) - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    size_t got = 0;
    while (got < sizeof(raw)) {
        ssize_t r = read(fd, raw + got, sizeof(raw) - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        if (r == 0) {
            close(fd);
            return false;
        }
        got += (size_t)r;
    }
    close(fd);
#endif
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(raw); i++) {
        out[2 * i] = HEX[(raw[i] >> 4) & 0xF];
        out[2 * i + 1] = HEX[raw[i] & 0xF];
    }
    out[MW_TOKEN_HEX_LEN] = '\0';
    return true;
}

#ifdef _WIN32
/* Check TCP listener tables (IPv4 + IPv6) without calling listen(), which on Windows
 * would trigger Windows Defender Firewall notifications for wildcard binds. Matches
 * desktop/web/port_windows.go. */
static bool win_port_listened(uint16_t port) {
    ULONG families[2] = { AF_INET, AF_INET6 };
    for (int f = 0; f < 2; f++) {
        DWORD size = 16384;
        void *buf = NULL;
        DWORD rc = ERROR_INSUFFICIENT_BUFFER;
        for (int attempt = 0; attempt < 4; attempt++) {
            free(buf);
            buf = malloc(size);
            if (!buf) break;
            rc = GetExtendedTcpTable(buf, &size, FALSE, families[f], TCP_TABLE_OWNER_PID_LISTENER, 0);
            if (rc != ERROR_INSUFFICIENT_BUFFER) break;
        }
        if (buf && rc == NO_ERROR) {
            if (families[f] == AF_INET) {
                MIB_TCPTABLE_OWNER_PID *tbl = (MIB_TCPTABLE_OWNER_PID *)buf;
                for (DWORD i = 0; i < tbl->dwNumEntries; i++) {
                    uint16_t lp = ntohs((u_short)(tbl->table[i].dwLocalPort & 0xFFFFu));
                    if (lp == port) {
                        free(buf);
                        return true;
                    }
                }
            } else {
                MIB_TCP6TABLE_OWNER_PID *tbl = (MIB_TCP6TABLE_OWNER_PID *)buf;
                for (DWORD i = 0; i < tbl->dwNumEntries; i++) {
                    uint16_t lp = ntohs((u_short)(tbl->table[i].dwLocalPort & 0xFFFFu));
                    if (lp == port) {
                        free(buf);
                        return true;
                    }
                }
            }
        }
        free(buf);
    }
    return false;
}

static bool win_port_bindable(uint16_t port) {
    mw_winsock_init();
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bool ok = (bind(s, (struct sockaddr *)&addr, (int)sizeof(addr)) == 0);
    closesocket(s);
    return ok;
}

bool mw_port_free(uint16_t port) {
    if (port == 0) return false;
    return !win_port_listened(port) && win_port_bindable(port);
}
#else
bool mw_port_free(uint16_t port) {
    if (port == 0) return false;
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return false;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_ANY);

    bool ok = (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(s, 1) == 0);
    close(s);
    if (!ok) return false;

    /* Also check 127.0.0.1 explicitly in case a socket is bound only to loopback. */
    s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return false;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ok = (bind(s, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(s, 1) == 0);
    close(s);
    return ok;
}
#endif

uint16_t mw_pick_port(uint16_t remembered) {
    if (remembered != 0 && remembered != MW_CLI_PORT && mw_port_free(remembered)) {
        return remembered;
    }
    for (uint16_t p = MW_FIRST_PORT; p < MW_FIRST_PORT + MW_FIRST_PORTS; p++) {
        if (mw_port_free(p)) {
            return p;
        }
    }
    for (int i = 0; i < 8; i++) {
#ifdef _WIN32
        mw_winsock_init();
        SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (s == INVALID_SOCKET) return 0;
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(s, (struct sockaddr *)&addr, (int)sizeof(addr)) != 0) {
            closesocket(s);
            return 0;
        }
        int slen = (int)sizeof(addr);
        uint16_t p = 0;
        if (getsockname(s, (struct sockaddr *)&addr, &slen) == 0) {
            p = ntohs(addr.sin_port);
        }
        closesocket(s);
#else
        int s = socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) return 0;
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(s, 1) != 0) {
            close(s);
            return 0;
        }
        socklen_t slen = sizeof(addr);
        uint16_t p = 0;
        if (getsockname(s, (struct sockaddr *)&addr, &slen) == 0) {
            p = ntohs(addr.sin_port);
        }
        close(s);
#endif
        if (p != 0 && p != MW_CLI_PORT && mw_port_free(p)) {
            return p;
        }
    }
    return 0;
}

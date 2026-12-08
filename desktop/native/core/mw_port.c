#include "mw_core.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

void mw_new_token(char out[MW_TOKEN_HEX_LEN + 1]) {
    unsigned char raw[32];
#if defined(__APPLE__)
    arc4random_buf(raw, sizeof(raw));
#else
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    size_t got = 0;
    if (fd >= 0) {
        while (got < sizeof(raw)) {
            ssize_t r = read(fd, raw + got, sizeof(raw) - got);
            if (r <= 0) break;
            got += (size_t)r;
        }
        close(fd);
    }
    while (got < sizeof(raw)) {
        raw[got++] = (unsigned char)(rand() & 0xFF);
    }
#endif
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof(raw); i++) {
        out[2 * i] = HEX[(raw[i] >> 4) & 0xF];
        out[2 * i + 1] = HEX[raw[i] & 0xF];
    }
    out[MW_TOKEN_HEX_LEN] = '\0';
}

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
        if (p != 0 && p != MW_CLI_PORT && mw_port_free(p)) {
            return p;
        }
    }
    return 0;
}

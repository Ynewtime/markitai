#include "mw_core.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *cmd_wire(mw_inst_cmd_t cmd) {
    switch (cmd) {
        case MW_INST_QUIT_NOW:   return "quit-now\n";
        case MW_INST_IS_RUNNING: return "is-running\n";
        default:                 return "focus\n";
    }
}

#ifdef _WIN32
#include <sddl.h>

static void win_inst_hash(const char *lock_dir, char hex_out[33]) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0xcbf29ce484222325ULL ^ 0x9e3779b97f4a7c15ULL;
    size_t len = strlen(lock_dir);
    while (len > 1 && (lock_dir[len - 1] == '\\' || lock_dir[len - 1] == '/')) {
        if (len == 3 && lock_dir[1] == ':') break;
        len--;
    }
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)lock_dir[i];
        if (c == '/') c = '\\';
        c = (unsigned char)tolower(c);
        h1 ^= (uint64_t)c;
        h1 *= 1099511628211ULL;
        h2 ^= (uint64_t)c + 0x37u;
        h2 *= 0x100000001b3ULL;
    }
    snprintf(hex_out, 33, "%016llx%016llx",
             (unsigned long long)h1, (unsigned long long)h2);
}

struct mw_instance {
    HANDLE mutex;
    HANDLE pipe;
    HANDLE wake_event;
    HANDLE thread;
    wchar_t pipe_name[128];
    bool listening;
    mw_inst_cb cb;
    void *ctx;
};

static bool send_to_existing_win(const wchar_t *pipe_name, mw_inst_cmd_t cmd) {
    const char *msg = cmd_wire(cmd);
    DWORD msg_len = (DWORD)strlen(msg);
    for (int attempt = 0; attempt < 10; attempt++) {
        HANDLE h = CreateFileW(pipe_name, GENERIC_WRITE, 0, NULL, OPEN_EXISTING, 0, NULL);
        if (h != INVALID_HANDLE_VALUE) {
            DWORD written = 0;
            BOOL ok = WriteFile(h, msg, msg_len, &written, NULL);
            if (ok && written == msg_len) {
                FlushFileBuffers(h);
                CloseHandle(h);
                return true;
            }
            CloseHandle(h);
            Sleep(50);
            continue;
        }
        DWORD err = GetLastError();
        if (err == ERROR_PIPE_BUSY) {
            WaitNamedPipeW(pipe_name, 100);
        } else {
            Sleep(50);
        }
    }
    return false;
}

mw_instance_t *mw_instance_acquire(const char *lock_dir, mw_inst_cmd_t cmd_if_held, bool *out_already_running) {
    if (out_already_running) *out_already_running = false;
    if (!lock_dir || !lock_dir[0]) return NULL;
    if (mw_mkdir_p(lock_dir, 0700) != 0) return NULL;

    char hash[33];
    win_inst_hash(lock_dir, hash);
    DWORD session_id = 0;
    (void)ProcessIdToSessionId(GetCurrentProcessId(), &session_id);
    char mname_u8[96];
    char pname_u8[112];
    snprintf(mname_u8, sizeof(mname_u8), "Local\\MarkitaiInst-%s", hash);
    snprintf(pname_u8, sizeof(pname_u8), "\\\\.\\pipe\\MarkitaiInst-s%lu-%s",
             (unsigned long)session_id, hash);

    wchar_t *wmname = mw_utf8_to_wide(mname_u8);
    wchar_t *wpname = mw_utf8_to_wide(pname_u8);
    if (!wmname || !wpname) {
        free(wmname);
        free(wpname);
        return NULL;
    }

    HANDLE mtx = CreateMutexW(NULL, FALSE, wmname);
    DWORD err = mtx ? GetLastError() : GetLastError();
    free(wmname);
    if (!mtx) {
        free(wpname);
        return NULL;
    }
    if (err == ERROR_ALREADY_EXISTS) {
        CloseHandle(mtx);
        if (out_already_running) *out_already_running = true;
        if (cmd_if_held != MW_INST_IS_RUNNING) {
            send_to_existing_win(wpname, cmd_if_held);
        }
        free(wpname);
        return NULL;
    }

    mw_instance_t *inst = (mw_instance_t *)calloc(1, sizeof(*inst));
    if (!inst) {
        CloseHandle(mtx);
        free(wpname);
        return NULL;
    }
    inst->mutex = mtx;
    inst->pipe = INVALID_HANDLE_VALUE;
    inst->wake_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    wcsncpy(inst->pipe_name, wpname, sizeof(inst->pipe_name) / sizeof(inst->pipe_name[0]) - 1);
    free(wpname);

    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    PSECURITY_DESCRIPTOR sd = NULL;
    if (ConvertStringSecurityDescriptorToSecurityDescriptorW(
            L"D:(A;;GA;;;OW)", SDDL_REVISION_1, &sd, NULL)) {
        sa.lpSecurityDescriptor = sd;
    }

    inst->pipe = CreateNamedPipeW(
        inst->pipe_name,
        PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
        1,
        0,
        256,
        0,
        sd ? &sa : NULL
    );
    if (sd) LocalFree(sd);
    return inst;
}

static void drain_cancelled_io(HANDLE pipe, OVERLAPPED *ov) {
    CancelIo(pipe);
    DWORD dummy = 0;
    (void)GetOverlappedResult(pipe, ov, &dummy, TRUE);
}

static unsigned __stdcall instance_thread_win(void *arg) {
    mw_instance_t *inst = (mw_instance_t *)arg;
    HANDLE io_ev = CreateEventW(NULL, TRUE, FALSE, NULL);
    if (!io_ev) return 0;

    while (inst->pipe != INVALID_HANDLE_VALUE) {
        ResetEvent(io_ev);
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        ov.hEvent = io_ev;

        BOOL connected = ConnectNamedPipe(inst->pipe, &ov);
        if (!connected) {
            DWORD err = GetLastError();
            if (err == ERROR_IO_PENDING) {
                HANDLE waits[2] = { inst->wake_event, io_ev };
                DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
                if (w != WAIT_OBJECT_0 + 1) {
                    drain_cancelled_io(inst->pipe, &ov);
                    break;
                }
                DWORD dummy = 0;
                if (!GetOverlappedResult(inst->pipe, &ov, &dummy, FALSE)) {
                    DisconnectNamedPipe(inst->pipe);
                    continue;
                }
            } else if (err != ERROR_PIPE_CONNECTED) {
                if (WaitForSingleObject(inst->wake_event, 20) == WAIT_OBJECT_0) break;
                continue;
            }
        }

        char buf[64];
        size_t len = 0;
        bool waking = false;
        int64_t deadline = mw_now_ms() + 250;
        while (len + 1 < sizeof(buf)) {
            int64_t rem = deadline - mw_now_ms();
            if (rem <= 0) break;
            ResetEvent(io_ev);
            memset(&ov, 0, sizeof(ov));
            ov.hEvent = io_ev;
            DWORD n = 0;
            BOOL ok = ReadFile(inst->pipe, buf + len, (DWORD)(sizeof(buf) - 1 - len), &n, &ov);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    HANDLE waits[2] = { inst->wake_event, io_ev };
                    DWORD w = WaitForMultipleObjects(2, waits, FALSE, (DWORD)rem);
                    if (w == WAIT_OBJECT_0) {
                        drain_cancelled_io(inst->pipe, &ov);
                        waking = true;
                        break;
                    }
                    if (w != WAIT_OBJECT_0 + 1) {
                        drain_cancelled_io(inst->pipe, &ov);
                        break;
                    }
                    if (!GetOverlappedResult(inst->pipe, &ov, &n, FALSE)) {
                        break;
                    }
                } else {
                    break;
                }
            }
            if (n == 0) break;
            len += (size_t)n;
            if (memchr(buf, '\n', len) != NULL) break;
        }
        DisconnectNamedPipe(inst->pipe);
        if (waking) break;

        if (len > 0 && inst->cb) {
            buf[len] = '\0';
            char *nl = strchr(buf, '\n');
            if (nl) *nl = '\0';
            size_t cmd_len = strlen(buf);
            if (cmd_len > 0 && buf[cmd_len - 1] == '\r') buf[cmd_len - 1] = '\0';
            if (strcmp(buf, "quit-now") == 0) {
                inst->cb(MW_INST_QUIT_NOW, inst->ctx);
            } else if (strcmp(buf, "is-running") == 0) {
                inst->cb(MW_INST_IS_RUNNING, inst->ctx);
            } else if (strcmp(buf, "focus") == 0) {
                inst->cb(MW_INST_FOCUS, inst->ctx);
            }
        }
    }

    CloseHandle(io_ev);
    return 0;
}

void mw_instance_listen(mw_instance_t *inst, mw_inst_cb cb, void *ctx) {
    if (!inst || inst->listening) return;
    inst->cb = cb;
    inst->ctx = ctx;
    if (inst->pipe != INVALID_HANDLE_VALUE) {
        uintptr_t th = _beginthreadex(NULL, 0, instance_thread_win, inst, 0, NULL);
        if (th != 0) {
            inst->thread = (HANDLE)th;
            inst->listening = true;
        }
    }
}

void mw_instance_release(mw_instance_t *inst) {
    if (!inst) return;
    if (inst->wake_event) SetEvent(inst->wake_event);
    if (inst->listening && inst->thread) {
        WaitForSingleObject(inst->thread, INFINITE);
        CloseHandle(inst->thread);
        inst->thread = NULL;
        inst->listening = false;
    }
    if (inst->pipe != INVALID_HANDLE_VALUE) CloseHandle(inst->pipe);
    if (inst->wake_event) CloseHandle(inst->wake_event);
    if (inst->mutex) CloseHandle(inst->mutex);
    free(inst);
}

#else /* POSIX */

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

static int64_t inst_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

struct mw_instance {
    int lock_fd;
    int srv_fd;
    int wake_pipe[2];
    char sock_path[256];
    pthread_t thread;
    bool listening;
    mw_inst_cb cb;
    void *ctx;
};

static bool send_to_existing(const char *sock_path, mw_inst_cmd_t cmd) {
    if (strlen(sock_path) >= sizeof(((struct sockaddr_un *)0)->sun_path)) return false;
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return false;
    }
    const char *msg = cmd_wire(cmd);
    if (write(fd, msg, strlen(msg)) < 0) {}
    close(fd);
    return true;
}

mw_instance_t *mw_instance_acquire(const char *lock_dir, mw_inst_cmd_t cmd_if_held, bool *out_already_running) {
    if (out_already_running) *out_already_running = false;
    if (!lock_dir || !lock_dir[0]) return NULL;
    if (mw_mkdir_p(lock_dir, 0700) != 0) return NULL;

    char lock_path[1040];
    snprintf(lock_path, sizeof(lock_path), "%s/instance.lock", lock_dir);
    int fd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return NULL;

    char sock_path[256];
    snprintf(sock_path, sizeof(sock_path), "%s/instance.sock", lock_dir);

    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        close(fd);
        if (out_already_running) *out_already_running = true;
        if (cmd_if_held != MW_INST_IS_RUNNING) {
            send_to_existing(sock_path, cmd_if_held);
        }
        return NULL;
    }

    mw_instance_t *inst = (mw_instance_t *)calloc(1, sizeof(*inst));
    if (!inst) {
        close(fd);
        return NULL;
    }
    inst->lock_fd = fd;
    inst->srv_fd = -1;
    inst->wake_pipe[0] = -1;
    inst->wake_pipe[1] = -1;

    if (strlen(sock_path) < sizeof(((struct sockaddr_un *)0)->sun_path)) {
        snprintf(inst->sock_path, sizeof(inst->sock_path), "%s", sock_path);
        unlink(inst->sock_path);
        int srv = socket(AF_UNIX, SOCK_STREAM, 0);
        if (srv >= 0) {
            fcntl(srv, F_SETFD, FD_CLOEXEC);
            int sfl = fcntl(srv, F_GETFL, 0);
            if (sfl >= 0) (void)fcntl(srv, F_SETFL, sfl | O_NONBLOCK);
            struct sockaddr_un addr;
            memset(&addr, 0, sizeof(addr));
            addr.sun_family = AF_UNIX;
            memcpy(addr.sun_path, inst->sock_path, strlen(inst->sock_path) + 1);
            if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) == 0 && listen(srv, 8) == 0) {
                inst->srv_fd = srv;
            } else {
                close(srv);
            }
        }
    }
    if (pipe(inst->wake_pipe) == 0) {
        fcntl(inst->wake_pipe[0], F_SETFD, FD_CLOEXEC);
        fcntl(inst->wake_pipe[1], F_SETFD, FD_CLOEXEC);
    }
    return inst;
}

static void *instance_thread(void *arg) {
    mw_instance_t *inst = (mw_instance_t *)arg;
    for (;;) {
        struct pollfd fds[2];
        int nfds = 0;
        if (inst->wake_pipe[0] >= 0) {
            fds[nfds].fd = inst->wake_pipe[0];
            fds[nfds].events = POLLIN;
            nfds++;
        }
        if (inst->srv_fd >= 0) {
            fds[nfds].fd = inst->srv_fd;
            fds[nfds].events = POLLIN;
            nfds++;
        }
        if (nfds == 0) break;
        if (poll(fds, (nfds_t)nfds, -1) <= 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (inst->wake_pipe[0] >= 0 && (fds[0].revents & (POLLIN | POLLHUP))) {
            break;
        }
        int sidx = (inst->wake_pipe[0] >= 0) ? 1 : 0;
        if (inst->srv_fd >= 0 && (fds[sidx].revents & POLLIN)) {
            int cfd = accept(inst->srv_fd, NULL, NULL);
            if (cfd >= 0) {
                (void)fcntl(cfd, F_SETFD, FD_CLOEXEC);
                int cfl = fcntl(cfd, F_GETFL, 0);
                if (cfl >= 0) (void)fcntl(cfd, F_SETFL, cfl | O_NONBLOCK);

                char buf[64];
                size_t len = 0;
                bool complete = false;
                bool waking = false;
                int64_t deadline = inst_now_ms() + 250;
                while (len + 1 < sizeof(buf)) {
                    int64_t rem = deadline - inst_now_ms();
                    if (rem <= 0) break;
                    struct pollfd cfds[2];
                    int cnfds = 0;
                    if (inst->wake_pipe[0] >= 0) {
                        cfds[cnfds].fd = inst->wake_pipe[0];
                        cfds[cnfds].events = POLLIN;
                        cfds[cnfds].revents = 0;
                        cnfds++;
                    }
                    int cidx = cnfds;
                    cfds[cnfds].fd = cfd;
                    cfds[cnfds].events = POLLIN;
                    cfds[cnfds].revents = 0;
                    cnfds++;
                    int pr = poll(cfds, (nfds_t)cnfds, (int)rem);
                    if (pr < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (pr == 0) break;
                    if (inst->wake_pipe[0] >= 0 && (cfds[0].revents & (POLLIN | POLLHUP))) {
                        waking = true;
                        break;
                    }
                    if (cfds[cidx].revents & (POLLIN | POLLHUP | POLLERR)) {
                        ssize_t n = read(cfd, buf + len, sizeof(buf) - 1 - len);
                        if (n > 0) {
                            len += (size_t)n;
                            if (memchr(buf, '\n', len) != NULL) {
                                complete = true;
                                break;
                            }
                        } else if (n == 0) {
                            if (len > 0) complete = true;
                            break;
                        } else if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                            continue;
                        } else {
                            break;
                        }
                    }
                }
                close(cfd);
                if (waking) break;
                if (complete && inst->cb) {
                    buf[len] = '\0';
                    char *nl = strchr(buf, '\n');
                    if (nl) *nl = '\0';
                    size_t cmd_len = strlen(buf);
                    if (cmd_len > 0 && buf[cmd_len - 1] == '\r') {
                        buf[cmd_len - 1] = '\0';
                    }
                    if (strcmp(buf, "quit-now") == 0) {
                        inst->cb(MW_INST_QUIT_NOW, inst->ctx);
                    } else if (strcmp(buf, "is-running") == 0) {
                        inst->cb(MW_INST_IS_RUNNING, inst->ctx);
                    } else if (strcmp(buf, "focus") == 0) {
                        inst->cb(MW_INST_FOCUS, inst->ctx);
                    }
                }
            }
        }
    }
    return NULL;
}

void mw_instance_listen(mw_instance_t *inst, mw_inst_cb cb, void *ctx) {
    if (!inst || inst->listening) return;
    inst->cb = cb;
    inst->ctx = ctx;
    if (inst->srv_fd >= 0 && pthread_create(&inst->thread, NULL, instance_thread, inst) == 0) {
        inst->listening = true;
    }
}

void mw_instance_release(mw_instance_t *inst) {
    if (!inst) return;
    if (inst->wake_pipe[1] >= 0) {
        char b = 1;
        if (write(inst->wake_pipe[1], &b, 1) < 0) {}
    }
    if (inst->listening) {
        pthread_join(inst->thread, NULL);
        inst->listening = false;
    }
    if (inst->wake_pipe[0] >= 0) close(inst->wake_pipe[0]);
    if (inst->wake_pipe[1] >= 0) close(inst->wake_pipe[1]);
    if (inst->srv_fd >= 0) {
        close(inst->srv_fd);
        if (inst->sock_path[0]) unlink(inst->sock_path);
    }
    if (inst->lock_fd >= 0) {
        flock(inst->lock_fd, LOCK_UN);
        close(inst->lock_fd);
    }
    free(inst);
}

#endif

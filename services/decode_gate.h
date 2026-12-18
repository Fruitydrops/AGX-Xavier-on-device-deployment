// Private SOCK_SEQPACKET from the parent. Each packet replaces the previous
// CLOCK_MONOTONIC deadline. EOF or timeout always releases the decode loop.
#include <sys/socket.h>
#include <poll.h>
#include <time.h>
#include <cstdlib>
#include <cstdio>
#include <cstdint>

static void ff_before_decode() {
    static const char * value = std::getenv("FF_GATE_FD");
    if (!value) return;
    static const int fd = std::atoi(value);
    int64_t deadline = 0;
    auto now = []() -> int64_t {
        timespec t{};
        clock_gettime(CLOCK_MONOTONIC, &t);
        return int64_t(t.tv_sec)*1000 + t.tv_nsec/1000000;
    };
    const auto start = now();
    bool waited = false;
    for (;;) {
        int64_t msg;
        while (recv(fd, &msg, sizeof(msg), MSG_DONTWAIT) == sizeof(msg)) deadline = msg;
        const int64_t t = now();
        if (deadline <= t || t >= start + 1100) break;
        pollfd p{fd, POLLIN, 0};
        waited = true;
        int64_t until = deadline < start+1100 ? deadline : start+1100;
        if (poll(&p, 1, int(until-t)) <= 0 || (p.revents & (POLLHUP|POLLERR|POLLNVAL))) break;
    }
    if (waited) std::fprintf(stderr, "ff_decode_yield_ms=%lld\n", (long long)(now()-start));
}

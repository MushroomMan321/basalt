// src/platform/tcp.cpp - POSIX / Winsock2 TCP point-to-point channel for TP bootstrap and control broadcast.
#include "basalt/platform/tcp.hpp"

#include <chrono>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {

#if defined(_WIN32)
struct WsaInit {
    WsaInit() {
        WSADATA wsa{};
        WSAStartup(MAKEWORD(2, 2), &wsa);
    }
};
void ensure_wsa() { static WsaInit init; }
void close_sock(intptr_t s) { if (s >= 0) ::closesocket(static_cast<SOCKET>(s)); }
#else
void ensure_wsa() {}
void close_sock(intptr_t s) { if (s >= 0) ::close(static_cast<int>(s)); }
#endif

void set_nodelay(intptr_t s) {
    int one = 1;
#if defined(_WIN32)
    ::setsockopt(static_cast<SOCKET>(s), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#else
    ::setsockopt(static_cast<int>(s), IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#endif
}

}  // namespace

TcpChannel::~TcpChannel() { close(); }

TcpChannel::TcpChannel(TcpChannel&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }

TcpChannel& TcpChannel::operator=(TcpChannel&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        o.fd_ = -1;
    }
    return *this;
}

void TcpChannel::close() {
    if (fd_ >= 0) {
        close_sock(fd_);
        fd_ = -1;
    }
}

bool TcpChannel::parse_host_port(const std::string& spec, std::string& host, int& port) {
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    const std::string pstr = spec.substr(colon + 1);
    char* end = nullptr;
    const long p = std::strtol(pstr.c_str(), &end, 10);
    if (!end || *end != '\0' || p <= 0 || p > 65535) return false;
    port = static_cast<int>(p);
    return true;
}

bool TcpChannel::listen_and_accept(const std::string& bind_host, int port, int timeout_ms, std::string& err) {
    close();
    ensure_wsa();

    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    const char* node = (bind_host.empty() || bind_host == "0.0.0.0") ? nullptr : bind_host.c_str();
    if (::getaddrinfo(node, port_s.c_str(), &hints, &res) != 0 || !res) {
        err = "tcp: getaddrinfo failed for " + bind_host + ":" + port_s;
        return false;
    }

    intptr_t lfd = -1;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
#if defined(_WIN32)
        const SOCKET s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET) continue;
        int one = 1;
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        if (::bind(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0 && ::listen(s, 4) == 0) {
            lfd = static_cast<intptr_t>(s);
            break;
        }
        ::closesocket(s);
#else
        const int s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s < 0) continue;
        int one = 1;
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(s, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(s, 4) == 0) {
            lfd = static_cast<intptr_t>(s);
            break;
        }
        ::close(s);
#endif
    }
    ::freeaddrinfo(res);
    if (lfd < 0) {
        err = "tcp: bind/listen failed on " + bind_host + ":" + port_s;
        return false;
    }

#if defined(_WIN32)
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(static_cast<SOCKET>(lfd), &rfds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int pr = ::select(0, &rfds, nullptr, nullptr, timeout_ms > 0 ? &tv : nullptr);
    if (pr <= 0) {
        close_sock(lfd);
        err = "tcp: accept timed out on " + bind_host + ":" + port_s;
        return false;
    }
    const SOCKET cfd = ::accept(static_cast<SOCKET>(lfd), nullptr, nullptr);
    close_sock(lfd);
    if (cfd == INVALID_SOCKET) {
        err = "tcp: accept failed";
        return false;
    }
    fd_ = static_cast<intptr_t>(cfd);
#else
    struct pollfd pfd{};
    pfd.fd = static_cast<int>(lfd);
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, timeout_ms > 0 ? timeout_ms : -1);
    if (pr <= 0) {
        close_sock(lfd);
        err = "tcp: accept timed out on " + bind_host + ":" + port_s;
        return false;
    }
    const int cfd = ::accept(static_cast<int>(lfd), nullptr, nullptr);
    close_sock(lfd);
    if (cfd < 0) {
        err = "tcp: accept failed";
        return false;
    }
    fd_ = static_cast<intptr_t>(cfd);
#endif
    set_nodelay(fd_);
    return true;
}

bool TcpChannel::connect_with_retry(const std::string& host, int port, int timeout_ms, std::string& err) {
    close();
    ensure_wsa();

    struct addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        err = "tcp: resolve failed for " + host + ":" + port_s;
        return false;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 60000);
    for (;;) {
        for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
#if defined(_WIN32)
            const SOCKET s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (s == INVALID_SOCKET) continue;
            if (::connect(s, ai->ai_addr, static_cast<int>(ai->ai_addrlen)) == 0) {
                fd_ = static_cast<intptr_t>(s);
                ::freeaddrinfo(res);
                set_nodelay(fd_);
                return true;
            }
            ::closesocket(s);
#else
            const int s = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
            if (s < 0) continue;
            if (::connect(s, ai->ai_addr, ai->ai_addrlen) == 0) {
                fd_ = static_cast<intptr_t>(s);
                ::freeaddrinfo(res);
                set_nodelay(fd_);
                return true;
            }
            ::close(s);
#endif
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            ::freeaddrinfo(res);
            err = "tcp: connect timed out to " + host + ":" + port_s;
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

bool TcpChannel::send_all(const void* data, size_t bytes, std::string& err) {
    if (fd_ < 0) {
        err = "tcp: channel not connected";
        return false;
    }
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < bytes) {
#if defined(_WIN32)
        const int chunk = static_cast<int>(bytes - sent > (1u << 20) ? (1u << 20) : (bytes - sent));
        const int n = ::send(static_cast<SOCKET>(fd_), p + sent, chunk, 0);
        if (n <= 0) {
            err = "tcp: send failed";
            return false;
        }
        sent += static_cast<size_t>(n);
#else
        const ssize_t n = ::send(static_cast<int>(fd_), p + sent, bytes - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            err = "tcp: send failed";
            return false;
        }
        sent += static_cast<size_t>(n);
#endif
    }
    return true;
}

bool TcpChannel::recv_all(void* data, size_t bytes, std::string& err) {
    if (fd_ < 0) {
        err = "tcp: channel not connected";
        return false;
    }
    char* p = static_cast<char*>(data);
    size_t got = 0;
    while (got < bytes) {
#if defined(_WIN32)
        const int chunk = static_cast<int>(bytes - got > (1u << 20) ? (1u << 20) : (bytes - got));
        const int n = ::recv(static_cast<SOCKET>(fd_), p + got, chunk, 0);
        if (n <= 0) {
            err = "tcp: recv failed or peer closed";
            return false;
        }
        got += static_cast<size_t>(n);
#else
        const ssize_t n = ::recv(static_cast<int>(fd_), p + got, bytes - got, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            err = "tcp: recv failed or peer closed";
            return false;
        }
        got += static_cast<size_t>(n);
#endif
    }
    return true;
}

}  // namespace basalt::platform

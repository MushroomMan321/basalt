// include/basalt/platform/tcp.hpp - platform-neutral point-to-point TCP stream channel for multi-node bootstrap and control.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

class TcpChannel {
public:
    TcpChannel() = default;
    ~TcpChannel();

    TcpChannel(TcpChannel&& o) noexcept;
    TcpChannel& operator=(TcpChannel&& o) noexcept;
    TcpChannel(const TcpChannel&) = delete;
    TcpChannel& operator=(const TcpChannel&) = delete;

    /// Parse "host:port" into host and port; returns false if malformed.
    static bool parse_host_port(const std::string& spec, std::string& host, int& port);

    /// Rank 0: bind `bind_host:port`, listen, and accept a single peer connection (up to `timeout_ms`).
    bool listen_and_accept(const std::string& bind_host, int port, int timeout_ms, std::string& err);

    /// Rank 1: connect to `host:port`, retrying until connected or `timeout_ms` elapses.
    bool connect_with_retry(const std::string& host, int port, int timeout_ms, std::string& err);

    /// Blocking send / recv of exact `bytes` over the TCP stream.
    bool send_all(const void* data, size_t bytes, std::string& err);
    bool recv_all(void* data, size_t bytes, std::string& err);

    bool valid() const { return fd_ >= 0; }
    void close();

private:
    intptr_t fd_ = -1;
};

}  // namespace basalt::platform

//! OS-specific socket setup and listen-address parsing.
//!
//! All platform-specific networking code for `gufo-http-server` lives in this
//! module so the rest of the crate stays portable.

use std::io;
use std::net::{IpAddr, Ipv6Addr, SocketAddr, SocketAddrV6, TcpListener};

use socket2::{Domain, Protocol, Socket, Type};

/// Parses a numeric IPv4 or IPv6 literal (with optional `%<scope>` on IPv6)
/// into a `SocketAddr`. Host names are never resolved.
pub(crate) fn parse_listen_address(host: &str, port: u16) -> Option<SocketAddr> {
    if host.is_empty() {
        return None;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Some(SocketAddr::new(ip, port));
    }
    let (addr_part, scope_part) = host.split_once('%')?;
    if scope_part.is_empty() {
        return None;
    }
    let ipv6: Ipv6Addr = addr_part.parse().ok()?;
    let scope_id = parse_scope_id(scope_part)?;
    Some(SocketAddr::V6(SocketAddrV6::new(ipv6, port, 0, scope_id)))
}

fn parse_scope_id(scope: &str) -> Option<u32> {
    if scope.is_empty()
        || scope.contains('[')
        || scope.contains(']')
        || scope.bytes().any(|b| b.is_ascii_whitespace())
    {
        return None;
    }
    if let Ok(id) = scope.parse::<u32>() {
        return Some(id);
    }
    // `if_nametoindex` without libc: sysfs holds every interface's index,
    // and an unknown name is 0, as `if_nametoindex` returns.
    if scope == "." || scope == ".." || scope.contains('/') {
        return Some(0);
    }
    Some(
        std::fs::read_to_string(format!("/sys/class/net/{scope}/ifindex"))
            .ok()
            .and_then(|index| index.trim().parse().ok())
            .unwrap_or(0),
    )
}

/// Binds a non-blocking TCP listener with platform-appropriate reuse semantics
/// and dual-stack IPv6 (`IPV6_V6ONLY = false`).
pub(crate) fn bind_tcp_listener(addr: SocketAddr, backlog: i32) -> io::Result<TcpListener> {
    let domain = match addr {
        SocketAddr::V4(_) => Domain::IPV4,
        SocketAddr::V6(_) => Domain::IPV6,
    };
    let socket = Socket::new(domain, Type::STREAM, Some(Protocol::TCP))?;

    // SO_REUSEADDR so restarts bind through TIME_WAIT. (Gufo's Windows
    // branch, SO_EXCLUSIVEADDRUSE through an unsafe setsockopt, is not
    // ported: rusty-gufo builds for Linux.)
    socket.set_reuse_address(true)?;

    if addr.is_ipv6() {
        socket.set_only_v6(false)?;
    }

    socket.bind(&addr.into())?;
    socket.listen(backlog)?;
    socket.set_nonblocking(true)?;
    Ok(socket.into())
}

/// Formats a peer address for `HttpRequest::client_id`, normalizing
/// IPv4-mapped IPv6 addresses (`::ffff:a.b.c.d`) to IPv4.
pub(crate) fn format_peer_addr(addr: SocketAddr) -> String {
    match addr.ip() {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => {
            if let Some(v4) = v6.to_ipv4_mapped() {
                v4.to_string()
            } else {
                v6.to_string()
            }
        }
    }
}

/// Returns true if an `io::Error` indicates the address is already in use.
pub(crate) fn is_addr_in_use(err: &io::Error) -> bool {
    err.kind() == io::ErrorKind::AddrInUse
}

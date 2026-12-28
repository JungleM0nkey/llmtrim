//! Zero-dependency, fail-open front-door proxy for `llmtrim`.
//!
//! Listens permanently on `127.0.0.1:43117` (the port wired into `HTTP_PROXY`/`HTTPS_PROXY`)
//! and forwards connections to the real `llmtrim` MITM daemon on `127.0.0.1:43118`:
//!
//! - When `llmtrim` is running on the backend port: splices raw TCP bytes directly into
//!   `llmtrim` (`<0.1ms` overhead, zero extra TLS/MITM).
//! - When `llmtrim` is stopped, crashed, or being upgraded: transparently serves `CONNECT`
//!   tunnels and plain HTTP proxy requests **directly to upstream**, so active and newly
//!   launched LLM sessions (Claude Code, Codex, Antigravity, OpenCode, etc.) keep working
//!   with zero downtime and zero `ECONNREFUSED`.

#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::Duration;

const DEFAULT_LISTEN: &str = "127.0.0.1:43117";
const DEFAULT_BACKEND: &str = "127.0.0.1:43118";
const DEFAULT_BACKEND_TIMEOUT_MS: u64 = 25;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_HEADER_BYTES: usize = 64 * 1024;
const WORKER_STACK_BYTES: usize = 256 * 1024;

#[derive(Clone, Copy, Debug)]
struct Config {
    listen: SocketAddr,
    backend: SocketAddr,
    backend_timeout: Duration,
}

fn parse_args() -> Result<Config, String> {
    let mut listen_str = DEFAULT_LISTEN.to_string();
    let mut backend_str = DEFAULT_BACKEND.to_string();
    let mut timeout_ms = DEFAULT_BACKEND_TIMEOUT_MS;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => {
                listen_str = args
                    .next()
                    .ok_or_else(|| "--listen requires HOST:PORT".to_string())?;
            }
            "--backend" => {
                backend_str = args
                    .next()
                    .ok_or_else(|| "--backend requires HOST:PORT".to_string())?;
            }
            "--connect-timeout-ms" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--connect-timeout-ms requires milliseconds".to_string())?;
                timeout_ms = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --connect-timeout-ms: {raw}"))?;
            }
            "--version" | "-V" => {
                println!("llmtrim-front {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!(
                    "llmtrim-front [--listen 127.0.0.1:43117] [--backend 127.0.0.1:43118] [--connect-timeout-ms 25]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let listen: SocketAddr = listen_str
        .parse()
        .map_err(|e| format!("invalid --listen '{listen_str}': {e}"))?;
    let backend: SocketAddr = backend_str
        .parse()
        .map_err(|e| format!("invalid --backend '{backend_str}': {e}"))?;
    Ok(Config {
        listen,
        backend,
        backend_timeout: Duration::from_millis(timeout_ms.max(1)),
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("llmtrim-front: {e}");
            std::process::exit(2);
        }
    };

    let listener = match TcpListener::bind(cfg.listen) {
        Ok(l) => l,
        Err(e) => {
            // If another healthy `llmtrim-front` is already serving this port, exit 0 cleanly
            // so duplicate logon/startup launches are idempotent.
            if probe_self_health(cfg.listen) {
                return;
            }
            eprintln!("llmtrim-front: failed to bind {}: {e}", cfg.listen);
            std::process::exit(1);
        }
    };

    serve_listener(listener, cfg);
}

fn probe_self_health(addr: SocketAddr) -> bool {
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(200)));
    if s.write_all(b"GET /_llmtrim_front HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = [0u8; 256];
    match s.read(&mut buf) {
        Ok(n) if n > 0 => std::str::from_utf8(&buf[..n])
            .is_ok_and(|t| t.contains("llmtrim-front")),
        _ => false,
    }
}

fn serve_listener(listener: TcpListener, cfg: Config) {
    for stream in listener.incoming() {
        let Ok(client) = stream else {
            continue;
        };
        let _ = std::thread::Builder::new()
            .stack_size(WORKER_STACK_BYTES)
            .spawn(move || handle_client(client, cfg));
    }
}

fn handle_client(mut client: TcpStream, cfg: Config) {
    let _ = client.set_nodelay(true);

    // Peek/read initial request header ONLY if backend is down OR it is our own health probe.
    // Wait: if we read the first line only when backend is down, then `/_llmtrim_front` still
    // works when backend is up only if we inspect first OR check health directly. To keep
    // backend-up hot-path zero-parse AND support `/_llmtrim_front`, peek the first 20 bytes!
    let mut peek = [0u8; 24];
    let _ = client.set_read_timeout(Some(HEADER_READ_TIMEOUT));
    let peeked = match client.peek(&mut peek) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    if peek[..peeked].starts_with(b"GET /_llmtrim_front") {
        // Drain the incoming request bytes before closing so the OS sends FIN (not RST).
        let mut drain = [0u8; 1024];
        let _ = client.read(&mut drain);
        let backend_up = TcpStream::connect_timeout(&cfg.backend, cfg.backend_timeout).is_ok();
        let mode = if backend_up { "backend" } else { "direct" };
        let body = format!(
            "{{\"service\":\"llmtrim-front\",\"ok\":true,\"mode\":\"{mode}\",\"listen\":\"{}\",\"backend\":\"{}\"}}",
            cfg.listen, cfg.backend
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = client.write_all(resp.as_bytes());
        let _ = client.flush();
        let _ = client.shutdown(std::net::Shutdown::Write);
        return;
    }

    // Fast path: backend (`llmtrim`) is listening -> raw bidirectional TCP splice!
    if let Ok(backend) = TcpStream::connect_timeout(&cfg.backend, cfg.backend_timeout) {
        let _ = client.set_read_timeout(None);
        let _ = backend.set_nodelay(true);
        splice(client, backend);
        return;
    }

    // Fail-open direct path: `llmtrim` is stopped/crashed/restarting -> serve proxy directly.
    handle_direct_proxy(client, cfg);
}

fn handle_direct_proxy(mut client: TcpStream, cfg: Config) {
    let Some((header_bytes, leftover)) = read_http_head(&mut client) else {
        return;
    };
    let _ = client.set_read_timeout(None);
    let Ok(head_str) = std::str::from_utf8(&header_bytes) else {
        send_error(&mut client, 400, "Bad Request");
        return;
    };
    let mut lines = head_str.split("\r\n");
    let Some(request_line) = lines.next() else {
        send_error(&mut client, 400, "Bad Request");
        return;
    };
    let mut parts = request_line.split_ascii_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        send_error(&mut client, 400, "Bad Request");
        return;
    };

    if method.eq_ignore_ascii_case("CONNECT") {
        let Some((host, port)) = parse_host_port(target, 443) else {
            send_error(&mut client, 400, "Bad CONNECT target");
            return;
        };
        if is_self_loop(host, port, cfg) {
            send_error(&mut client, 502, "Proxy loop prevented");
            return;
        }
        let Ok(mut upstream) = connect_upstream(host, port) else {
            send_error(&mut client, 502, "Bad Gateway");
            return;
        };
        let _ = upstream.set_nodelay(true);
        let established = format!("{version} 200 Connection Established\r\n\r\n");
        if client.write_all(established.as_bytes()).is_err() {
            return;
        }
        if !leftover.is_empty() && upstream.write_all(&leftover).is_err() {
            return;
        }
        splice(client, upstream);
        return;
    }

    // Plain HTTP proxy request (e.g. `GET http://example.com/path HTTP/1.1`).
    let Some((host, port, origin_path)) = parse_http_target(target, lines.clone()) else {
        send_error(&mut client, 400, "Bad Request");
        return;
    };
    if is_self_loop(&host, port, cfg) {
        send_error(&mut client, 502, "Proxy loop prevented");
        return;
    }
    let Ok(mut upstream) = connect_upstream(&host, port) else {
        send_error(&mut client, 502, "Bad Gateway");
        return;
    };
    let _ = upstream.set_nodelay(true);

    let mut rebuilt = String::with_capacity(header_bytes.len() + 64);
    rebuilt.push_str(method);
    rebuilt.push(' ');
    rebuilt.push_str(&origin_path);
    rebuilt.push(' ');
    rebuilt.push_str(version);
    rebuilt.push_str("\r\n");
    let mut saw_host = false;
    for line in lines {
        if line.is_empty() {
            break;
        }
        if let Some((name, _)) = line.split_once(':') {
            let trimmed = name.trim();
            if trimmed.eq_ignore_ascii_case("proxy-connection")
                || trimmed.eq_ignore_ascii_case("proxy-authorization")
                || trimmed.eq_ignore_ascii_case("connection")
            {
                continue;
            }
            if trimmed.eq_ignore_ascii_case("host") {
                saw_host = true;
            }
        }
        rebuilt.push_str(line);
        rebuilt.push_str("\r\n");
    }
    if !saw_host {
        if port == 80 {
            rebuilt.push_str(&format!("Host: {host}\r\n"));
        } else {
            rebuilt.push_str(&format!("Host: {host}:{port}\r\n"));
        }
    }
    rebuilt.push_str("Connection: close\r\n\r\n");

    if upstream.write_all(rebuilt.as_bytes()).is_err() {
        return;
    }
    if !leftover.is_empty() && upstream.write_all(&leftover).is_err() {
        return;
    }
    splice(client, upstream);
}

fn read_http_head(stream: &mut TcpStream) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0u8; 2048];
    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = find_header_end(&buf) {
            let leftover = buf.split_off(pos + 4);
            return Some((buf, leftover));
        }
        if buf.len() > MAX_HEADER_BYTES {
            return None;
        }
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn parse_host_port(authority: &str, default_port: u16) -> Option<(&str, u16)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let after = &rest[end + 1..];
        let port = if let Some(p) = after.strip_prefix(':') {
            p.parse().ok()?
        } else if after.is_empty() {
            default_port
        } else {
            return None;
        };
        return (!host.is_empty()).then_some((host, port));
    }
    if let Some((host, p)) = authority.rsplit_once(':') {
        let port = p.parse().ok()?;
        (!host.is_empty()).then_some((host, port))
    } else if !authority.is_empty() {
        Some((authority, default_port))
    } else {
        None
    }
}

fn parse_http_target<'a>(
    target: &str,
    headers: impl Iterator<Item = &'a str>,
) -> Option<(String, u16, String)> {
    if let Some(rest) = target
        .strip_prefix("http://")
        .or_else(|| target.strip_prefix("HTTP://"))
    {
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let (host, port) = parse_host_port(authority, 80)?;
        return Some((host.to_string(), port, path.to_string()));
    }
    // Origin-form fallback using Host header.
    for line in headers {
        if let Some((name, val)) = line.split_once(':')
            && name.trim().eq_ignore_ascii_case("host")
        {
            let (host, port) = parse_host_port(val.trim(), 80)?;
            let path = if target.starts_with('/') {
                target.to_string()
            } else {
                format!("/{target}")
            };
            return Some((host.to_string(), port, path));
        }
    }
    None
}

fn is_self_loop(host: &str, port: u16, cfg: Config) -> bool {
    if port != cfg.listen.port() && port != cfg.backend.port() {
        return false;
    }
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<IpAddr>()
        .is_ok_and(|ip| ip.is_loopback() || ip == IpAddr::V4(Ipv4Addr::UNSPECIFIED))
}

fn connect_upstream(host: &str, port: u16) -> io::Result<TcpStream> {
    let addrs: Vec<SocketAddr> = (host, port).to_socket_addrs()?.collect();
    let mut last_err = io::Error::new(io::ErrorKind::AddrNotAvailable, "no addresses resolved");
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, UPSTREAM_CONNECT_TIMEOUT) {
            Ok(s) => return Ok(s),
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

fn send_error(client: &mut TcpStream, code: u16, reason: &str) {
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    );
    let _ = client.write_all(resp.as_bytes());
    let _ = client.flush();
}

fn splice(mut client: TcpStream, mut peer: TcpStream) {
    let Ok(mut client_r) = client.try_clone() else {
        return;
    };
    let Ok(mut peer_w) = peer.try_clone() else {
        return;
    };
    let forward = std::thread::Builder::new()
        .stack_size(WORKER_STACK_BYTES)
        .spawn(move || {
            let _ = io::copy(&mut client_r, &mut peer_w);
            let _ = peer_w.shutdown(std::net::Shutdown::Write);
        });
    let _ = io::copy(&mut peer, &mut client);
    let _ = client.shutdown(std::net::Shutdown::Write);
    if let Ok(handle) = forward {
        let _ = handle.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn spawn_front(backend: SocketAddr) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = Config {
            listen: addr,
            backend,
            backend_timeout: Duration::from_millis(50),
        };
        std::thread::spawn(move || serve_listener(listener, cfg));
        addr
    }

    #[test]
    fn splices_to_backend_when_up_and_fails_open_direct_when_down() {
        // 1. Mock upstream echo server (simulates api.anthropic.com:443).
        let upstream_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in upstream_listener.incoming().flatten() {
                std::thread::spawn(move || {
                    let mut s = stream;
                    let mut buf = [0u8; 64];
                    if let Ok(n) = s.read(&mut buf) {
                        let _ = s.write_all(b"DIRECT:");
                        let _ = s.write_all(&buf[..n]);
                    }
                });
            }
        });

        // 2. Mock llmtrim backend that can be shut down on demand.
        let backend_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let backend_addr = backend_listener.local_addr().unwrap();
        let stop_backend = Arc::new(AtomicBool::new(false));
        let stop_flag = Arc::clone(&stop_backend);
        std::thread::spawn(move || {
            backend_listener.set_nonblocking(true).unwrap();
            while !stop_flag.load(Ordering::Relaxed) {
                if let Ok((mut s, _)) = backend_listener.accept() {
                    let _ = s.set_nonblocking(false);
                    let mut buf = [0u8; 256];
                    let _ = s.read(&mut buf);
                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\nBACKEND");
                    let _ = s.flush();
                } else {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            drop(backend_listener);
        });

        let front_addr = spawn_front(backend_addr);

        // Case A: Backend UP -> routes through backend.
        {
            let mut c = TcpStream::connect(front_addr).unwrap();
            c.write_all(b"GET http://example.com/ HTTP/1.1\r\nHost: example.com\r\n\r\n")
                .unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            assert!(out.ends_with("BACKEND"), "expected backend response, got: {out}");
        }

        // Health probe reports mode="backend".
        {
            let mut c = TcpStream::connect(front_addr).unwrap();
            c.write_all(b"GET /_llmtrim_front HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                .unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            assert!(out.contains("\"mode\":\"backend\""), "got: {out}");
        }

        // Stop backend -> verify fail-open CONNECT directly to upstream!
        stop_backend.store(true, Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(40));

        // Health probe now reports mode="direct".
        {
            let mut c = TcpStream::connect(front_addr).unwrap();
            c.write_all(b"GET /_llmtrim_front HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                .unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            assert!(out.contains("\"mode\":\"direct\""), "got: {out}");
        }

        // Case B: Backend DOWN -> CONNECT tunnels directly to upstream_addr!
        {
            let mut c = TcpStream::connect(front_addr).unwrap();
            let req = format!("CONNECT {upstream_addr} HTTP/1.1\r\nHost: {upstream_addr}\r\n\r\n");
            c.write_all(req.as_bytes()).unwrap();
            let mut head = vec![0u8; 64];
            let n = c.read(&mut head).unwrap();
            let head_str = std::str::from_utf8(&head[..n]).unwrap();
            assert!(
                head_str.starts_with("HTTP/1.1 200 Connection Established"),
                "got: {head_str}"
            );
            c.write_all(b"ping").unwrap();
            c.shutdown(std::net::Shutdown::Write).unwrap();
            let mut reply = String::new();
            c.read_to_string(&mut reply).unwrap();
            assert_eq!(reply, "DIRECT:ping");
        }

        // Case C: Loop guard rejects CONNECT to front_addr itself.
        {
            let mut c = TcpStream::connect(front_addr).unwrap();
            let req = format!("CONNECT {front_addr} HTTP/1.1\r\nHost: {front_addr}\r\n\r\n");
            c.write_all(req.as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            assert!(out.starts_with("HTTP/1.1 502"), "got: {out}");
        }
    }
}

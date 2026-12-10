//! Loopback HTTP/CONNECT pinning proxy for `PublicOnly` Chromium launches.
//!
//! Every upstream TCP connection resolves its target host once in this process,
//! requires every resolved address to be public (matching
//! `public_net::host_all_public(..., false)`), and dials the vetted
//! `SocketAddr` directly. Chromium never resolves or dials targets on its own,
//! closing the DNS-rebinding window between `Fetch.requestPaused` and connect.

use crate::{Error, Result};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use url::Url;

const MAX_CONNS: usize = 64;
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_HEADER_LINES: usize = 256;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const IO_TIMEOUT: Duration = Duration::from_secs(30);

type Resolver = Arc<dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>> + Send + Sync>;

pub(super) struct PublicProxy {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    refused: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl PublicProxy {
    pub(super) fn start() -> Result<Self> {
        Self::start_with(Arc::new(resolve_public_addrs), ip_allowed)
    }

    fn start_with(resolver: Resolver, allow_ip: fn(IpAddr) -> bool) -> Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|_| Error::Fetch("Cannot bind local public-only browser proxy".into()))?;
        let addr = listener
            .local_addr()
            .map_err(|_| Error::Fetch("Cannot read local public-only browser proxy port".into()))?;
        let stop = Arc::new(AtomicBool::new(false));
        let refused = Arc::new(AtomicBool::new(false));
        let active = Arc::new(AtomicUsize::new(0));
        let stop_loop = Arc::clone(&stop);
        let refused_loop = Arc::clone(&refused);
        let accept_thread = thread::Builder::new()
            .name("markitai-public-proxy".into())
            .spawn(move || {
                while !stop_loop.load(Ordering::Acquire) {
                    let (stream, _) = match listener.accept() {
                        Ok(pair) => pair,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            if stop_loop.load(Ordering::Acquire) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                    };
                    if stop_loop.load(Ordering::Acquire) {
                        break;
                    }
                    let previous = active.fetch_add(1, Ordering::AcqRel);
                    if previous >= MAX_CONNS {
                        active.fetch_sub(1, Ordering::AcqRel);
                        let _ = stream.shutdown(Shutdown::Both);
                        continue;
                    }
                    let active_conn = Arc::clone(&active);
                    let resolver_conn = Arc::clone(&resolver);
                    let refused_conn = Arc::clone(&refused_loop);
                    let spawned = thread::Builder::new()
                        .name("markitai-public-proxy-conn".into())
                        .spawn(move || {
                            struct Guard(Arc<AtomicUsize>);
                            impl Drop for Guard {
                                fn drop(&mut self) {
                                    self.0.fetch_sub(1, Ordering::AcqRel);
                                }
                            }
                            let _guard = Guard(active_conn);
                            handle_connection(stream, &*resolver_conn, allow_ip, &refused_conn);
                        });
                    if spawned.is_err() {
                        active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
            })
            .map_err(|_| Error::Fetch("Cannot start local public-only browser proxy".into()))?;
        Ok(Self {
            addr,
            stop,
            refused,
            accept_thread: Some(accept_thread),
        })
    }

    pub(super) fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub(super) fn refused_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.refused)
    }
}

impl Drop for PublicProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        // Self-connect wakes the blocking `listener.accept()` immediately.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(100));
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
    }
}

fn ip_allowed(ip: IpAddr) -> bool {
    let host = match ip {
        IpAddr::V4(v4) => v4.to_string(),
        IpAddr::V6(v6) => format!("[{v6}]"),
    };
    Url::parse(&format!("http://{host}/")).is_ok_and(|url| crate::public_net::url_allowed(&url))
}

fn resolve_public_addrs(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    let trimmed = host.trim_start_matches('[').trim_end_matches(']');
    if trimmed.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty proxy target host",
        ));
    }
    if let Ok(ip) = trimmed.parse::<IpAddr>() {
        return if ip_allowed(ip) {
            Ok(vec![SocketAddr::new(ip, port)])
        } else {
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                crate::public_net::PAGE_REFUSED,
            ))
        };
    }
    let addrs: Vec<SocketAddr> = (trimmed, port).to_socket_addrs()?.collect();
    if addrs.is_empty() || !addrs.iter().all(|addr| ip_allowed(addr.ip())) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            crate::public_net::PAGE_REFUSED,
        ));
    }
    Ok(addrs)
}

fn connect_vetted(
    host: &str,
    port: u16,
    resolver: &dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>>,
    allow_ip: fn(IpAddr) -> bool,
    refused: &AtomicBool,
) -> io::Result<TcpStream> {
    let addrs = match resolver(host, port) {
        Ok(addrs) => addrs,
        Err(error) => {
            if error.kind() == io::ErrorKind::PermissionDenied {
                refused.store(true, Ordering::Release);
            }
            return Err(error);
        }
    };
    let mut last_error = io::Error::new(io::ErrorKind::AddrNotAvailable, "no target addresses");
    for addr in addrs {
        if !allow_ip(addr.ip()) {
            refused.store(true, Ordering::Release);
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                crate::public_net::PAGE_REFUSED,
            ));
        }
        match TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT) {
            Ok(stream) => {
                let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
                let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
                return Ok(stream);
            }
            Err(error) => last_error = error,
        }
    }
    Err(last_error)
}

fn read_headers(reader: &mut BufReader<TcpStream>) -> io::Result<(String, Vec<String>)> {
    let mut total = 0usize;
    let mut request_line = String::new();
    let n = read_bounded_line(reader, &mut request_line, MAX_HEADER_BYTES)?;
    if n == 0 {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty"));
    }
    total += n;
    let request_line = request_line.trim_end_matches(['\r', '\n']).to_owned();
    let mut headers = Vec::new();
    loop {
        if headers.len() >= MAX_HEADER_LINES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "too many headers",
            ));
        }
        let mut line = String::new();
        let n = read_bounded_line(reader, &mut line, MAX_HEADER_BYTES.saturating_sub(total))?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated headers",
            ));
        }
        total += n;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        headers.push(trimmed.to_owned());
    }
    Ok((request_line, headers))
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    out: &mut String,
    limit: usize,
) -> io::Result<usize> {
    let mut bytes = Vec::new();
    let mut limited = reader.take(limit.saturating_add(1) as u64);
    let n = limited.read_until(b'\n', &mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "header too large",
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-utf8 header"))?;
    out.push_str(&text);
    Ok(n)
}

fn parse_authority(authority: &str) -> Option<(&str, u16)> {
    if let Some(rest) = authority.strip_prefix('[') {
        let (host, tail) = rest.split_once(']')?;
        let port = tail.strip_prefix(':')?.parse::<u16>().ok()?;
        (port > 0).then_some((host, port))
    } else {
        let (host, port_str) = authority.rsplit_once(':')?;
        if host.is_empty() || host.contains(':') {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        (port > 0).then_some((host, port))
    }
}

fn handle_connection(
    stream: TcpStream,
    resolver: &dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>>,
    allow_ip: fn(IpAddr) -> bool,
    refused: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(IO_TIMEOUT));
    let mut reader = BufReader::new(stream);
    let Ok((request_line, headers)) = read_headers(&mut reader) else {
        return;
    };
    let mut parts = request_line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (parts.next(), parts.next(), parts.next())
    else {
        return;
    };
    if !version.starts_with("HTTP/1.") {
        return;
    }
    if method.eq_ignore_ascii_case("CONNECT") {
        handle_connect(reader, target, resolver, allow_ip, refused);
    } else {
        handle_http(
            reader, method, target, &headers, resolver, allow_ip, refused,
        );
    }
}

fn handle_connect(
    mut reader: BufReader<TcpStream>,
    target: &str,
    resolver: &dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>>,
    allow_ip: fn(IpAddr) -> bool,
    refused: &AtomicBool,
) {
    let Some((host, port)) = parse_authority(target) else {
        let _ = reader.get_mut().write_all(
            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        return;
    };
    let mut upstream = match connect_vetted(host, port, resolver, allow_ip, refused) {
        Ok(stream) => stream,
        Err(error) => {
            let reply: &[u8] = if error.kind() == io::ErrorKind::PermissionDenied {
                b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            } else {
                b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            };
            let _ = reader.get_mut().write_all(reply);
            return;
        }
    };
    if reader
        .get_mut()
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .is_err()
    {
        return;
    }
    let buffered = reader.buffer().to_vec();
    let mut client = reader.into_inner();
    if !buffered.is_empty() && upstream.write_all(&buffered).is_err() {
        return;
    }
    splice_bidirectional(&mut client, &mut upstream);
}

fn handle_http(
    mut reader: BufReader<TcpStream>,
    method: &str,
    target: &str,
    headers: &[String],
    resolver: &dyn Fn(&str, u16) -> io::Result<Vec<SocketAddr>>,
    allow_ip: fn(IpAddr) -> bool,
    refused: &AtomicBool,
) {
    let Ok(url) = Url::parse(target) else {
        return;
    };
    if url.scheme() != "http" {
        return;
    }
    let Some(host) = url.host_str() else {
        return;
    };
    let port = url.port_or_known_default().unwrap_or(80);
    let mut upstream = match connect_vetted(host, port, resolver, allow_ip, refused) {
        Ok(stream) => stream,
        Err(_) => {
            // Closing without an HTTP error body ensures Chromium fails the
            // navigation rather than rendering a synthetic status page.
            let _ = reader.get_mut().shutdown(Shutdown::Both);
            return;
        }
    };
    let mut path_and_query = url.path().to_owned();
    if path_and_query.is_empty() {
        path_and_query.push('/');
    }
    if let Some(query) = url.query() {
        path_and_query.push('?');
        path_and_query.push_str(query);
    }
    let mut content_length: Option<u64> = None;
    let mut chunked = false;
    let mut has_host = false;
    let mut outbound = format!("{method} {path_and_query} HTTP/1.1\r\n");
    for header in headers {
        let Some((name, value)) = header.split_once(':') else {
            continue;
        };
        let name_trimmed = name.trim();
        if name_trimmed.eq_ignore_ascii_case("proxy-connection")
            || name_trimmed.eq_ignore_ascii_case("proxy-authorization")
            || name_trimmed.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        if name_trimmed.eq_ignore_ascii_case("host") {
            has_host = true;
        } else if name_trimmed.eq_ignore_ascii_case("content-length") {
            content_length = value.trim().parse::<u64>().ok();
        } else if name_trimmed.eq_ignore_ascii_case("transfer-encoding")
            && value.to_ascii_lowercase().contains("chunked")
        {
            chunked = true;
        }
        outbound.push_str(header);
        outbound.push_str("\r\n");
    }
    if !has_host {
        if let Some(explicit_port) = url.port() {
            outbound.push_str(&format!("Host: {host}:{explicit_port}\r\n"));
        } else {
            outbound.push_str(&format!("Host: {host}\r\n"));
        }
    }
    outbound.push_str("Connection: close\r\n\r\n");
    if upstream.write_all(outbound.as_bytes()).is_err() {
        return;
    }
    if chunked {
        if copy_chunked(&mut reader, &mut upstream).is_err() {
            return;
        }
    } else if let Some(len) = content_length
        && len > 0
        && io::copy(&mut reader.by_ref().take(len), &mut upstream).is_err()
    {
        return;
    }
    let _ = upstream.flush();
    let mut client = reader.into_inner();
    let _ = io::copy(&mut upstream, &mut client);
    let _ = client.shutdown(Shutdown::Both);
}

fn copy_chunked(reader: &mut BufReader<TcpStream>, upstream: &mut TcpStream) -> io::Result<()> {
    loop {
        let mut line = String::new();
        let n = read_bounded_line(reader, &mut line, 4096)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "chunk header"));
        }
        upstream.write_all(line.as_bytes())?;
        let size_hex = line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = u64::from_str_radix(size_hex, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))?;
        if size == 0 {
            // Forward optional trailers up to the terminating empty line.
            loop {
                let mut trailer = String::new();
                let m = read_bounded_line(reader, &mut trailer, 4096)?;
                if m == 0 {
                    return Ok(());
                }
                upstream.write_all(trailer.as_bytes())?;
                if trailer == "\r\n" || trailer == "\n" {
                    return Ok(());
                }
            }
        }
        // Copy chunk data plus trailing CRLF.
        io::copy(&mut reader.by_ref().take(size.saturating_add(2)), upstream)?;
    }
}

fn splice_bidirectional(client: &mut TcpStream, upstream: &mut TcpStream) {
    let (Ok(mut client_reader), Ok(mut upstream_writer)) =
        (client.try_clone(), upstream.try_clone())
    else {
        return;
    };
    let forward = thread::Builder::new()
        .name("markitai-public-proxy-up".into())
        .spawn(move || {
            let _ = io::copy(&mut client_reader, &mut upstream_writer);
            let _ = upstream_writer.shutdown(Shutdown::Write);
        });
    let _ = io::copy(upstream, client);
    let _ = client.shutdown(Shutdown::Write);
    let _ = upstream.shutdown(Shutdown::Read);
    if let Ok(handle) = forward {
        let _ = handle.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn public_proxy_refuses_private_ip_and_dns_rebinding_without_connecting() {
        let target = TcpListener::bind("127.0.0.1:0").unwrap();
        let target_addr = target.local_addr().unwrap();
        target.set_nonblocking(true).unwrap();

        // Simulate a DNS rebinding host: the resolver returns loopback at dial
        // time (after an earlier check saw a public IP).
        let rebind_addr = target_addr;
        let proxy = PublicProxy::start_with(
            Arc::new(move |host, port| {
                if host == "rebind.attacker.example" {
                    Ok(vec![SocketAddr::new(rebind_addr.ip(), port)])
                } else {
                    resolve_public_addrs(host, port)
                }
            }),
            ip_allowed,
        )
        .unwrap();
        let refused = proxy.refused_flag();

        // 1. Plain HTTP request to rebinding host is refused and never dials target.
        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        write!(
            client,
            "GET http://rebind.attacker.example:{}/secret HTTP/1.1\r\nHost: rebind.attacker.example\r\n\r\n",
            target_addr.port()
        )
        .unwrap();
        let mut response = Vec::new();
        let _ = client.read_to_end(&mut response);
        assert!(response.is_empty(), "refused HTTP must not emit a body");
        assert!(refused.load(Ordering::Acquire));

        // 2. CONNECT tunnel to rebinding host returns 403 and never dials target.
        refused.store(false, Ordering::Release);
        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        write!(
            client,
            "CONNECT rebind.attacker.example:{} HTTP/1.1\r\nHost: rebind.attacker.example:{}\r\n\r\n",
            target_addr.port(),
            target_addr.port()
        )
        .unwrap();
        let mut response = String::new();
        let _ = client.read_to_string(&mut response);
        assert!(
            response.starts_with("HTTP/1.1 403 Forbidden"),
            "unexpected CONNECT reply: {response}"
        );
        assert!(refused.load(Ordering::Acquire));

        // 3. Literal private IPv4/IPv6 CONNECT is refused.
        refused.store(false, Ordering::Release);
        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        write!(
            client,
            "CONNECT 169.254.169.254:80 HTTP/1.1\r\nHost: 169.254.169.254:80\r\n\r\n"
        )
        .unwrap();
        let mut response = String::new();
        let _ = client.read_to_string(&mut response);
        assert!(response.starts_with("HTTP/1.1 403 Forbidden"), "{response}");
        assert!(refused.load(Ordering::Acquire));

        // Target loopback server must have received zero connections.
        assert!(
            matches!(target.accept(), Err(ref e) if e.kind() == io::ErrorKind::WouldBlock),
            "private target must never be dialed"
        );
    }

    #[test]
    fn public_proxy_rejects_mixed_public_and_private_resolution() {
        let result = resolve_public_addrs("127.0.0.1", 80);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);

        let result = resolve_public_addrs("[::1]", 443);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::PermissionDenied);

        let result = resolve_public_addrs("93.184.216.34", 443).unwrap();
        assert_eq!(result, vec!["93.184.216.34:443".parse().unwrap()]);
    }

    #[test]
    fn public_proxy_forwards_vetted_http_and_connect_streams() {
        let http_target = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_addr = http_target.local_addr().unwrap();
        let http_thread = thread::spawn(move || {
            let (mut stream, _) = http_target.accept().unwrap();
            let mut buf = [0u8; 1024];
            let n = stream.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.starts_with("GET /hello?x=1 HTTP/1.1\r\n"), "{req}");
            assert!(!req.to_ascii_lowercase().contains("proxy-connection:"));
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nworld",
            );
        });

        let tunnel_target = TcpListener::bind("127.0.0.1:0").unwrap();
        let tunnel_addr = tunnel_target.local_addr().unwrap();
        let tunnel_thread = thread::spawn(move || {
            let (mut stream, _) = tunnel_target.accept().unwrap();
            let mut buf = [0u8; 4];
            stream.read_exact(&mut buf).unwrap();
            assert_eq!(&buf, b"ping");
            stream.write_all(b"pong").unwrap();
        });

        let proxy = PublicProxy::start_with(
            Arc::new(move |host, port| match host {
                "public-http.example" => Ok(vec![SocketAddr::new(http_addr.ip(), port)]),
                "public-tunnel.example" => Ok(vec![SocketAddr::new(tunnel_addr.ip(), port)]),
                _ => resolve_public_addrs(host, port),
            }),
            |_| true,
        )
        .unwrap();

        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        write!(
            client,
            "GET http://public-http.example:{}/hello?x=1 HTTP/1.1\r\nHost: public-http.example\r\nProxy-Connection: keep-alive\r\n\r\n",
            http_addr.port()
        )
        .unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert!(reply.ends_with("\r\n\r\nworld"), "{reply}");
        http_thread.join().unwrap();

        let mut client = TcpStream::connect(proxy.addr()).unwrap();
        write!(
            client,
            "CONNECT public-tunnel.example:{} HTTP/1.1\r\nHost: public-tunnel.example:{}\r\n\r\n",
            tunnel_addr.port(),
            tunnel_addr.port()
        )
        .unwrap();
        let mut reader = BufReader::new(client);
        let mut status = String::new();
        reader.read_line(&mut status).unwrap();
        assert!(status.starts_with("HTTP/1.1 200"), "{status}");
        let mut blank = String::new();
        reader.read_line(&mut blank).unwrap();
        let mut client = reader.into_inner();
        client.write_all(b"ping").unwrap();
        let mut pong = [0u8; 4];
        client.read_exact(&mut pong).unwrap();
        assert_eq!(&pong, b"pong");
        tunnel_thread.join().unwrap();
    }
}

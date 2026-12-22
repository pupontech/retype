//! Local control IPC (AF_UNIX socket on Linux/macOS; localhost loopback fallback on Windows).

#[cfg(unix)]
use std::io::{self, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use crate::config::control_socket_path;

#[cfg(unix)]
pub fn bind_ipc_listener() -> io::Result<UnixListener> {
    let path = control_socket_path();
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    listener.set_nonblocking(true)?;
    Ok(listener)
}

#[cfg(unix)]
pub fn send_ipc(cmd: &str) -> Option<serde_json::Value> {
    let path = control_socket_path();
    let mut stream = UnixStream::connect(path).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    stream.write_all(format!("{cmd}\n").as_bytes()).ok()?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).ok()?;
    serde_json::from_str(buf.trim()).ok()
}

#[cfg(not(unix))]
pub fn send_ipc(_cmd: &str) -> Option<serde_json::Value> {
    None
}

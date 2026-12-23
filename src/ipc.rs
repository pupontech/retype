//! Local control IPC (AF_UNIX socket on Linux/macOS; user-private named pipe on Windows).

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

#[cfg(windows)]
mod windows {
    use std::ffi::c_void;
    use std::fs::{File, OpenOptions};
    use std::io::{self, BufRead, BufReader, Read, Write};
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::{AsRawHandle, FromRawHandle};
    use std::ptr;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::{Duration, Instant};

    type Handle = *mut c_void;

    const INVALID_HANDLE_VALUE: Handle = -1isize as Handle;
    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const PIPE_TYPE_BYTE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const ERROR_PIPE_BUSY: i32 = 231;
    const ERROR_PIPE_CONNECTED: u32 = 535;
    const SDDL_REVISION_1: u32 = 1;
    /// `SECURITY_ANONYMOUS`; std adds `SECURITY_SQOS_PRESENT` for us.
    const SECURITY_ANONYMOUS: u32 = 0;
    /// Only the pipe's owner and LocalSystem may open it.
    const PIPE_SDDL: &str = "D:P(A;;GA;;;OW)(A;;GA;;;SY)";

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: i32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateNamedPipeW(
            name: *const u16,
            open_mode: u32,
            pipe_mode: u32,
            max_instances: u32,
            out_buffer_size: u32,
            in_buffer_size: u32,
            default_timeout_ms: u32,
            security: *const SecurityAttributes,
        ) -> Handle;
        fn ConnectNamedPipe(pipe: Handle, overlapped: *mut c_void) -> i32;
        fn DisconnectNamedPipe(pipe: Handle) -> i32;
        fn FlushFileBuffers(file: Handle) -> i32;
        fn GetLastError() -> u32;
        fn LocalFree(mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl: *const u16,
            revision: u32,
            descriptor: *mut *mut c_void,
            descriptor_size: *mut u32,
        ) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(Some(0)).collect()
    }

    /// Per-user pipe name, so two users on one machine never reach each other's daemon.
    pub(super) fn pipe_name() -> String {
        let user = format!(
            "{}\\{}",
            std::env::var("USERDOMAIN").unwrap_or_default(),
            std::env::var("USERNAME").unwrap_or_default()
        );
        // FNV-1a: stable across builds, unlike `DefaultHasher`.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for b in user.to_lowercase().bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        format!(r"\\.\pipe\retype-{hash:016x}")
    }

    fn create_pipe(name: &str) -> io::Result<File> {
        unsafe {
            let mut descriptor = ptr::null_mut();
            if ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide(PIPE_SDDL).as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                ptr::null_mut(),
            ) == 0
            {
                return Err(io::Error::last_os_error());
            }
            let security = SecurityAttributes {
                n_length: std::mem::size_of::<SecurityAttributes>() as u32,
                lp_security_descriptor: descriptor,
                b_inherit_handle: 0,
            };
            // FIRST_PIPE_INSTANCE fails if another process already owns the name.
            let handle = CreateNamedPipeW(
                wide(name).as_ptr(),
                PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_TYPE_BYTE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                65536,
                4096,
                0,
                &security,
            );
            let error = io::Error::last_os_error();
            LocalFree(descriptor);
            if handle == INVALID_HANDLE_VALUE {
                return Err(error);
            }
            Ok(File::from_raw_handle(handle))
        }
    }

    /// One control command read from the pipe; send the reply JSON through `reply`.
    pub struct Request {
        pub command: String,
        pub reply: Sender<serde_json::Value>,
    }

    /// Own the pipe and serve it on a background thread. The daemon drains the
    /// returned receiver from its main loop, so all state stays on that thread.
    pub fn listen(name: &str) -> io::Result<Receiver<Request>> {
        let mut pipe = create_pipe(name)?;
        let (tx, rx) = mpsc::channel::<Request>();
        std::thread::Builder::new()
            .name("retype-ipc".into())
            .spawn(move || loop {
                let handle = pipe.as_raw_handle();
                let connected = unsafe {
                    ConnectNamedPipe(handle, ptr::null_mut()) != 0
                        || GetLastError() == ERROR_PIPE_CONNECTED
                };
                if connected {
                    let mut line = String::new();
                    let read = BufReader::new((&mut pipe).take(4096)).read_line(&mut line);
                    if read.is_ok() && !line.is_empty() {
                        let (reply, response) = mpsc::channel();
                        if tx.send(Request { command: line, reply }).is_err() {
                            break; // daemon is gone
                        }
                        if let Ok(value) = response.recv_timeout(Duration::from_secs(3)) {
                            if writeln!(pipe, "{value}").is_ok() {
                                // Let the client read the reply before we cut the connection.
                                unsafe { FlushFileBuffers(handle) };
                            }
                        }
                    }
                }
                unsafe { DisconnectNamedPipe(handle) };
            })?;
        Ok(rx)
    }

    pub fn send(name: &str, cmd: &str) -> Option<serde_json::Value> {
        let deadline = Instant::now() + Duration::from_secs(1);
        let mut pipe = loop {
            // Anonymous impersonation level: the server can't act as the client.
            match OpenOptions::new()
                .read(true)
                .write(true)
                .security_qos_flags(SECURITY_ANONYMOUS)
                .open(name)
            {
                Ok(pipe) => break pipe,
                Err(e) if e.raw_os_error() == Some(ERROR_PIPE_BUSY) && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(10))
                }
                Err(_) => return None,
            }
        };
        writeln!(pipe, "{cmd}").ok()?;
        let mut response = String::new();
        BufReader::new(pipe).read_line(&mut response).ok()?;
        serde_json::from_str(response.trim()).ok()
    }
}

#[cfg(windows)]
pub use windows::Request as WindowsIpcRequest;

/// Start serving this user's control pipe. Fails if a daemon already owns it.
#[cfg(windows)]
pub fn bind_windows_listener() -> std::io::Result<std::sync::mpsc::Receiver<WindowsIpcRequest>> {
    windows::listen(&windows::pipe_name())
}

#[cfg(windows)]
pub fn send_ipc(cmd: &str) -> Option<serde_json::Value> {
    windows::send(&windows::pipe_name(), cmd)
}

#[cfg(not(any(unix, windows)))]
pub fn send_ipc(_cmd: &str) -> Option<serde_json::Value> {
    None
}

#[cfg(all(test, windows))]
mod tests {
    use super::windows::{listen, pipe_name, send};
    use std::time::Duration;

    fn test_pipe(tag: &str) -> String {
        format!(r"\\.\pipe\retype-test-{}-{tag}", std::process::id())
    }

    #[test]
    fn pipe_name_is_per_user_and_stable() {
        assert!(pipe_name().starts_with(r"\\.\pipe\retype-"));
        assert_eq!(pipe_name(), pipe_name());
    }

    #[test]
    fn pipe_answers_repeated_requests_and_large_replies() {
        let name = test_pipe("roundtrip");
        let requests = listen(&name).unwrap();
        let worker = std::thread::spawn(move || {
            for command in ["status", "pause", "status"] {
                let request = requests.recv_timeout(Duration::from_secs(3)).unwrap();
                assert_eq!(request.command.trim(), command);
                request
                    .reply
                    .send(serde_json::json!({ "data": "a".repeat(70_000) }))
                    .unwrap();
            }
        });
        for command in ["status", "pause", "status"] {
            let reply = send(&name, command).expect("daemon reply");
            assert_eq!(reply["data"].as_str().unwrap().len(), 70_000);
        }
        worker.join().unwrap();
    }

    #[test]
    fn second_listener_on_the_same_pipe_is_refused() {
        let name = test_pipe("single");
        let _first = listen(&name).unwrap();
        assert!(listen(&name).is_err());
    }

    #[test]
    fn send_without_a_daemon_returns_none() {
        assert!(send(&test_pipe("nobody"), "status").is_none());
    }
}

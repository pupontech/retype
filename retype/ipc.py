"""Client and server helpers for talking to the running retype daemon.

Linux and macOS use a Unix socket that the daemon serves from its main loop.
Windows has no AF_UNIX in Python, so there the daemon serves a per-user named
pipe from a background thread (``multiprocessing.connection``, stdlib only).
Every pipe connection must pass an HMAC challenge with a random key that only
the current user can read, so other local users cannot drive the daemon.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import socket
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

from .config import control_socket_path, runtime_dir

log = logging.getLogger("retype.ipc")

IpcHandler = Callable[[str, str], dict]


def uses_named_pipe() -> bool:
    """True where the daemon serves IPC over a Windows named pipe instead of a Unix socket."""
    return sys.platform == "win32" and not hasattr(socket, "AF_UNIX")


def pipe_address() -> str:
    """Per-user, per-session pipe name, so two signed-in users never collide."""
    who = f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}"
    session = os.environ.get("SESSIONNAME", "")
    digest = hashlib.sha256(f"{who}|{session}".lower().encode("utf-8")).hexdigest()[:16]
    return rf"\\.\pipe\retype-{digest}"


def pipe_key_path() -> Path:
    return runtime_dir() / "ipc.key"


def _read_pipe_key() -> Optional[bytes]:
    try:
        key = pipe_key_path().read_bytes()
    except OSError:
        return None
    return key if len(key) >= 16 else None


def split_command(raw: str) -> tuple[str, str]:
    parts = raw.strip().split(None, 1)
    cmd = parts[0] if parts else "status"
    arg = parts[1].strip() if len(parts) > 1 else ""
    return cmd, arg


def send_ipc(cmd: str, timeout: float = 2.0) -> Optional[dict]:
    """Send one command to the daemon and return its JSON response, or None if unavailable."""
    if uses_named_pipe():
        return _send_pipe(cmd, timeout)
    if not hasattr(socket, "AF_UNIX"):
        return None
    sock_path = control_socket_path()
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(sock_path))
            s.sendall((cmd + "\n").encode("utf-8"))
            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
        return json.loads(data.decode("utf-8"))
    except Exception:
        return None


def _send_pipe(cmd: str, timeout: float) -> Optional[dict]:
    key = _read_pipe_key()
    if key is None:
        return None
    try:
        from multiprocessing.connection import Client

        with Client(pipe_address(), family="AF_PIPE", authkey=key) as conn:
            conn.send_bytes(cmd.encode("utf-8"))
            if not conn.poll(timeout):
                return None
            return json.loads(conn.recv_bytes(1 << 20).decode("utf-8"))
    except Exception:
        return None


class PipeIpcServer:
    """Serves daemon IPC over a Windows named pipe from a background thread.

    ``handler(cmd, arg)`` runs on the server thread; the daemon guards its state
    with a lock so this is safe alongside the main event loop.
    """

    def __init__(self, handler: IpcHandler, address: Optional[str] = None) -> None:
        self._handler = handler
        self._address = address or pipe_address()
        self._listener = None
        self._wrote_key = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def start(self) -> bool:
        from multiprocessing.connection import Listener

        key = secrets.token_bytes(32)
        listener = None
        try:
            listener = Listener(self._address, family="AF_PIPE", authkey=key)
            key_path = pipe_key_path()
            key_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = key_path.with_suffix(".tmp")
            tmp.write_bytes(key)
            os.replace(tmp, key_path)
        except Exception as exc:
            if listener is not None:
                try:
                    listener.close()
                except Exception:
                    pass
            self._listener = None
            self._wrote_key = False
            log.warning("Could not start the control pipe: %s", exc)
            return False
        self._listener = listener
        self._wrote_key = True
        self._thread = threading.Thread(target=self._serve, name="retype-ipc", daemon=True)
        self._thread.start()
        return True

    def _serve(self) -> None:
        listener = self._listener
        while not self._stop.is_set() and listener is not None:
            try:
                conn = listener.accept()
            except Exception:
                # Failed authentication or a client that hung up mid-handshake.
                if self._stop.is_set():
                    break
                continue
            if self._stop.is_set():
                conn.close()
                break
            try:
                with conn:
                    if not conn.poll(1.0):
                        continue
                    raw = conn.recv_bytes(4096).decode("utf-8", errors="replace")
                    cmd, arg = split_command(raw)
                    resp = self._handler(cmd, arg)
                    conn.send_bytes(json.dumps(resp).encode("utf-8"))
            except Exception as exc:
                log.debug("IPC request failed: %s", exc)

    def close(self) -> None:
        self._stop.set()
        listener, self._listener = self._listener, None
        if listener is not None:
            # accept() blocks in the pipe wait. Opening the pipe raw (no handshake)
            # wakes it and returns at once, even if the thread has already exited and
            # nobody would ever answer an authenticated Client.
            try:
                with open(self._address, "r+b", buffering=0):
                    pass
            except OSError:
                pass
            try:
                listener.close()
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        if self._wrote_key:
            self._wrote_key = False
            try:
                pipe_key_path().unlink()
            except OSError:
                pass

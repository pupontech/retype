"""Small client helper for talking to the running retype daemon over its Unix socket."""

from __future__ import annotations

import json
import socket
from typing import Optional

from .config import control_socket_path


def send_ipc(cmd: str, timeout: float = 2.0) -> Optional[dict]:
    """Send one command to the daemon and return its JSON response, or None if unavailable."""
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

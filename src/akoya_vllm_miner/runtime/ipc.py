from __future__ import annotations

import base64
import json
import os
import socket
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IPC_VERSION = 1


class IpcError(RuntimeError):
    pass


@dataclass(frozen=True)
class CoordinatorEndpoint:
    kind: str
    address: str

    def to_env(self) -> str:
        return f"{self.kind}:{self.address}"

    @classmethod
    def from_env(cls, value: str) -> CoordinatorEndpoint:
        kind, sep, address = value.partition(":")
        if sep != ":" or kind not in {"unix", "tcp"} or not address:
            raise IpcError(f"invalid coordinator endpoint: {value!r}")
        return cls(kind=kind, address=address)


def default_unix_socket_path() -> Path:
    base = Path(os.getenv("AKOYA_VLLM_IPC_DIR", tempfile.gettempdir()))
    return base / f"akoya-vllm-{os.getpid()}.sock"


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def unb64(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"))


def send_message(sock: socket.socket, message: dict[str, Any]) -> None:
    payload = dict(message)
    payload.setdefault("version", IPC_VERSION)
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
    sock.sendall(encoded)


def read_message(fileobj) -> dict[str, Any]:
    line = fileobj.readline()
    if not line:
        raise IpcError("coordinator connection closed")
    data = json.loads(line.decode("utf-8"))
    if data.get("version") != IPC_VERSION:
        raise IpcError(f"unsupported IPC version: {data.get('version')!r}")
    return data


def connect(endpoint: CoordinatorEndpoint, *, timeout: float = 2.0) -> socket.socket:
    if endpoint.kind == "unix":
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect(endpoint.address)
        return sock

    host, sep, port_text = endpoint.address.rpartition(":")
    if sep != ":":
        raise IpcError(f"invalid TCP coordinator endpoint: {endpoint.address!r}")
    sock = socket.create_connection((host, int(port_text)), timeout=timeout)
    return sock


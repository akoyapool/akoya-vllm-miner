from __future__ import annotations

from collections.abc import Iterable

from blake3 import blake3

DIGEST_SIZE = 32


def blake3_digest(data: bytes, key: bytes | None = None, length: int = DIGEST_SIZE) -> bytes:
    if key is None:
        return blake3(data).digest(length=length)
    if len(key) != DIGEST_SIZE:
        raise ValueError(f"key must be 32 bytes, got {len(key)}")
    return blake3(data, key=key).digest(length=length)


def encode_bytes(data: bytes) -> bytes:
    return len(data).to_bytes(4, "little") + data


def encode_str(value: str) -> bytes:
    return encode_bytes(value.encode("utf-8"))


def domain_hash(domain: str, parts: Iterable[bytes]) -> bytes:
    payload = bytearray()
    payload.extend(encode_str(domain))
    for part in parts:
        payload.extend(encode_bytes(part))
    return blake3_digest(bytes(payload))


def stream_bytes(seed: bytes, domain: str, length: int) -> bytes:
    if len(seed) != DIGEST_SIZE:
        raise ValueError(f"seed must be 32 bytes, got {len(seed)}")
    out = bytearray()
    counter = 0
    while len(out) < length:
        msg = domain.encode("ascii") + counter.to_bytes(8, "little")
        out.extend(blake3_digest(msg, key=seed))
        counter += 1
    return bytes(out[:length])

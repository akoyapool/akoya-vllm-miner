from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np

from .libs import NativeLibraryError, has_symbol, load_default_gemm_capi


TENSOR_HASH_THREADS = 128
TENSOR_HASH_STAGES = 2
TENSOR_HASH_LEAVES = 512
LEAF_SIZE = 1024


@dataclass(frozen=True)
class NativeTensorHash:
    root: object
    roots: object
    leaf_cvs: object | None = None


@dataclass(frozen=True)
class NativeCommitmentHash:
    commit_a: object
    commit_b: object


def _ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _device_id(torch, device) -> int:
    if getattr(device, "index", None) is not None:
        return int(device.index)
    return int(torch.cuda.current_device())


def _num_blocks(data_size: int) -> int:
    return (int(data_size) + (TENSOR_HASH_THREADS * LEAF_SIZE) - 1) // (
        TENSOR_HASH_THREADS * LEAF_SIZE
    )


def _key_tensor(torch, key: bytes, device):
    if len(key) != 32:
        raise ValueError("native tensor hash key must be 32 bytes")
    return torch.from_numpy(np.frombuffer(key, dtype=np.uint8).copy()).to(device=device)


def _load_required_lib():
    info, lib = load_default_gemm_capi()
    if not info.supports_current_sm:
        raise RuntimeError(f"{info.path} does not support current GPU {info.gpu.sm}")
    if not has_symbol(lib, "pearl_capi_tensor_hash"):
        raise RuntimeError(f"{info.path} does not export pearl_capi_tensor_hash")
    if not has_symbol(lib, "pearl_capi_commitment_hash_from_merkle_roots"):
        raise RuntimeError(f"{info.path} does not export pearl_capi_commitment_hash_from_merkle_roots")
    return info, lib


def tensor_hash(torch, data, key: bytes, *, with_leaf_cvs: bool = False) -> NativeTensorHash:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for native tensor hash")
    if data.device.type != "cuda":
        raise TypeError("native tensor hash input must be a CUDA tensor")
    if data.dtype not in (torch.uint8, torch.int8):
        raise TypeError(f"native tensor hash input must be uint8/int8, got {data.dtype}")

    info, lib = _load_required_lib()
    data_u8 = data.contiguous().to(torch.uint8)
    data_size = int(data_u8.numel())
    if data_size > 0xFFFFFFFF:
        raise ValueError("native tensor hash CAPI accepts at most uint32 data_size")

    root = torch.empty((32,), device=data_u8.device, dtype=torch.uint8)
    roots_bytes = int(lib.pearl_capi_get_required_scratchpad_bytes(data_size, TENSOR_HASH_THREADS))
    roots = torch.empty((roots_bytes,), device=data_u8.device, dtype=torch.uint8)
    key_t = _key_tensor(torch, key, data_u8.device)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(data_u8.device).cuda_stream))
    blocks = _num_blocks(data_size)
    device_id = _device_id(torch, data_u8.device)

    if with_leaf_cvs:
        if not has_symbol(lib, "pearl_capi_tensor_hash_leaf_cvs"):
            raise RuntimeError(f"{info.path} does not export pearl_capi_tensor_hash_leaf_cvs")
        leaf_count = (data_size + LEAF_SIZE - 1) // LEAF_SIZE
        leaf_cvs = torch.empty((leaf_count * 32,), device=data_u8.device, dtype=torch.uint8)
        rc = int(
            lib.pearl_capi_tensor_hash_leaf_cvs(
                _ptr(data_u8),
                data_size,
                _ptr(root),
                _ptr(key_t),
                blocks,
                TENSOR_HASH_THREADS,
                TENSOR_HASH_STAGES,
                TENSOR_HASH_LEAVES,
                _ptr(roots),
                _ptr(leaf_cvs),
                device_id,
                stream,
            )
        )
    else:
        leaf_cvs = None
        rc = int(
            lib.pearl_capi_tensor_hash(
                _ptr(data_u8),
                data_size,
                _ptr(root),
                _ptr(key_t),
                blocks,
                TENSOR_HASH_THREADS,
                TENSOR_HASH_STAGES,
                TENSOR_HASH_LEAVES,
                _ptr(roots),
                device_id,
                stream,
            )
        )
    if rc != 0:
        raise NativeLibraryError(f"native tensor hash returned {rc}")
    return NativeTensorHash(root=root, roots=roots, leaf_cvs=leaf_cvs)


def commitment_hash_from_roots(torch, hash_a, hash_b, key: bytes) -> NativeCommitmentHash:
    if hash_a.device.type != "cuda" or hash_b.device.type != "cuda":
        raise TypeError("native commitment hash inputs must be CUDA tensors")
    if hash_a.numel() != 32 or hash_b.numel() != 32:
        raise ValueError("native commitment hash roots must be 32 bytes")
    _, lib = _load_required_lib()

    hash_a_u8 = hash_a.contiguous().to(torch.uint8)
    hash_b_u8 = hash_b.contiguous().to(torch.uint8)
    key_t = _key_tensor(torch, key, hash_a_u8.device)
    commit_a = torch.empty((32,), device=hash_a_u8.device, dtype=torch.uint8)
    commit_b = torch.empty((32,), device=hash_a_u8.device, dtype=torch.uint8)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(hash_a_u8.device).cuda_stream))
    rc = int(
        lib.pearl_capi_commitment_hash_from_merkle_roots(
            _ptr(hash_a_u8),
            _ptr(hash_b_u8),
            _ptr(key_t),
            _ptr(commit_a),
            _ptr(commit_b),
            _device_id(torch, hash_a_u8.device),
            stream,
        )
    )
    if rc != 0:
        raise NativeLibraryError(f"native commitment hash returned {rc}")
    return NativeCommitmentHash(commit_a=commit_a, commit_b=commit_b)


def moe_routing_offsets_hash(torch, routing_end_offsets: tuple[int, ...], key: bytes, device) -> object:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for native MoE routing offsets hash")
    if len(routing_end_offsets) > 256:
        raise ValueError("MoE routing offsets payload supports at most 256 experts")
    _, lib = _load_required_lib()
    if not has_symbol(lib, "pearl_capi_moe_routing_offsets_hash"):
        raise RuntimeError("native library does not export pearl_capi_moe_routing_offsets_hash")

    payload = bytearray(1024)
    for index, offset in enumerate(routing_end_offsets):
        payload[index * 4 : index * 4 + 4] = int(offset).to_bytes(4, "little", signed=False)
    payload_t = torch.from_numpy(np.frombuffer(bytes(payload), dtype=np.uint8).copy()).to(device=device)
    key_t = _key_tensor(torch, key, device)
    out = torch.empty((32,), device=device, dtype=torch.uint8)
    stream = ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    rc = int(
        lib.pearl_capi_moe_routing_offsets_hash(
            _ptr(payload_t),
            _ptr(key_t),
            _ptr(out),
            stream,
        )
    )
    if rc != 0:
        raise NativeLibraryError(f"native MoE routing offsets hash returned {rc}")
    return out

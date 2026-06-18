from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .libs import NativeLibraryError, candidate_lib_dirs, has_symbol


@dataclass(frozen=True)
class NativeMerkleProof:
    root: bytes
    total_leaves: int
    leaf_indices: tuple[int, ...]
    siblings: tuple[bytes, ...]
    leaf_data: tuple[bytes, ...] = ()


class NativeLeafCvMerkleHandle:
    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p, root: bytes, total_leaves: int) -> None:
        self._lib = lib
        self._handle = handle
        self.root = root
        self.total_leaves = int(total_leaves)

    @property
    def closed(self) -> bool:
        return not bool(self._handle)

    def close(self) -> None:
        if self._handle:
            self._lib.pearl_capi_leaf_cv_merkle_tree_free(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def proof(
        self,
        *,
        leaf_data: tuple[bytes, ...],
        row_indices: tuple[int, ...],
    ) -> NativeMerkleProof:
        if self.closed:
            raise NativeLibraryError("native leaf-CV Merkle handle is closed")
        if not leaf_data:
            raise ValueError("leaf_data must not be empty")
        if not row_indices:
            raise ValueError("row_indices must not be empty")

        leaf_blob = b"".join(leaf_data)
        if len(leaf_blob) % 1024:
            raise ValueError("leaf_data chunks must be 1024 bytes")

        rows = (ctypes.c_uint32 * len(row_indices))(*[int(row) for row in row_indices])
        leaf_data_buf = ctypes.create_string_buffer(leaf_blob)
        leaf_indices_ptr = ctypes.POINTER(ctypes.c_uint32)()
        leaf_indices_len = ctypes.c_size_t(0)
        siblings_ptr = ctypes.c_void_p()
        sibling_count = ctypes.c_size_t(0)
        err_msg = ctypes.c_void_p()

        rc = self._lib.pearl_capi_merkle_proof_from_leaf_cv_handle(
            self._handle,
            ctypes.cast(leaf_data_buf, ctypes.c_void_p),
            ctypes.c_size_t(len(leaf_blob)),
            rows,
            ctypes.c_size_t(len(row_indices)),
            ctypes.byref(leaf_indices_ptr),
            ctypes.byref(leaf_indices_len),
            ctypes.byref(siblings_ptr),
            ctypes.byref(sibling_count),
            ctypes.byref(err_msg),
        )

        try:
            if rc != 0:
                message = "native leaf-CV Merkle handle proof failed"
                if err_msg:
                    message = ctypes.cast(err_msg, ctypes.c_char_p).value.decode("utf-8", "replace")
                raise NativeLibraryError(message)

            leaf_indices = tuple(
                int(leaf_indices_ptr[i]) for i in range(int(leaf_indices_len.value))
            )
            sibling_bytes = b""
            if siblings_ptr and sibling_count.value:
                sibling_bytes = ctypes.string_at(siblings_ptr, int(sibling_count.value) * 32)
            siblings = tuple(
                sibling_bytes[i : i + 32] for i in range(0, len(sibling_bytes), 32)
            )
            return NativeMerkleProof(
                root=self.root,
                total_leaves=self.total_leaves,
                leaf_indices=leaf_indices,
                siblings=siblings,
            )
        finally:
            if leaf_indices_ptr:
                self._lib.pearl_capi_free_u32_buffer(leaf_indices_ptr, leaf_indices_len)
            if siblings_ptr:
                self._lib.pearl_capi_free_buffer(siblings_ptr, sibling_count.value * 32)
            if err_msg:
                self._lib.pearl_capi_free_string(err_msg)


def _library_names() -> tuple[str, ...]:
    if platform.system() == "Windows":
        return ("pearl_mining_capi.dll", "libpearl_mining_capi.dll")
    return ("libpearl_mining_capi.so", "pearl_mining_capi.so")


def find_mining_library() -> Path:
    env = os.getenv("AKOYA_PEARL_MINING_LIB")
    if env:
        path = Path(env)
        if path.exists():
            return path
        raise NativeLibraryError(f"AKOYA_PEARL_MINING_LIB does not exist: {path}")

    searched: list[Path] = []
    for directory in candidate_lib_dirs():
        for name in _library_names():
            path = directory / name
            searched.append(path)
            if path.exists():
                return path
    raise NativeLibraryError(
        "could not find Akoya Pearl mining CAPI library; searched:\n"
        + "\n".join(str(path) for path in searched)
    )


def _load_cdll(path: Path) -> ctypes.CDLL:
    try:
        if platform.system() == "Windows":
            return ctypes.CDLL(str(path), winmode=0)
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise NativeLibraryError(f"failed to load {path}: {exc}") from exc


def _configure(lib: ctypes.CDLL) -> ctypes.CDLL:
    required = (
        "pearl_capi_free_buffer",
        "pearl_capi_free_string",
        "pearl_capi_free_u32_buffer",
        "pearl_capi_merkle_proof_from_leaf_cvs",
    )
    missing = [name for name in required if not has_symbol(lib, name)]
    if missing:
        raise NativeLibraryError(
            "Pearl mining CAPI is missing required symbols: " + ", ".join(missing)
        )

    lib.pearl_capi_free_buffer.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.pearl_capi_free_buffer.restype = None
    lib.pearl_capi_free_string.argtypes = [ctypes.c_void_p]
    lib.pearl_capi_free_string.restype = None
    lib.pearl_capi_free_u32_buffer.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t]
    lib.pearl_capi_free_u32_buffer.restype = None
    lib.pearl_capi_merkle_proof_from_leaf_cvs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.pearl_capi_merkle_proof_from_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_merkle_build_tree_from_leaf_cvs"):
        lib.pearl_capi_merkle_build_tree_from_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.pearl_capi_merkle_build_tree_from_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_merkle_proof_from_leaf_cv_handle"):
        lib.pearl_capi_merkle_proof_from_leaf_cv_handle.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.pearl_capi_merkle_proof_from_leaf_cv_handle.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_leaf_cv_merkle_tree_free"):
        lib.pearl_capi_leaf_cv_merkle_tree_free.argtypes = [ctypes.c_void_p]
        lib.pearl_capi_leaf_cv_merkle_tree_free.restype = None
    if has_symbol(lib, "pearl_capi_merkle_root_and_proof"):
        lib.pearl_capi_merkle_root_and_proof.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.pearl_capi_merkle_root_and_proof.restype = ctypes.c_int
    return lib


@lru_cache(maxsize=1)
def load_default_mining_capi() -> ctypes.CDLL:
    return _configure(_load_cdll(find_mining_library()))


def merkle_proof_from_leaf_cvs(
    *,
    leaf_cvs: bytes,
    leaf_data: tuple[bytes, ...],
    key: bytes,
    row_indices: tuple[int, ...],
    num_rows: int,
    row_width: int,
) -> NativeMerkleProof:
    if len(key) != 32:
        raise ValueError("key must be 32 bytes")
    if not leaf_cvs or len(leaf_cvs) % 32:
        raise ValueError("leaf_cvs must be a non-empty multiple of 32 bytes")
    if not leaf_data:
        raise ValueError("leaf_data must not be empty")
    if not row_indices:
        raise ValueError("row_indices must not be empty")

    leaf_blob = b"".join(leaf_data)
    if len(leaf_blob) % 1024:
        raise ValueError("leaf_data chunks must be 1024 bytes")

    lib = load_default_mining_capi()
    rows = (ctypes.c_uint32 * len(row_indices))(*[int(row) for row in row_indices])
    root = (ctypes.c_uint8 * 32)()
    total_leaves = ctypes.c_uint32(0)
    leaf_indices_ptr = ctypes.POINTER(ctypes.c_uint32)()
    leaf_indices_len = ctypes.c_size_t(0)
    siblings_ptr = ctypes.c_void_p()
    sibling_count = ctypes.c_size_t(0)
    err_msg = ctypes.c_void_p()

    leaf_cvs_buf = ctypes.create_string_buffer(leaf_cvs)
    leaf_data_buf = ctypes.create_string_buffer(leaf_blob)
    key_buf = ctypes.create_string_buffer(key)

    rc = lib.pearl_capi_merkle_proof_from_leaf_cvs(
        ctypes.cast(leaf_cvs_buf, ctypes.c_void_p),
        ctypes.c_size_t(len(leaf_cvs)),
        ctypes.cast(leaf_data_buf, ctypes.c_void_p),
        ctypes.c_size_t(len(leaf_blob)),
        ctypes.cast(key_buf, ctypes.c_void_p),
        rows,
        ctypes.c_size_t(len(row_indices)),
        ctypes.c_size_t(int(num_rows)),
        ctypes.c_size_t(int(row_width)),
        ctypes.cast(root, ctypes.c_void_p),
        ctypes.byref(total_leaves),
        ctypes.byref(leaf_indices_ptr),
        ctypes.byref(leaf_indices_len),
        ctypes.byref(siblings_ptr),
        ctypes.byref(sibling_count),
        ctypes.byref(err_msg),
    )

    try:
        if rc != 0:
            message = "native merkle proof failed"
            if err_msg:
                message = ctypes.cast(err_msg, ctypes.c_char_p).value.decode("utf-8", "replace")
            raise NativeLibraryError(message)

        leaf_indices = tuple(
            int(leaf_indices_ptr[i]) for i in range(int(leaf_indices_len.value))
        )
        sibling_bytes = b""
        if siblings_ptr and sibling_count.value:
            sibling_bytes = ctypes.string_at(siblings_ptr, int(sibling_count.value) * 32)
        siblings = tuple(
            sibling_bytes[i : i + 32] for i in range(0, len(sibling_bytes), 32)
        )
        return NativeMerkleProof(
            root=bytes(root),
            total_leaves=int(total_leaves.value),
            leaf_indices=leaf_indices,
            siblings=siblings,
            leaf_data=tuple(leaf_data),
        )
    finally:
        if leaf_indices_ptr:
            lib.pearl_capi_free_u32_buffer(leaf_indices_ptr, leaf_indices_len)
        if siblings_ptr:
            lib.pearl_capi_free_buffer(siblings_ptr, sibling_count.value * 32)
        if err_msg:
            lib.pearl_capi_free_string(err_msg)


def merkle_root_and_proof(
    *,
    data: bytes,
    key: bytes,
    row_indices: tuple[int, ...],
    row_width: int,
) -> NativeMerkleProof:
    if len(key) != 32:
        raise ValueError("key must be 32 bytes")
    if not data:
        raise ValueError("data must not be empty")
    if not row_indices:
        raise ValueError("row_indices must not be empty")
    if row_width <= 0:
        raise ValueError("row_width must be positive")

    lib = load_default_mining_capi()
    if not has_symbol(lib, "pearl_capi_merkle_root_and_proof"):
        raise NativeLibraryError("Pearl mining CAPI is missing pearl_capi_merkle_root_and_proof")

    rows = (ctypes.c_uint32 * len(row_indices))(*[int(row) for row in row_indices])
    root = (ctypes.c_uint8 * 32)()
    total_leaves = ctypes.c_uint32(0)
    leaf_data_ptr = ctypes.c_void_p()
    leaf_count = ctypes.c_size_t(0)
    leaf_indices_ptr = ctypes.POINTER(ctypes.c_uint32)()
    leaf_indices_len = ctypes.c_size_t(0)
    siblings_ptr = ctypes.c_void_p()
    sibling_count = ctypes.c_size_t(0)
    err_msg = ctypes.c_void_p()

    data_buf = ctypes.create_string_buffer(data)
    key_buf = ctypes.create_string_buffer(key)

    rc = lib.pearl_capi_merkle_root_and_proof(
        ctypes.cast(data_buf, ctypes.c_void_p),
        ctypes.c_size_t(len(data)),
        ctypes.cast(key_buf, ctypes.c_void_p),
        rows,
        ctypes.c_size_t(len(row_indices)),
        ctypes.c_size_t(int(row_width)),
        ctypes.cast(root, ctypes.c_void_p),
        ctypes.byref(total_leaves),
        ctypes.byref(leaf_data_ptr),
        ctypes.byref(leaf_count),
        ctypes.byref(leaf_indices_ptr),
        ctypes.byref(leaf_indices_len),
        ctypes.byref(siblings_ptr),
        ctypes.byref(sibling_count),
        ctypes.byref(err_msg),
    )

    try:
        if rc != 0:
            message = "native merkle root/proof failed"
            if err_msg:
                message = ctypes.cast(err_msg, ctypes.c_char_p).value.decode("utf-8", "replace")
            raise NativeLibraryError(message)

        leaf_indices = tuple(
            int(leaf_indices_ptr[i]) for i in range(int(leaf_indices_len.value))
        )
        sibling_bytes = b""
        if siblings_ptr and sibling_count.value:
            sibling_bytes = ctypes.string_at(siblings_ptr, int(sibling_count.value) * 32)
        siblings = tuple(
            sibling_bytes[i : i + 32] for i in range(0, len(sibling_bytes), 32)
        )
        leaf_data_bytes = b""
        if leaf_data_ptr and leaf_count.value:
            leaf_data_bytes = ctypes.string_at(leaf_data_ptr, int(leaf_count.value) * 1024)
        leaf_data = tuple(
            leaf_data_bytes[i : i + 1024] for i in range(0, len(leaf_data_bytes), 1024)
        )
        return NativeMerkleProof(
            root=bytes(root),
            total_leaves=int(total_leaves.value),
            leaf_indices=leaf_indices,
            siblings=siblings,
            leaf_data=leaf_data,
        )
    finally:
        if leaf_data_ptr:
            lib.pearl_capi_free_buffer(leaf_data_ptr, leaf_count.value * 1024)
        if leaf_indices_ptr:
            lib.pearl_capi_free_u32_buffer(leaf_indices_ptr, leaf_indices_len)
        if siblings_ptr:
            lib.pearl_capi_free_buffer(siblings_ptr, sibling_count.value * 32)
        if err_msg:
            lib.pearl_capi_free_string(err_msg)


def build_leaf_cv_merkle_handle(
    *,
    leaf_cvs: bytes,
    key: bytes,
    num_rows: int,
    row_width: int,
    expected_root: bytes | None = None,
) -> NativeLeafCvMerkleHandle:
    if len(key) != 32:
        raise ValueError("key must be 32 bytes")
    if not leaf_cvs or len(leaf_cvs) % 32:
        raise ValueError("leaf_cvs must be a non-empty multiple of 32 bytes")

    lib = load_default_mining_capi()
    required = (
        "pearl_capi_merkle_build_tree_from_leaf_cvs",
        "pearl_capi_merkle_proof_from_leaf_cv_handle",
        "pearl_capi_leaf_cv_merkle_tree_free",
    )
    missing = [name for name in required if not has_symbol(lib, name)]
    if missing:
        raise NativeLibraryError(
            "Pearl mining CAPI is missing leaf-CV handle symbols: " + ", ".join(missing)
        )

    handle = ctypes.c_void_p()
    root = (ctypes.c_uint8 * 32)()
    total_leaves = ctypes.c_uint32(0)
    err_msg = ctypes.c_void_p()
    leaf_cvs_buf = ctypes.create_string_buffer(leaf_cvs)
    key_buf = ctypes.create_string_buffer(key)

    rc = lib.pearl_capi_merkle_build_tree_from_leaf_cvs(
        ctypes.cast(leaf_cvs_buf, ctypes.c_void_p),
        ctypes.c_size_t(len(leaf_cvs)),
        ctypes.cast(key_buf, ctypes.c_void_p),
        ctypes.c_size_t(int(num_rows)),
        ctypes.c_size_t(int(row_width)),
        ctypes.byref(handle),
        ctypes.cast(root, ctypes.c_void_p),
        ctypes.byref(total_leaves),
        ctypes.byref(err_msg),
    )

    try:
        if rc != 0:
            message = "native leaf-CV Merkle handle build failed"
            if err_msg:
                message = ctypes.cast(err_msg, ctypes.c_char_p).value.decode("utf-8", "replace")
            raise NativeLibraryError(message)
        root_bytes = bytes(root)
        if expected_root is not None and len(expected_root) == 32 and root_bytes != expected_root:
            lib.pearl_capi_leaf_cv_merkle_tree_free(handle)
            raise NativeLibraryError("leaf CV root does not match expected root")
        return NativeLeafCvMerkleHandle(
            lib=lib,
            handle=handle,
            root=root_bytes,
            total_leaves=int(total_leaves.value),
        )
    finally:
        if err_msg:
            lib.pearl_capi_free_string(err_msg)

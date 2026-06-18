from __future__ import annotations

import ctypes
import os
import platform
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


class NativeLibraryError(RuntimeError):
    pass


@dataclass(frozen=True)
class GpuInfo:
    name: str
    major: int
    minor: int
    memory_total_mib: int | None = None

    @property
    def sm(self) -> str:
        return f"sm_{self.major}{self.minor}"


@dataclass(frozen=True)
class NativeLibraryInfo:
    path: Path
    abi_version: int
    build_profile: str
    host_signal_header_size: int
    supports_current_sm: bool
    has_useful_gemm: bool
    has_useful_op: bool
    has_moe_useful_op: bool
    has_tensor_hash: bool
    has_commitment_hash: bool
    has_useful_b_hash_cache: bool
    gpu: GpuInfo


MIN_USEFUL_CAPI_ABI = 5
EXPECTED_HOST_SIGNAL_HEADER_SIZE = 768


class PearlCapiNoisyGemmParams(ctypes.Structure):
    _fields_ = [
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("bM", ctypes.c_int32),
        ("bN", ctypes.c_int32),
        ("bK", ctypes.c_int32),
        ("cM", ctypes.c_int32),
        ("cN", ctypes.c_int32),
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("EAL", ctypes.c_void_p),
        ("EAL_fp16", ctypes.c_void_p),
        ("EBR", ctypes.c_void_p),
        ("EBR_fp16", ctypes.c_void_p),
        ("EAR_R_major", ctypes.c_void_p),
        ("EBL_R_major", ctypes.c_void_p),
        ("EAR_K_major", ctypes.c_void_p),
        ("EBL_K_major", ctypes.c_void_p),
        ("AxEBL_fp16", ctypes.c_void_p),
        ("EARxBpEB_fp16", ctypes.c_void_p),
        ("ApEA", ctypes.c_void_p),
        ("BpEB", ctypes.c_void_p),
        ("A_scales", ctypes.c_void_p),
        ("B_scales", ctypes.c_void_p),
        ("C", ctypes.c_void_p),
        ("host_signal_header_pinned", ctypes.c_void_p),
        ("host_signal_sync", ctypes.c_void_p),
        ("pow_target", ctypes.c_void_p),
        ("pow_key", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("a_hash_m", ctypes.c_int32),
        ("th_num_blocks", ctypes.c_uint32),
        ("th_threads", ctypes.c_uint32),
        ("th_stages", ctypes.c_uint32),
        ("th_leaves", ctypes.c_uint32),
        ("device_id", ctypes.c_int32),
        ("Key", ctypes.c_void_p),
        ("AHash", ctypes.c_void_p),
        ("BHash", ctypes.c_void_p),
        ("Roots", ctypes.c_void_p),
        ("ALeafCvs", ctypes.c_void_p),
        ("CommitA", ctypes.c_void_p),
        ("CommitB", ctypes.c_void_p),
        ("UsefulBCache", ctypes.c_void_p),
        ("BLeafCvs", ctypes.c_void_p),
    ]


class PearlCapiUsefulBCacheStats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("entries", ctypes.c_uint64),
        ("bytes", ctypes.c_uint64),
        ("mode", ctypes.c_int32),
    ]


class PearlCapiUsefulOpMemoryStats(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("cache_mode", ctypes.c_int32),
        ("signal_ring_size", ctypes.c_int32),
        ("job_state_bytes", ctypes.c_uint64),
        ("signal_device_bytes", ctypes.c_uint64),
        ("signal_host_bytes", ctypes.c_uint64),
        ("noise_factor_bytes", ctypes.c_uint64),
        ("noised_matrix_bytes", ctypes.c_uint64),
        ("hash_bytes", ctypes.c_uint64),
        ("leaf_cv_bytes", ctypes.c_uint64),
        ("roots_bytes", ctypes.c_uint64),
        ("accumulator_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("b_cache_bytes", ctypes.c_uint64),
        ("explicit_device_bytes", ctypes.c_uint64),
        ("total_device_bytes", ctypes.c_uint64),
        ("total_host_bytes", ctypes.c_uint64),
        ("completed_launches", ctypes.c_uint64),
        ("hit_signals", ctypes.c_uint64),
        ("no_hit_signals", ctypes.c_uint64),
        ("overwritten_signals", ctypes.c_uint64),
    ]


class PearlCapiUsefulOpDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("m", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("bM", ctypes.c_int32),
        ("bN", ctypes.c_int32),
        ("bK", ctypes.c_int32),
        ("cM", ctypes.c_int32),
        ("cN", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("cache_mode", ctypes.c_int32),
        ("cache_max_bytes", ctypes.c_uint64),
        ("signal_ring_size", ctypes.c_int32),
        ("th_threads", ctypes.c_uint32),
        ("th_stages", ctypes.c_uint32),
        ("th_leaves", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class PearlCapiUsefulOpJobState(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("job_key", ctypes.c_void_p),
        ("target_words", ctypes.c_void_p),
        ("pool_seed", ctypes.c_void_p),
        ("config_bytes", ctypes.c_void_p),
        ("config_size", ctypes.c_uint32),
        ("audit_k", ctypes.c_int32),
        ("challenge_A", ctypes.c_void_p),
        ("challenge_rows", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class PearlCapiUsefulOpLaunch(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sequence", ctypes.c_uint64),
        ("A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("A_scales", ctypes.c_void_p),
        ("B_scales", ctypes.c_void_p),
        ("C", ctypes.c_void_p),
        ("a_hash_m", ctypes.c_int32),
        ("output_m", ctypes.c_int32),
        ("output_row_offset", ctypes.c_int32),
        ("output_dtype", ctypes.c_int32),
        ("active_m", ctypes.c_int32),
        ("active_n", ctypes.c_int32),
        ("active_k", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class PearlCapiUsefulOpSignal(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sequence", ctypes.c_uint64),
        ("status", ctypes.c_int32),
        ("tile_row", ctypes.c_int32),
        ("tile_col", ctypes.c_int32),
        ("snapshot_slot", ctypes.c_int32),
        ("a_hash_m", ctypes.c_int32),
        ("payable_m", ctypes.c_int32),
        ("active_m", ctypes.c_int32),
        ("host_signal_header_size", ctypes.c_uint32),
        ("target_words", ctypes.c_uint32 * 8),
        ("job_key", ctypes.c_uint8 * 32),
        ("hash_a", ctypes.c_uint8 * 32),
        ("hash_b", ctypes.c_uint8 * 32),
        ("claimed_hash", ctypes.c_uint8 * 32),
        ("host_signal_header", ctypes.c_uint8 * 768),
    ]


class PearlCapiMoeUsefulOpDesc(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_m", ctypes.c_int32),
        ("n_per_expert", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("num_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("bM", ctypes.c_int32),
        ("bN", ctypes.c_int32),
        ("bK", ctypes.c_int32),
        ("cM", ctypes.c_int32),
        ("cN", ctypes.c_int32),
        ("device_id", ctypes.c_int32),
        ("signal_ring_size", ctypes.c_int32),
        ("th_threads", ctypes.c_uint32),
        ("th_stages", ctypes.c_uint32),
        ("th_leaves", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class PearlCapiMoeUsefulOpLaunch(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sequence", ctypes.c_uint64),
        ("A", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("challenge_A", ctypes.c_void_p),
        ("B", ctypes.c_void_p),
        ("A_scales", ctypes.c_void_p),
        ("B_scales", ctypes.c_void_p),
        ("C", ctypes.c_void_p),
        ("active_m", ctypes.c_int32),
        ("output_m", ctypes.c_int32),
        ("output_n", ctypes.c_int32),
        ("output_row_offset", ctypes.c_int32),
        ("output_dtype", ctypes.c_int32),
        ("topk_id_dtype", ctypes.c_int32),
        ("flags", ctypes.c_uint32),
    ]


class PearlCapiMoeUsefulOpSignal(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sequence", ctypes.c_uint64),
        ("launch_sequence", ctypes.c_uint64),
        ("status", ctypes.c_int32),
        ("expert_index", ctypes.c_int32),
        ("tile_row", ctypes.c_int32),
        ("tile_col", ctypes.c_int32),
        ("active_m", ctypes.c_int32),
        ("snapshot_slot", ctypes.c_int32),
        ("host_signal_header_size", ctypes.c_uint32),
        ("num_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("n_per_expert", ctypes.c_int32),
        ("routing_total", ctypes.c_uint32),
        ("target_words", ctypes.c_uint32 * 8),
        ("hash_a", ctypes.c_uint8 * 32),
        ("hash_b", ctypes.c_uint8 * 32),
        ("routing_hash", ctypes.c_uint8 * 32),
        ("claimed_hash", ctypes.c_uint8 * 32),
        ("host_signal_header", ctypes.c_uint8 * 768),
    ]


class PearlCapiNoiseBParams(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("B", ctypes.c_void_p),
        ("EAR_K_major", ctypes.c_void_p),
        ("EBL_R_major", ctypes.c_void_p),
        ("EBR", ctypes.c_void_p),
        ("EARxBpEB", ctypes.c_void_p),
        ("BpEB", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
    ]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def candidate_lib_dirs() -> list[Path]:
    dirs: list[Path] = []
    env = os.getenv("AKOYA_NATIVE_LIB_DIR")
    if env:
        dirs.append(Path(env))

    root = repo_root()
    dirs.extend(
        [
            root / "native" / "lib",
            root / "dist" / "native" / "lib",
            Path.cwd() / "native" / "lib",
        ]
    )
    return [d for d in dirs if d.exists()]


def _run_nvidia_smi() -> str:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if proc.returncode != 0:
        raise NativeLibraryError(f"nvidia-smi failed: {proc.stdout.strip()}")
    return proc.stdout.strip().splitlines()[0]


def current_gpu() -> GpuInfo:
    line = _run_nvidia_smi()
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        raise NativeLibraryError(f"unexpected nvidia-smi output: {line}")
    major, minor = parts[1].split(".", 1)
    memory = None
    if len(parts) >= 3:
        try:
            memory = int(parts[2].split()[0])
        except ValueError:
            memory = None
    return GpuInfo(name=parts[0], major=int(major), minor=int(minor), memory_total_mib=memory)


def profile_for_sm(gpu: GpuInfo) -> list[str]:
    if gpu.major == 7 and gpu.minor == 0:
        return ["volta"]
    if gpu.major == 7 and gpu.minor == 5:
        return ["turing"]
    if gpu.major == 8 and gpu.minor in (0, 6):
        return ["ampere", "portable"]
    if gpu.major == 8 and gpu.minor == 9:
        return ["ada", "portable"]
    if gpu.major == 9 and gpu.minor == 0:
        return ["h100"]
    if gpu.major == 10 and gpu.minor == 0:
        return ["b200"]
    if gpu.major == 12 and gpu.minor == 0:
        return ["blackwell"]
    return ["portable"]


def _library_names(profile: str) -> list[str]:
    return [
        f"libpearl_gemm_capi_{profile}.so",
        f"pearl_gemm_capi_{profile}.dll",
        "libpearl_gemm_capi.so",
        "pearl_gemm_capi.dll",
    ]


def find_gemm_library(gpu: GpuInfo | None = None) -> Path:
    gpu = gpu or current_gpu()
    profiles = profile_for_sm(gpu)
    searched: list[Path] = []
    for directory in candidate_lib_dirs():
        for profile in profiles:
            for name in _library_names(profile):
                path = directory / name
                searched.append(path)
                if path.exists():
                    return path
    raise NativeLibraryError(
        "could not find Akoya GEMM CAPI library; searched:\n"
        + "\n".join(str(p) for p in searched)
    )


def _load_cdll(path: Path) -> ctypes.CDLL:
    try:
        if platform.system() == "Windows":
            return ctypes.CDLL(str(path), winmode=0)
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise NativeLibraryError(f"failed to load {path}: {exc}") from exc


def configure_gemm_capi(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.pearl_capi_abi_version.argtypes = []
    lib.pearl_capi_abi_version.restype = ctypes.c_int
    lib.pearl_capi_build_profile.argtypes = []
    lib.pearl_capi_build_profile.restype = ctypes.c_char_p
    lib.pearl_capi_supports_sm.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.pearl_capi_supports_sm.restype = ctypes.c_int
    lib.pearl_capi_get_host_signal_sync_size.argtypes = []
    lib.pearl_capi_get_host_signal_sync_size.restype = ctypes.c_int
    lib.pearl_capi_get_host_signal_header_size.argtypes = []
    lib.pearl_capi_get_host_signal_header_size.restype = ctypes.c_int

    if has_symbol(lib, "pearl_capi_noisy_gemm_useful"):
        lib.pearl_capi_noisy_gemm_useful.argtypes = [
            ctypes.POINTER(PearlCapiNoisyGemmParams),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_noisy_gemm_useful.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_create"):
        lib.pearl_capi_useful_op_create.argtypes = [
            ctypes.POINTER(PearlCapiUsefulOpDesc),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_useful_op_create.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_update_job"):
        lib.pearl_capi_useful_op_update_job.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpJobState),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_useful_op_update_job.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_launch"):
        lib.pearl_capi_useful_op_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpLaunch),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_useful_op_launch.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_poll"):
        lib.pearl_capi_useful_op_poll.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpSignal),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.pearl_capi_useful_op_poll.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_b_leaf_cvs"):
        lib.pearl_capi_useful_op_copy_b_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_b_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_b_leaf_cvs_snapshot"):
        lib.pearl_capi_useful_op_copy_b_leaf_cvs_snapshot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_b_leaf_cvs_snapshot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_b_leaf_cvs_snapshot_by_slot"):
        lib.pearl_capi_useful_op_copy_b_leaf_cvs_snapshot_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_b_leaf_cvs_snapshot_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_a_snapshot"):
        lib.pearl_capi_useful_op_copy_a_snapshot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_a_snapshot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_a_snapshot_by_slot"):
        lib.pearl_capi_useful_op_copy_a_snapshot_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_a_snapshot_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_a_leaf_cvs"):
        lib.pearl_capi_useful_op_copy_a_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_a_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_copy_a_leaf_cvs_by_slot"):
        lib.pearl_capi_useful_op_copy_a_leaf_cvs_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_useful_op_copy_a_leaf_cvs_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_memory_stats"):
        lib.pearl_capi_useful_op_memory_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpMemoryStats),
        ]
        lib.pearl_capi_useful_op_memory_stats.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_op_destroy"):
        lib.pearl_capi_useful_op_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pearl_capi_useful_op_destroy.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_create"):
        lib.pearl_capi_moe_useful_op_create.argtypes = [
            ctypes.POINTER(PearlCapiMoeUsefulOpDesc),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_moe_useful_op_create.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_update_job"):
        lib.pearl_capi_moe_useful_op_update_job.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpJobState),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_moe_useful_op_update_job.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_launch"):
        lib.pearl_capi_moe_useful_op_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiMoeUsefulOpLaunch),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_moe_useful_op_launch.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_poll"):
        lib.pearl_capi_moe_useful_op_poll.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiMoeUsefulOpSignal),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.pearl_capi_moe_useful_op_poll.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_snapshot"):
        lib.pearl_capi_moe_useful_op_copy_snapshot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_snapshot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_snapshot_by_slot"):
        lib.pearl_capi_moe_useful_op_copy_snapshot_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_snapshot_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_b_leaf_cvs"):
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot"):
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot_by_slot"):
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_a_leaf_cvs"):
        lib.pearl_capi_moe_useful_op_copy_a_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_a_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_copy_a_leaf_cvs_by_slot"):
        lib.pearl_capi_moe_useful_op_copy_a_leaf_cvs_by_slot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_uint64,
        ]
        lib.pearl_capi_moe_useful_op_copy_a_leaf_cvs_by_slot.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_memory_stats"):
        lib.pearl_capi_moe_useful_op_memory_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulOpMemoryStats),
        ]
        lib.pearl_capi_moe_useful_op_memory_stats.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_useful_op_destroy"):
        lib.pearl_capi_moe_useful_op_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pearl_capi_moe_useful_op_destroy.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_tensor_hash"):
        lib.pearl_capi_tensor_hash.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_tensor_hash.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_tensor_hash_leaf_cvs"):
        lib.pearl_capi_tensor_hash_leaf_cvs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_tensor_hash_leaf_cvs.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_commitment_hash_from_merkle_roots"):
        lib.pearl_capi_commitment_hash_from_merkle_roots.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_commitment_hash_from_merkle_roots.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_commitment_hash_from_merkle_roots_moe"):
        lib.pearl_capi_commitment_hash_from_merkle_roots_moe.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_commitment_hash_from_merkle_roots_moe.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_moe_routing_offsets_hash"):
        lib.pearl_capi_moe_routing_offsets_hash.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_moe_routing_offsets_hash.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_noise_gen"):
        lib.pearl_capi_noise_gen.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.pearl_capi_noise_gen.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_noise_B"):
        lib.pearl_capi_noise_B.argtypes = [
            ctypes.POINTER(PearlCapiNoiseBParams),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_noise_B.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_b_cache_create"):
        lib.pearl_capi_useful_b_cache_create.argtypes = [
            ctypes.c_int32,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_useful_b_cache_create.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_b_cache_destroy"):
        lib.pearl_capi_useful_b_cache_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pearl_capi_useful_b_cache_destroy.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_useful_b_cache_stats"):
        lib.pearl_capi_useful_b_cache_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PearlCapiUsefulBCacheStats),
        ]
        lib.pearl_capi_useful_b_cache_stats.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_workspace_alloc"):
        lib.pearl_capi_workspace_alloc.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
        ]
        lib.pearl_capi_workspace_alloc.restype = ctypes.c_int
    if has_symbol(lib, "pearl_capi_workspace_free"):
        lib.pearl_capi_workspace_free.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pearl_capi_workspace_free.restype = ctypes.c_int
    return lib


def has_symbol(lib: ctypes.CDLL, name: str) -> bool:
    try:
        getattr(lib, name)
    except AttributeError:
        return False
    return True


def load_gemm_capi(path: Path | None = None, gpu: GpuInfo | None = None) -> ctypes.CDLL:
    return configure_gemm_capi(_load_cdll(path or find_gemm_library(gpu)))


@lru_cache(maxsize=1)
def load_default_gemm_capi() -> tuple[NativeLibraryInfo, ctypes.CDLL]:
    info = inspect_gemm_library()
    if info.abi_version < MIN_USEFUL_CAPI_ABI:
        raise NativeLibraryError(
            f"{info.path} reports ABI {info.abi_version}; useful vLLM requires ABI {MIN_USEFUL_CAPI_ABI}"
        )
    if info.host_signal_header_size != EXPECTED_HOST_SIGNAL_HEADER_SIZE:
        raise NativeLibraryError(
            f"{info.path} reports host signal header size {info.host_signal_header_size}; "
            f"useful vLLM requires {EXPECTED_HOST_SIGNAL_HEADER_SIZE}"
        )
    return info, load_gemm_capi(info.path, info.gpu)


def inspect_gemm_library(path: Path | None = None, gpu: GpuInfo | None = None) -> NativeLibraryInfo:
    gpu = gpu or current_gpu()
    path = path or find_gemm_library(gpu)
    lib = load_gemm_capi(path)

    profile_bytes = lib.pearl_capi_build_profile()
    if not profile_bytes:
        raise NativeLibraryError(f"{path} returned an empty build profile")

    return NativeLibraryInfo(
        path=path,
        abi_version=int(lib.pearl_capi_abi_version()),
        build_profile=profile_bytes.decode("utf-8"),
        host_signal_header_size=int(lib.pearl_capi_get_host_signal_header_size()),
        supports_current_sm=bool(lib.pearl_capi_supports_sm(gpu.major, gpu.minor)),
        has_useful_gemm=has_symbol(lib, "pearl_capi_noisy_gemm_useful"),
        has_useful_op=all(
            has_symbol(lib, name)
            for name in (
                "pearl_capi_useful_op_create",
                "pearl_capi_useful_op_update_job",
                "pearl_capi_useful_op_launch",
                "pearl_capi_useful_op_poll",
                "pearl_capi_useful_op_copy_a_snapshot",
                "pearl_capi_useful_op_copy_a_leaf_cvs",
                "pearl_capi_useful_op_copy_b_leaf_cvs",
                "pearl_capi_useful_op_copy_b_leaf_cvs_snapshot",
                "pearl_capi_useful_op_destroy",
            )
        ),
        has_moe_useful_op=all(
            has_symbol(lib, name)
            for name in (
                "pearl_capi_moe_useful_op_create",
                "pearl_capi_moe_useful_op_update_job",
                "pearl_capi_moe_useful_op_launch",
                "pearl_capi_moe_useful_op_poll",
                "pearl_capi_moe_useful_op_copy_snapshot",
                "pearl_capi_moe_useful_op_copy_a_leaf_cvs",
                "pearl_capi_moe_useful_op_copy_b_leaf_cvs",
                "pearl_capi_moe_useful_op_copy_b_leaf_cvs_snapshot",
                "pearl_capi_moe_useful_op_memory_stats",
                "pearl_capi_moe_useful_op_destroy",
            )
        ),
        has_tensor_hash=has_symbol(lib, "pearl_capi_tensor_hash")
        and has_symbol(lib, "pearl_capi_tensor_hash_leaf_cvs"),
        has_commitment_hash=has_symbol(lib, "pearl_capi_commitment_hash_from_merkle_roots"),
        has_useful_b_hash_cache=has_symbol(lib, "pearl_capi_useful_b_cache_create")
        and has_symbol(lib, "pearl_capi_useful_b_cache_stats"),
        gpu=gpu,
    )


def main() -> int:
    try:
        info = inspect_gemm_library()
    except NativeLibraryError as exc:
        print(f"FAIL: {exc}")
        return 1

    print(f"gpu={info.gpu.name} {info.gpu.sm} memory={info.gpu.memory_total_mib} MiB")
    print(f"library={info.path}")
    print(f"abi_version={info.abi_version}")
    print(f"build_profile={info.build_profile}")
    print(f"host_signal_header_size={info.host_signal_header_size}")
    print(f"supports_current_sm={info.supports_current_sm}")
    print(f"has_useful_gemm={info.has_useful_gemm}")
    print(f"has_useful_op={info.has_useful_op}")
    print(f"has_moe_useful_op={info.has_moe_useful_op}")
    print(f"has_tensor_hash={info.has_tensor_hash}")
    print(f"has_commitment_hash={info.has_commitment_hash}")
    print(f"has_useful_b_hash_cache={info.has_useful_b_hash_cache}")
    if not info.supports_current_sm:
        print("FAIL: selected library does not support the current GPU SM")
        return 2
    if info.abi_version < MIN_USEFUL_CAPI_ABI:
        print(f"FAIL: selected library ABI is too old; need >= {MIN_USEFUL_CAPI_ABI}")
        return 6
    if info.host_signal_header_size != EXPECTED_HOST_SIGNAL_HEADER_SIZE:
        print(
            "FAIL: selected library host signal header size is incompatible; "
            f"got {info.host_signal_header_size}, need {EXPECTED_HOST_SIGNAL_HEADER_SIZE}"
        )
        return 8
    if not info.has_useful_gemm:
        print("FAIL: selected library does not export pearl_capi_noisy_gemm_useful")
        return 3
    if not info.has_tensor_hash:
        print("FAIL: selected library does not export native tensor hash symbols")
        return 4
    if not info.has_commitment_hash:
        print("FAIL: selected library does not export native commitment hash symbol")
        return 5
    if not info.has_useful_b_hash_cache:
        print("FAIL: selected library does not export useful BHash cache symbols")
        return 7
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import os
import ctypes
import struct
from types import SimpleNamespace

import numpy as np
import pytest

import akoya_vllm_miner.native.useful_capi as useful_capi
from akoya_vllm_miner.consensus.adapter import AdapterContext, AdapterSpec
from akoya_vllm_miner.native.host_signal import HOST_SIGNAL_HEADER_SIZE, OFF_TARGET, extract_triggered_tile
from akoya_vllm_miner.native.useful_capi import (
    UsefulCapiSlotPool,
    UsefulGraphOpSlot,
    _acquire_graph_op_slot,
    _generate_a_noise,
    _GRAPH_OP_POOL,
    _GRAPH_OP_POOL_LOCK,
    _graph_op_cache_mode,
    _graph_job_state_key,
    _graph_job_slot_key_from_state,
    _graph_op_signal_ring_size,
    _noise_tensor_ptr,
    _useful_graph_op_enabled,
    estimate_useful_op_explicit_device_bytes,
    get_useful_graph_op_registry_stats,
    useful_gemm_adapted,
    validate_useful_shape,
)


class _FakeTensor:
    def __init__(
        self,
        ptr: int,
        *,
        shape: tuple[int, ...] = (),
        device: object = "cuda:0",
        dtype: object = "int8",
        pin_memory: bool = False,
    ) -> None:
        self._ptr = ptr
        self.shape = shape
        self.device = device
        self.dtype = dtype
        self.pin_memory = pin_memory

    def data_ptr(self) -> int:
        return self._ptr


class _FakeLib:
    def __init__(self) -> None:
        self.calls = []

    def pearl_capi_noise_gen(self, *args):
        self.calls.append(args)
        return 0


class _FakeSlotLib:
    def pearl_capi_get_host_signal_sync_size(self):
        return 8

    def pearl_capi_get_host_signal_header_size(self):
        return HOST_SIGNAL_HEADER_SIZE


class _FakeUsefulOpLib:
    def __init__(self, create_rc: int = 0) -> None:
        self.created = []
        self.updated = []
        self.launched = []
        self.polled = 0
        self.destroyed = 0
        self.create_rc = create_rc
        self.signals_to_poll: list[bytes | tuple[bytes, tuple[int, ...]] | tuple[int, bytes, tuple[int, ...]]] = []

    def pearl_capi_useful_op_create(self, desc, out_handle, stream):
        self.created.append(
            (
                desc._obj.m,
                desc._obj.n,
                desc._obj.k,
                desc._obj.cache_mode,
                desc._obj.signal_ring_size,
                stream,
            )
        )
        if self.create_rc != 0:
            return self.create_rc
        out_handle._obj.value = 0xCAFE
        return 0

    def pearl_capi_useful_op_update_job(self, handle, job, stream):
        target_ptr = job._obj.target_words
        target_words = tuple(
            int(value)
            for value in ctypes.cast(target_ptr, ctypes.POINTER(ctypes.c_uint32 * 8)).contents
        )
        config_ptr = job._obj.config_bytes
        config_size = int(job._obj.config_size)
        config_bytes = bytes(
            ctypes.cast(config_ptr, ctypes.POINTER(ctypes.c_uint8 * 64)).contents[:config_size]
        )
        self.updated.append((handle.value, target_words, config_bytes, int(job._obj.audit_k), stream))
        return 0

    def pearl_capi_useful_op_launch(self, handle, launch, stream):
        self.launched.append(
            (
                handle.value,
                int(launch._obj.sequence),
                int(launch._obj.a_hash_m),
                int(launch._obj.C),
                int(launch._obj.output_m),
                int(launch._obj.output_row_offset),
                int(launch._obj.output_dtype),
                int(launch._obj.active_m),
                int(launch._obj.active_n),
                int(launch._obj.active_k),
                stream,
            )
        )
        return 0

    def pearl_capi_useful_op_poll(self, handle, out_signals, max_signals, out_count):
        self.polled += 1
        count = min(int(max_signals), len(self.signals_to_poll))
        for index in range(count):
            item = self.signals_to_poll.pop(0)
            sequence = 0
            if isinstance(item, tuple) and len(item) == 3:
                sequence, header, target_words = item
            elif isinstance(item, tuple):
                header, target_words = item
            else:
                header = item
                target_words = ()
            out_signals[index].sequence = int(sequence)
            out_signals[index].host_signal_header_size = len(header)
            for word_index, word in enumerate(target_words[:8]):
                out_signals[index].target_words[word_index] = int(word) & 0xFFFFFFFF
            for byte_index, value in enumerate(header[:HOST_SIGNAL_HEADER_SIZE]):
                out_signals[index].host_signal_header[byte_index] = value
        out_count._obj.value = count
        return 0

    def pearl_capi_useful_op_memory_stats(self, handle, out_stats):
        stats = out_stats._obj
        stats.m = 128
        stats.n = 256
        stats.k = 2048
        stats.r = 64
        stats.cache_mode = 1
        stats.signal_ring_size = 4
        stats.job_state_bytes = 160
        stats.signal_device_bytes = 64
        stats.signal_host_bytes = 2560
        stats.noise_factor_bytes = 1024
        stats.noised_matrix_bytes = 2048
        stats.hash_bytes = 128
        stats.leaf_cv_bytes = 8192
        stats.roots_bytes = 64
        stats.accumulator_bytes = 128 * 256 * 4
        stats.workspace_bytes = 4096
        stats.b_cache_bytes = 8192
        stats.explicit_device_bytes = 11680 + 128 * 256 * 4
        stats.total_device_bytes = 23968 + 128 * 256 * 4
        stats.total_host_bytes = 2560
        stats.completed_launches = 11
        stats.hit_signals = 2
        stats.no_hit_signals = 8
        stats.overwritten_signals = 1
        return 0

    def pearl_capi_useful_op_destroy(self, handle, stream):
        self.destroyed += 1
        return 0


class _FakeTorchForSlots:
    int8 = "int8"
    int32 = "int32"
    float16 = "float16"
    float32 = "float32"
    uint8 = "uint8"

    def __init__(self) -> None:
        self._next_ptr = 0x100000

    def empty(self, shape, *, device, dtype, pin_memory=False):
        self._next_ptr += 0x1000
        return _FakeTensor(
            self._next_ptr,
            shape=tuple(shape),
            device=device,
            dtype=dtype,
            pin_memory=pin_memory,
        )


def test_useful_graph_op_env_defaults_and_validation(monkeypatch):
    monkeypatch.delenv("AKOYA_VLLM_USEFUL_OP", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE", raising=False)
    assert _useful_graph_op_enabled() is True
    assert _graph_op_cache_mode() == 0
    assert _graph_op_signal_ring_size() == 4096

    monkeypatch.setenv("AKOYA_VLLM_USEFUL_OP", "0")
    monkeypatch.setenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "none")
    monkeypatch.setenv("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE", "64")
    assert _useful_graph_op_enabled() is False
    assert _graph_op_cache_mode() == 0
    assert _graph_op_signal_ring_size() == 64

    monkeypatch.setenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "materialized")
    assert _graph_op_cache_mode() == 2

    monkeypatch.setenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "bad")
    with pytest.raises(ValueError, match="none\\|factors\\|materialized"):
        _graph_op_cache_mode()
    monkeypatch.setenv("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE", "3")
    with pytest.raises(ValueError, match=">= 4"):
        _graph_op_signal_ring_size()


def test_useful_graph_op_create_error_includes_shape_details():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib(create_rc=-30)

    with pytest.raises(RuntimeError) as exc:
        UsefulGraphOpSlot(
            torch=fake_torch,
            lib=lib,
            info=SimpleNamespace(path="fake.so"),
            key=("cuda:0", 512, 11264, 2048, 64),
            m=512,
            n=11264,
            k=2048,
            r=64,
            device_id=0,
            device="cuda:0",
            cache_mode=1,
            stream=123,
        )

    message = str(exc.value)
    assert "pearl_capi_useful_op_create returned -30" in message
    assert "m=512 n=11264 k=2048 r=64" in message
    assert "cache_mode=1" in message


def test_useful_graph_op_poll_patches_target_words_from_native_signal():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("thread", "cuda:0", 0, 512, 2560, 2048, 64, 0),
        m=512,
        n=2560,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=0,
        stream=123,
    )
    header = bytearray(HOST_SIGNAL_HEADER_SIZE)
    struct.pack_into("<i", header, 0, 1)
    struct.pack_into("<I", header, 40, 2)
    struct.pack_into("<I", header, 44, 3)
    struct.pack_into("<H", header, 64, 2)
    header[66] = 1
    header[67] = 7
    header[322] = 4
    header[323] = 9
    struct.pack_into("<i", header, 592, 128)
    struct.pack_into("<i", header, 596, 256)
    for i in range(8):
        struct.pack_into("<I", header, OFF_TARGET + i * 4, 0xBAD00000 + i)
    target_words = (0, 1, 2, 3, 4, 5, 6, 7)
    lib.signals_to_poll.append((bytes(header), target_words))

    patched = slot.poll_signal_header()
    tile = extract_triggered_tile(patched)

    assert tile is not None
    assert tile.target_words == target_words
    assert tile.row_indices == (257, 263)
    assert tile.col_indices == (772, 777)


def test_useful_graph_op_poll_routes_headers_by_native_sequence():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("thread", "cuda:0", 0, 512, 2560, 2048, 64, 0),
        m=512,
        n=2560,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=0,
        stream=123,
    )

    def header_for(row: int, col: int) -> bytes:
        header = bytearray(HOST_SIGNAL_HEADER_SIZE)
        struct.pack_into("<i", header, 0, 1)
        struct.pack_into("<I", header, 40, row)
        struct.pack_into("<I", header, 44, col)
        struct.pack_into("<H", header, 64, 2)
        header[66] = 1
        header[67] = 7
        header[322] = 4
        header[323] = 9
        struct.pack_into("<i", header, 592, 128)
        struct.pack_into("<i", header, 596, 256)
        return bytes(header)

    first_target = (10, 11, 12, 13, 14, 15, 16, 17)
    second_target = (20, 21, 22, 23, 24, 25, 26, 27)
    lib.signals_to_poll.append((101, header_for(1, 2), first_target))
    lib.signals_to_poll.append((202, header_for(3, 4), second_target))

    second = extract_triggered_tile(slot.poll_signal_header(202))
    first = extract_triggered_tile(slot.poll_signal_header(101))

    assert second is not None
    assert second.tile_row == 3
    assert second.tile_col == 4
    assert second.target_words == second_target
    assert first is not None
    assert first.tile_row == 1
    assert first.tile_col == 2
    assert first.target_words == first_target
    assert lib.polled == 1


def test_useful_graph_op_slot_updates_job_only_when_state_changes():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("cuda:0", 128, 256, 2048, 64),
        m=128,
        n=256,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=1,
        stream=None,
    )

    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(1,) + (0,) * 7,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    first_state_buffers = dict(slot._job_state_buffers)
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    assert len(lib.created) == 1
    assert len(lib.updated) == 3
    assert lib.updated[0][1] == (0,) * 8
    assert lib.updated[1][1] == (1,) + (0,) * 7
    assert lib.updated[2][1] == (0,) * 8
    assert len(slot._job_state_buffers) == 2
    assert slot._job_state_buffers == first_state_buffers


def test_useful_graph_op_slot_defers_job_state_change_during_capture(monkeypatch):
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("cuda:0", 128, 256, 2048, 64),
        m=128,
        n=256,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=1,
        stream=None,
    )
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    monkeypatch.setattr(useful_capi, "_is_current_stream_capturing", lambda torch: True)
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    slot.update_job(
        job_key=b"\x01" * 32,
        target_words=(1,) + (0,) * 7,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    assert len(lib.updated) == 1
    assert lib.updated[0][1] == (0,) * 8


def test_useful_graph_op_slot_launch_writes_to_caller_owned_output_buffer():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("cuda:0", 128, 256, 2048, 64),
        m=128,
        n=256,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=1,
        stream=None,
    )
    a = _FakeTensor(0xA000, shape=(128, 2048), device="cuda:0", dtype="int8")
    b_t = _FakeTensor(0xB000, shape=(256, 2048), device="cuda:0", dtype="int8")
    scale_a = _FakeTensor(0xC000, shape=(128,), device="cuda:0", dtype="float16")
    scale_b = _FakeTensor(0xD000, shape=(256,), device="cuda:0", dtype="float16")
    first_out = fake_torch.empty((128, 256), device="cuda:0", dtype=fake_torch.float32)
    second_out = fake_torch.empty((96, 256), device="cuda:0", dtype=fake_torch.float32)

    first = slot.launch(
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        output=first_out,
        a_hash_m=128,
        output_m=128,
        output_row_offset=0,
        out_dtype=fake_torch.float32,
        sequence=1,
    )
    second = slot.launch(
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        output=second_out,
        a_hash_m=128,
        output_m=96,
        output_row_offset=1,
        out_dtype=fake_torch.float32,
        sequence=2,
    )

    assert first is first_out
    assert second is second_out
    assert tuple(first.shape) == (128, 256)
    assert tuple(second.shape) == (96, 256)
    assert [call[1] for call in lib.launched] == [1, 2]
    assert [call[3] for call in lib.launched] == [first_out.data_ptr(), second_out.data_ptr()]
    assert [call[4] for call in lib.launched] == [128, 96]
    assert [call[5] for call in lib.launched] == [0, 1]
    assert [call[7:10] for call in lib.launched] == [(128, 256, 2048), (128, 256, 2048)]
    assert slot.poll_signal_header() == b""


def test_useful_graph_op_slot_drains_multiple_polled_signals(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_USEFUL_SIGNAL_RING_SIZE", "8")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("cuda:0", 128, 256, 2048, 64),
        m=128,
        n=256,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=1,
        stream=None,
    )
    first = b"a" * HOST_SIGNAL_HEADER_SIZE
    second = b"b" * HOST_SIGNAL_HEADER_SIZE
    lib.signals_to_poll = [
        (first, (0x61616161,) * 8),
        (second, (0x62626262,) * 8),
    ]

    assert lib.created[0][4] == 8
    assert slot.poll_signal_header() == first
    assert slot.poll_signal_header() == second
    assert slot.poll_signal_header() == b""
    assert lib.polled == 2


def test_useful_graph_op_slot_key_ignores_output_shape_and_dtype():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a = _FakeTensor(0xA000, shape=(128, 2048), device=device, dtype="int8")

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=256,
            k=2048,
            r=64,
            stream=None,
            output_m=128,
            output_row_offset=0,
            out_dtype=fake_torch.float32,
        )
        first.state = "persistent_poll"
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=256,
            k=2048,
            r=64,
            stream=None,
            output_m=96,
            output_row_offset=1,
            out_dtype=fake_torch.float16,
        )

        assert second is first
        assert len(lib.created) == 1
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_slot_reuses_capacity_arena_for_smaller_active_shape(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_M", "256")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_N", "11264")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_K", "5632")
    monkeypatch.setenv("AKOYA_VLLM_NATIVE_B_CACHE_MODE", "none")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a_small = _FakeTensor(0xA000, shape=(128, 2048), device=device, dtype="int8")
    a_wide = _FakeTensor(0xABC0, shape=(128, 5632), device=device, dtype="int8")

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a_small,
            m=128,
            n=2560,
            k=2048,
            r=64,
            stream=None,
        )
        first.state = "persistent_poll"
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a_wide,
            m=128,
            n=11264,
            k=5632,
            r=64,
            stream=None,
        )

        assert second is first
        assert lib.created == [(256, 11264, 5632, 0, 4096, None)]
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_slot_reuses_capacity_arena_across_target_only_change(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_M", "256")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_N", "2560")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_K", "2048")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a = _FakeTensor(0xA000, shape=(128, 2048), device=device, dtype="int8")
    first_state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    second_state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(1,) + (0,) * 7,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=2560,
            k=2048,
            r=64,
            stream=None,
            job_state_key=first_state,
        )
        first.state = "persistent_poll"
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=2560,
            k=2048,
            r=64,
            stream=None,
            job_state_key=second_state,
        )

        assert second is first
        assert len(lib.created) == 1
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_slot_separates_capacity_arena_across_pool_seed_change(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_M", "256")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_N", "2560")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_K", "2048")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a = _FakeTensor(0xA000, shape=(128, 2048), device=device, dtype="int8")
    first_state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    second_state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x03" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    assert _graph_job_slot_key_from_state(first_state) != _graph_job_slot_key_from_state(second_state)

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=2560,
            k=2048,
            r=64,
            stream=None,
            job_state_key=first_state,
        )
        first.state = "persistent_poll"
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=128,
            n=2560,
            k=2048,
            r=64,
            stream=None,
            job_state_key=second_state,
        )

        assert second is not first
        assert len(lib.created) == 2
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_slot_clones_covering_arena_for_new_job_state(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_M", "640")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_N", "28672")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_K", "4096")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a = _FakeTensor(0xA000, shape=(512, 4096), device=device, dtype="int8")
    first_state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    second_state = _graph_job_state_key(
        job_key=b"\x03" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x04" * 32,
        config_bytes=b"config",
        audit_k=1,
    )

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=512,
            n=28672,
            k=4096,
            r=64,
            stream=None,
            job_state_key=first_state,
        )
        first.release()
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=512,
            n=28672,
            k=4096,
            r=64,
            stream=None,
            job_state_key=second_state,
        )

        assert second is not first
        assert second.m == first.m == 640
        assert len(lib.created) == 2
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_capture_reuses_prewarmed_arena_from_different_stream(monkeypatch):
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_M", "1024")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_N", "28672")
    monkeypatch.setenv("AKOYA_VLLM_GRAPH_ARENA_K", "4096")
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    device = SimpleNamespace(index=0)
    a = _FakeTensor(0xA000, shape=(512, 4096), device=device, dtype="int8")
    state = _graph_job_state_key(
        job_key=b"\x01" * 32,
        target_words=(0,) * 8,
        pool_seed=b"\x02" * 32,
        config_bytes=b"config",
        audit_k=1,
    )
    prewarm_stream = ctypes.c_void_p(0)
    capture_stream = ctypes.c_void_p(0xCAFE)

    with _GRAPH_OP_POOL_LOCK:
        _GRAPH_OP_POOL.clear()
    try:
        first = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=1024,
            n=28672,
            k=4096,
            r=64,
            stream=prewarm_stream,
            job_state_key=state,
        )
        first.release()
        monkeypatch.setattr(useful_capi, "_is_current_stream_capturing", lambda torch: True)
        second = _acquire_graph_op_slot(
            fake_torch,
            lib,
            SimpleNamespace(path="fake.so"),
            a=a,
            m=640,
            n=28672,
            k=4096,
            r=64,
            stream=capture_stream,
            job_state_key=state,
        )

        assert second is first
        assert second.stream is capture_stream
        assert len(lib.created) == 1
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()


def test_useful_graph_op_memory_estimator_includes_dominant_buffers():
    stats = estimate_useful_op_explicit_device_bytes(m=128, n=256, k=2048, r=64)

    assert stats["c_i32_bytes"] == 128 * 256 * 4
    assert stats["accumulator_bytes"] == 128 * 256 * 4
    assert stats["noised_matrix_bytes"] == (128 * 2048) + (256 * 2048)
    assert stats["explicit_python_device_bytes"] == 0
    assert stats["explicit_total_device_bytes"] > stats["c_i32_bytes"]


def test_useful_graph_op_memory_stats_uses_native_when_available():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    slot = UsefulGraphOpSlot(
        torch=fake_torch,
        lib=lib,
        info=SimpleNamespace(path="fake.so"),
        key=("cuda:0", 128, 256, 2048, 64),
        m=128,
        n=256,
        k=2048,
        r=64,
        device_id=0,
        device="cuda:0",
        cache_mode=1,
        stream=None,
    )

    stats = slot.memory_stats()

    assert stats["native_stats_available"] == 1
    assert stats["workspace_bytes"] == 4096
    assert stats["b_cache_bytes"] == 8192
    assert stats["accumulator_bytes"] == 128 * 256 * 4
    assert stats["native_total_device_bytes"] == 23968 + 128 * 256 * 4
    assert stats["total_device_bytes"] == 23968 + 128 * 256 * 4
    assert stats["completed_launches"] == 11
    assert stats["hit_signals"] == 2
    assert stats["no_hit_signals"] == 8
    assert stats["overwritten_signals"] == 1


def test_useful_graph_op_registry_stats_groups_slots_by_shape():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeUsefulOpLib()
    with _GRAPH_OP_POOL_LOCK:
        previous = dict(_GRAPH_OP_POOL)
        _GRAPH_OP_POOL.clear()
    try:
        first = UsefulGraphOpSlot(
            torch=fake_torch,
            lib=lib,
            info=SimpleNamespace(path="fake.so"),
            key=("thread", "cuda:0", 1, 128, 256, 2048, 64, 1),
            m=128,
            n=256,
            k=2048,
            r=64,
            device_id=0,
            device="cuda:0",
            cache_mode=1,
            stream=None,
        )
        second = UsefulGraphOpSlot(
            torch=fake_torch,
            lib=lib,
            info=SimpleNamespace(path="fake.so"),
            key=("thread", "cuda:0", 2, 128, 256, 2048, 64, 1),
            m=128,
            n=256,
            k=2048,
            r=64,
            device_id=0,
            device="cuda:0",
            cache_mode=1,
            stream=None,
        )
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL[first.key] = [first]
            _GRAPH_OP_POOL[second.key] = [second]

        stats = get_useful_graph_op_registry_stats()

        assert stats["slot_count"] == 2
        assert stats["shape_count"] == 1
        assert stats["completed_launches"] == 22
        assert stats["hit_signals"] == 4
        assert stats["no_hit_signals"] == 16
        assert stats["overwritten_signals"] == 2
        shape = stats["shapes"]["128x256x2048r64"]
        assert shape["count"] == 2
        assert shape["native_reported_device_bytes"] == 2 * (23968 + 128 * 256 * 4)
        assert shape["completed_launches"] == 22
        assert shape["hit_signals"] == 4
        assert shape["no_hit_signals"] == 16
        assert shape["overwritten_signals"] == 2
    finally:
        with _GRAPH_OP_POOL_LOCK:
            _GRAPH_OP_POOL.clear()
            _GRAPH_OP_POOL.update(previous)


def _fake_a_tensor(ptr: int = 0xABC000):
    return _FakeTensor(ptr, shape=(128, 2048), device="cuda:0", dtype="int8")


def test_useful_capi_slot_pool_does_not_reuse_in_flight_slot():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeSlotLib()
    pool = UsefulCapiSlotPool(max_slots_per_device=2, overflow_enabled=False)
    a = _fake_a_tensor()

    first = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)
    second = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    assert first is not second
    assert first.state == "in_use"
    assert second.state == "in_use"

    first.release()
    third = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    assert third is first
    assert third.state == "in_use"


def test_useful_capi_slot_pool_pending_slot_is_not_reused_until_release():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeSlotLib()
    pool = UsefulCapiSlotPool(max_slots_per_device=2, overflow_enabled=False)
    a = _fake_a_tensor()

    first = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)
    first.mark_pending()
    second = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    assert second is not first
    assert first.state == "pending_poll"

    first.release()
    third = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    assert third is first


def test_useful_capi_slot_pool_allocates_overflow_when_capacity_is_full():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeSlotLib()
    pool = UsefulCapiSlotPool(max_slots_per_device=1, overflow_enabled=True)
    a = _fake_a_tensor()

    pooled = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)
    overflow = pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    assert pooled.overflow is False
    assert overflow.overflow is True
    assert overflow.state == "in_use"

    overflow.release()
    pooled.release()

    assert overflow.state == "released"
    assert pooled.state == "available"


def test_useful_capi_slot_pool_raises_when_exhausted_and_overflow_disabled():
    fake_torch = _FakeTorchForSlots()
    lib = _FakeSlotLib()
    pool = UsefulCapiSlotPool(max_slots_per_device=1, overflow_enabled=False)
    a = _fake_a_tensor()

    pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)

    with pytest.raises(RuntimeError, match="useful_slot_exhausted"):
        pool.acquire(fake_torch, lib, a=a, m=128, n=2048, k=2048, r=64, stream=None)


def test_validate_useful_shape_accepts_ampere_release_shape():
    validate_useful_shape(1024, 1024, 1024, 64)
    validate_useful_shape(1536, 4096, 4096, 64)
    validate_useful_shape(2, 16, 2048, 64)
    validate_useful_shape(1000, 1024, 1024, 64)
    validate_useful_shape(1024, 1000, 1024, 64)


@pytest.mark.parametrize(
    ("m", "n", "k", "r", "message"),
    [
        (0, 1024, 1024, 64, "0 < m,n"),
        ((1 << 24) + 1, 1024, 1024, 64, "2\\^24"),
        (1024, 1024, 1000, 64, "k%64=0"),
        (1024, 1024, 1024, 128, "16r"),
        (1024, 1024, 2048, 16, "rank"),
    ],
)
def test_validate_useful_shape_rejects_unsupported_shapes(m, n, k, r, message):
    with pytest.raises(ValueError, match=message):
        validate_useful_shape(m, n, k, r)


def test_generate_a_noise_uses_live_pow_key_and_a_side_buffers():
    lib = _FakeLib()
    buffers = SimpleNamespace(
        eal=_FakeTensor(0x1000),
        eal_f16=_FakeTensor(0x2000),
        ear_r_major=_FakeTensor(0x3000),
        ear_k_major=_FakeTensor(0x4000),
    )
    pow_key = _FakeTensor(0x5000)
    stream = object()

    _generate_a_noise(
        lib,
        buffers,  # type: ignore[arg-type]
        r=64,
        m=256,
        n=2560,
        k=2048,
        pow_key_t=pow_key,
        stream=stream,
    )

    assert len(lib.calls) == 1
    args = lib.calls[0]
    assert args[:4] == (64, 256, 2560, 2048)
    assert args[4].value == 0x1000
    assert args[5].value == 0x2000
    assert args[6].value == 0x3000
    assert args[7].value == 0x4000
    assert args[8:12] == (None, None, None, None)
    assert args[12].value == 0x5000
    assert args[13] is None
    assert args[14] is stream


def test_noise_tensor_ptr_prefers_resident_b_noise_state():
    fallback = _FakeTensor(0x1111)
    resident = SimpleNamespace(ebr=_FakeTensor(0x2222))

    assert _noise_tensor_ptr(resident, "ebr", fallback).value == 0x2222
    assert _noise_tensor_ptr(resident, "missing", fallback).value == 0x1111
    assert _noise_tensor_ptr(None, "ebr", fallback).value == 0x1111


def test_native_b_hash_cache_on_off_produce_same_b_hash_and_pow_key(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA B cache mode test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    generator = torch.Generator(device="cpu").manual_seed(20260610)
    a = torch.randint(-63, 64, (128, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (2048, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.tensor(1.0, device="cuda")
    scale_b = torch.tensor(1.0, device="cuda")
    job_key = bytes(range(32))
    job_key_tensor = torch.tensor(list(job_key), device="cuda", dtype=torch.uint8)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(2048, 2048),
        k_indices=(),
        deltas=np.zeros((0, 2048), dtype=np.int8),
    )

    results = {}
    for mode in ("off", "auto"):
        monkeypatch.setenv("AKOYA_VLLM_B_HASH_CACHE", mode)
        hash_b = torch.empty((32,), device="cuda", dtype=torch.uint8)
        b_leaf_cvs = torch.empty((((2048 * 2048 + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8)
        result = useful_gemm_adapted(
            torch=torch,
            a=a,
            b_t=b_t,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=torch.float32,
            adapter_context=adapter.context,
            adapter=adapter,
            b_star_t_override=b_t,
            noise_rank=64,
            pow_target_words=(0xFFFFFFFF,) * 8,
            pow_key_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_job_key_tensor=job_key_tensor,
            native_b_hash_tensor=hash_b,
            native_a_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_a_leaf_cvs_tensor=torch.empty((((128 * 2048 + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
            native_b_leaf_cvs_tensor=b_leaf_cvs,
            native_hash_roots_tensor=torch.empty((((2048 * 2048 + 1023) // (128 * 1024)) * 32,), device="cuda", dtype=torch.uint8),
            native_commit_b_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_a_hash_m=128,
        )
        torch.cuda.current_stream().synchronize()
        results[mode] = (
            hash_b.detach().cpu().numpy().tobytes(),
            result.b_hash_cache_stats["mode"],
            bool(result.native_pow_signal),
            tuple(result.scaled.shape),
        )

    assert results["off"][0] == results["auto"][0]
    assert results["off"][2:] == results["auto"][2:]
    assert results["off"][1] == "off"
    assert results["auto"][1] == "bhash"


def test_useful_capi_cuda_graph_op_output_matches_reference_slice(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA useful-op output test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    monkeypatch.setenv("AKOYA_VLLM_USEFUL_OP", "1")
    generator = torch.Generator(device="cpu").manual_seed(2026061301)
    m, n, k = 128, 256, 2048
    output_offset = 1
    output_m = 32
    a = torch.randint(-63, 64, (m, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (n, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((m,), device="cuda", dtype=torch.float32)
    scale_b = torch.ones((n,), device="cuda", dtype=torch.float32)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(k, n),
        k_indices=(),
        deltas=np.zeros((0, n), dtype=np.int8),
    )

    result = useful_gemm_adapted(
        torch=torch,
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.float32,
        adapter_context=adapter.context,
        adapter=adapter,
        b_star_t_override=b_t,
        noise_rank=64,
        pow_target_words=(0,) * 8,
        native_job_key=bytes(range(32)),
        native_pool_seed=b"\x22" * 32,
        native_config_bytes=b"\x00" * 64,
        native_audit_k=1,
        native_a_hash_m=m,
        native_output_m=output_m,
        native_output_row_offset=output_offset,
    )
    torch.cuda.current_stream().synchronize()

    assert result.output_is_final is True
    assert result.c_i32 is None
    assert tuple(result.scaled.shape) == (output_m, n)

    a_cpu = a.detach().cpu().numpy().astype(np.int32)
    b_cpu = b_t.detach().cpu().numpy().astype(np.int32)
    actual = result.scaled.detach().cpu().numpy()
    for local_row in (0, output_m - 1):
        source_row = output_offset + local_row
        for col in (0, n // 2, n - 1):
            expected = int(np.dot(a_cpu[source_row], b_cpu[col]))
            assert abs(float(actual[local_row, col]) - expected) <= 64.0


def test_useful_capi_cuda_graph_capture_replays_final_output(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA graph capture test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    monkeypatch.setenv("AKOYA_VLLM_USEFUL_OP", "1")
    monkeypatch.delenv("AKOYA_VLLM_SYNC_NATIVE_SIGNAL", raising=False)
    monkeypatch.delenv("AKOYA_VLLM_DEBUG_VERIFY_NATIVE_HASH", raising=False)

    generator = torch.Generator(device="cpu").manual_seed(2026061302)
    m, n, k = 128, 256, 2048
    a = torch.randint(-63, 64, (m, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (n, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((m,), device="cuda", dtype=torch.float32)
    scale_b = torch.ones((n,), device="cuda", dtype=torch.float32)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(k, n),
        k_indices=(),
        deltas=np.zeros((0, n), dtype=np.int8),
    )

    kwargs = dict(
        torch=torch,
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.float32,
        adapter_context=adapter.context,
        adapter=adapter,
        b_star_t_override=b_t,
        noise_rank=64,
        pow_target_words=(0,) * 8,
        native_job_key=bytes(range(32)),
        native_pool_seed=b"\x33" * 32,
        native_config_bytes=b"\x00" * 64,
        native_audit_k=1,
        native_a_hash_m=m,
        native_output_m=m,
        native_output_row_offset=0,
    )

    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        warmup = useful_gemm_adapted(**kwargs)
    capture_stream.synchronize()
    if warmup.slot is not None:
        warmup.slot.release()

    captured: dict[str, object] = {}
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph, stream=capture_stream):
        captured["result"] = useful_gemm_adapted(**kwargs)
    graph.replay()
    torch.cuda.synchronize()

    result = captured["result"]
    assert result.output_is_final is True
    assert result.c_i32 is None
    assert tuple(result.scaled.shape) == (m, n)

    a_cpu = a.detach().cpu().numpy().astype(np.int32)
    b_cpu = b_t.detach().cpu().numpy().astype(np.int32)
    actual = result.scaled.detach().cpu().numpy()
    for row in (0, m - 1):
        for col in (0, n // 2, n - 1):
            expected = int(np.dot(a_cpu[row], b_cpu[col]))
            assert abs(float(actual[row, col]) - expected) <= 64.0

    if result.slot is not None:
        result.slot.release()


def test_useful_capi_cuda_pending_calls_keep_unique_slot_ownership(monkeypatch):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA slot ownership test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    monkeypatch.setenv("AKOYA_VLLM_B_HASH_CACHE", "auto")
    monkeypatch.delenv("AKOYA_VLLM_DEBUG_SYNC_CUDA", raising=False)
    generator = torch.Generator(device="cpu").manual_seed(202606103)
    m, n, k = 128, 256, 2048
    a = torch.randint(-63, 64, (m, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (n, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((m,), device="cuda")
    scale_b = torch.ones((n,), device="cuda")
    job_key = bytes((index * 13) & 0xFF for index in range(32))
    job_key_tensor = torch.tensor(list(job_key), device="cuda", dtype=torch.uint8)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(k, n),
        k_indices=(),
        deltas=np.zeros((0, n), dtype=np.int8),
    )

    results = []
    try:
        for _ in range(3):
            results.append(
                useful_gemm_adapted(
                    torch=torch,
                    a=a,
                    b_t=b_t,
                    scale_a=scale_a,
                    scale_b=scale_b,
                    out_dtype=torch.float32,
                    adapter_context=adapter.context,
                    adapter=adapter,
                    b_star_t_override=b_t,
                    noise_rank=64,
                    pow_target_words=(0,) * 8,
                    pow_key_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
                    native_job_key_tensor=job_key_tensor,
                    native_b_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
                    native_a_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
                    native_a_leaf_cvs_tensor=torch.empty((((m * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
                    native_b_leaf_cvs_tensor=torch.empty((((n * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
                    native_hash_roots_tensor=torch.empty((((max(m * k, n * k) + (128 * 1024 - 1)) // (128 * 1024)) * 32,), device="cuda", dtype=torch.uint8),
                    native_commit_b_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
                    native_a_hash_m=m,
                )
            )

        slots = [result.slot for result in results]
        assert all(slot is not None for slot in slots)
        assert len({id(slot) for slot in slots}) == len(slots)
        assert all(slot.state == "pending_poll" for slot in slots)

        for result in results:
            result.signal_event.synchronize()
            result.slot.release()

        reused = useful_gemm_adapted(
            torch=torch,
            a=a,
            b_t=b_t,
            scale_a=scale_a,
            scale_b=scale_b,
            out_dtype=torch.float32,
            adapter_context=adapter.context,
            adapter=adapter,
            b_star_t_override=b_t,
            noise_rank=64,
            pow_target_words=(0,) * 8,
            pow_key_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_job_key_tensor=job_key_tensor,
            native_b_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_a_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_a_leaf_cvs_tensor=torch.empty((((m * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
            native_b_leaf_cvs_tensor=torch.empty((((n * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
            native_hash_roots_tensor=torch.empty((((max(m * k, n * k) + (128 * 1024 - 1)) // (128 * 1024)) * 32,), device="cuda", dtype=torch.uint8),
            native_commit_b_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
            native_a_hash_m=m,
        )
        try:
            assert id(reused.slot) in {id(slot) for slot in slots}
        finally:
            reused.signal_event.synchronize()
            reused.slot.release()
    finally:
        for result in results:
            slot = getattr(result, "slot", None)
            if slot is not None:
                try:
                    result.signal_event.synchronize()
                except Exception:
                    pass
                slot.release()


@pytest.mark.parametrize("cache_mode", ("off", "auto"))
def test_useful_capi_returns_denoised_useful_c_from_native_prepare(monkeypatch, cache_mode):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA denoise test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    monkeypatch.setenv("AKOYA_VLLM_B_HASH_CACHE", cache_mode)
    generator = torch.Generator(device="cpu").manual_seed(202606101)
    a = torch.randint(-63, 64, (128, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (256, 2048), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((128,), device="cuda")
    scale_b = torch.ones((256,), device="cuda")
    job_key = bytes((index * 7) & 0xFF for index in range(32))
    job_key_tensor = torch.tensor(list(job_key), device="cuda", dtype=torch.uint8)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(2048, 256),
        k_indices=(),
        deltas=np.zeros((0, 256), dtype=np.int8),
    )

    result = useful_gemm_adapted(
        torch=torch,
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.float32,
        adapter_context=adapter.context,
        adapter=adapter,
        b_star_t_override=b_t,
        noise_rank=64,
        pow_target_words=(0,) * 8,
        pow_key_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_job_key_tensor=job_key_tensor,
        native_b_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_leaf_cvs_tensor=torch.empty((((128 * 2048 + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
        native_b_leaf_cvs_tensor=torch.empty((((256 * 2048 + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
        native_hash_roots_tensor=torch.empty((((256 * 2048 + 1023) // (128 * 1024)) * 32,), device="cuda", dtype=torch.uint8),
        native_commit_b_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_hash_m=128,
    )
    torch.cuda.current_stream().synchronize()

    expected_np = (
        a.detach().cpu().numpy().astype(np.int32)
        @ b_t.detach().cpu().numpy().astype(np.int32).T
    )
    expected = torch.from_numpy(expected_np).to(device="cuda", dtype=torch.int32)
    assert torch.equal(result.c_i32, expected)
    assert torch.equal(result.scaled, expected.to(torch.float32))


@pytest.mark.parametrize(
    ("m", "n", "k"),
    [
        (128, 2048, 2048),
        (128, 2560, 2048),
        (128, 11264, 2048),
        (128, 2048, 5632),
    ],
)
def test_useful_capi_real_tinyllama_shapes_do_not_fault_and_sample_c_matches(monkeypatch, m, n, k):
    if os.getenv("AKOYA_RUN_CUDA_TESTS", "").lower() not in {"1", "true", "yes"}:
        pytest.skip("set AKOYA_RUN_CUDA_TESTS=1 to run native CUDA real-shape test")

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")

    monkeypatch.setenv("AKOYA_VLLM_B_HASH_CACHE", "auto")
    generator = torch.Generator(device="cpu").manual_seed(202606102 + n + k)
    a = torch.randint(-63, 64, (m, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    b_t = torch.randint(-63, 64, (n, k), generator=generator, dtype=torch.int16).to(
        device="cuda",
        dtype=torch.int8,
    )
    scale_a = torch.ones((m,), device="cuda")
    scale_b = torch.ones((n,), device="cuda")
    job_key = bytes((index * 11) & 0xFF for index in range(32))
    job_key_tensor = torch.tensor(list(job_key), device="cuda", dtype=torch.uint8)
    adapter = AdapterSpec(
        context=AdapterContext(
            pool_id="pool",
            job_id="job",
            model_id="model",
            layer_id="layer",
            sigma=0,
            adapter_seed=b"\x00" * 32,
        ),
        b_shape=(k, n),
        k_indices=(),
        deltas=np.zeros((0, n), dtype=np.int8),
    )

    result = useful_gemm_adapted(
        torch=torch,
        a=a,
        b_t=b_t,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=torch.float32,
        adapter_context=adapter.context,
        adapter=adapter,
        b_star_t_override=b_t,
        noise_rank=64,
        pow_target_words=(0,) * 8,
        pow_key_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_job_key_tensor=job_key_tensor,
        native_b_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_hash_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_leaf_cvs_tensor=torch.empty((((m * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
        native_b_leaf_cvs_tensor=torch.empty((((n * k + 1023) // 1024) * 32,), device="cuda", dtype=torch.uint8),
        native_hash_roots_tensor=torch.empty((((max(m * k, n * k) + (128 * 1024 - 1)) // (128 * 1024)) * 32,), device="cuda", dtype=torch.uint8),
        native_commit_b_tensor=torch.empty((32,), device="cuda", dtype=torch.uint8),
        native_a_hash_m=m,
    )
    torch.cuda.current_stream().synchronize()

    rows = [0, m - 1]
    cols = [0, n // 2, n - 1]
    a_cpu = a.detach().cpu().numpy().astype(np.int32)
    b_cpu = b_t.detach().cpu().numpy().astype(np.int32)
    c_cpu = result.c_i32.detach().cpu()
    for row in rows:
        for col in cols:
            expected = int(np.dot(a_cpu[row], b_cpu[col]))
            actual = int(c_cpu[row, col].item())
            assert abs(actual - expected) <= 64

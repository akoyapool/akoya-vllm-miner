from __future__ import annotations

import struct
from dataclasses import dataclass


SIGNAL_IDLE = 0
SIGNAL_TRIGGERED = 1

OFF_STATUS = 0
OFF_TILE_COORD = 40
OFF_NUM_REGISTERS_PER_THREAD = 64
OFF_THREAD_ROWS = 66
OFF_THREAD_COLS = 322
OFF_MMA_TILE_SIZE = 592
OFF_TARGET = 604
OFF_CLAIMED_HASH = 636
HOST_SIGNAL_HEADER_SIZE = 768
MAX_NUM_REGISTERS_PER_THREAD = 256


@dataclass(frozen=True)
class HostSignalTile:
    tile_row: int
    tile_col: int
    mma_tile_m: int
    mma_tile_n: int
    num_registers: int
    row_indices: tuple[int, ...]
    col_indices: tuple[int, ...]
    register_pairs: tuple[tuple[int, int], ...]
    target_words: tuple[int, ...]
    claimed_hash: bytes


def signal_status(header: bytes | bytearray | memoryview) -> int:
    data = memoryview(header)
    if len(data) < 4:
        raise ValueError("host signal header is too short")
    return struct.unpack_from("<i", data, OFF_STATUS)[0]


def extract_triggered_tile(header: bytes | bytearray | memoryview) -> HostSignalTile | None:
    data = memoryview(header)
    if signal_status(data) != SIGNAL_TRIGGERED:
        return None
    if len(data) < HOST_SIGNAL_HEADER_SIZE:
        raise ValueError("host signal header is too short")

    tile_row = struct.unpack_from("<I", data, OFF_TILE_COORD)[0]
    tile_col = struct.unpack_from("<I", data, OFF_TILE_COORD + 4)[0]
    mma_tile_m = struct.unpack_from("<i", data, OFF_MMA_TILE_SIZE)[0]
    mma_tile_n = struct.unpack_from("<i", data, OFF_MMA_TILE_SIZE + 4)[0]
    num_regs = struct.unpack_from("<H", data, OFF_NUM_REGISTERS_PER_THREAD)[0]
    if num_regs == 0 or num_regs > MAX_NUM_REGISTERS_PER_THREAD:
        raise ValueError(f"num_registers_per_thread out of range: {num_regs}")

    raw_rows = tuple(int(data[OFF_THREAD_ROWS + i]) for i in range(num_regs))
    raw_cols = tuple(int(data[OFF_THREAD_COLS + i]) for i in range(num_regs))
    thread_rows = sorted(set(raw_rows))
    thread_cols = sorted(set(raw_cols))
    target_words = tuple(struct.unpack_from("<I", data, OFF_TARGET + i * 4)[0] for i in range(8))
    claimed_hash = bytes(data[OFF_CLAIMED_HASH : OFF_CLAIMED_HASH + 32])
    row_offset = int(tile_row) * int(mma_tile_m)
    col_offset = int(tile_col) * int(mma_tile_n)
    return HostSignalTile(
        tile_row=int(tile_row),
        tile_col=int(tile_col),
        mma_tile_m=int(mma_tile_m),
        mma_tile_n=int(mma_tile_n),
        num_registers=int(num_regs),
        row_indices=tuple(row_offset + row for row in thread_rows),
        col_indices=tuple(col_offset + col for col in thread_cols),
        register_pairs=tuple(
            (row_offset + row, col_offset + col) for row, col in zip(raw_rows, raw_cols, strict=True)
        ),
        target_words=target_words,
        claimed_hash=claimed_hash,
    )

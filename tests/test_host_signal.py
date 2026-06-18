from __future__ import annotations

import struct

from akoya_vllm_miner.native.host_signal import (
    OFF_MMA_TILE_SIZE,
    OFF_NUM_REGISTERS_PER_THREAD,
    OFF_CLAIMED_HASH,
    OFF_STATUS,
    OFF_TARGET,
    OFF_THREAD_COLS,
    OFF_THREAD_ROWS,
    OFF_TILE_COORD,
    HOST_SIGNAL_HEADER_SIZE,
    SIGNAL_TRIGGERED,
    extract_triggered_tile,
)


def test_extract_triggered_tile_carries_native_target_words_and_offsets():
    header = bytearray(HOST_SIGNAL_HEADER_SIZE)
    struct.pack_into("<i", header, OFF_STATUS, SIGNAL_TRIGGERED)
    struct.pack_into("<II", header, OFF_TILE_COORD, 2, 7)
    struct.pack_into("<H", header, OFF_NUM_REGISTERS_PER_THREAD, 4)
    header[OFF_THREAD_ROWS : OFF_THREAD_ROWS + 4] = bytes([0, 8, 0, 8])
    header[OFF_THREAD_COLS : OFF_THREAD_COLS + 4] = bytes([0, 1, 8, 9])
    struct.pack_into("<ii", header, OFF_MMA_TILE_SIZE, 128, 256)
    for index in range(8):
        struct.pack_into("<I", header, OFF_TARGET + index * 4, 0x11111111 * (index + 1))
    claimed_hash = bytes(range(32))
    header[OFF_CLAIMED_HASH : OFF_CLAIMED_HASH + 32] = claimed_hash

    tile = extract_triggered_tile(header)

    assert tile is not None
    assert tile.tile_row == 2
    assert tile.tile_col == 7
    assert tile.num_registers == 4
    assert tile.row_indices == (256, 264)
    assert tile.col_indices == (1792, 1793, 1800, 1801)
    assert tile.register_pairs == (
        (256, 1792),
        (264, 1793),
        (256, 1800),
        (264, 1801),
    )
    assert tile.target_words == tuple(0x11111111 * (index + 1) for index in range(8))
    assert tile.claimed_hash == claimed_hash

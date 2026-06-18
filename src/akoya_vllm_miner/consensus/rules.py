from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hashing import blake3_digest

JACKPOT_SIZE = 16
LROT_PER_TILE = 13
MMA_TYPE_INT7 = 0
RESERVED_SIZE = 32


def _rotl32(value: int, bits: int) -> int:
    value &= 0xFFFFFFFF
    return ((value << bits) & 0xFFFFFFFF) | (value >> (32 - bits))


@dataclass(frozen=True)
class PeriodicPattern:
    shape: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]

    @staticmethod
    def from_list(indices: list[int] | tuple[int, ...]) -> "PeriodicPattern":
        if not indices:
            raise ValueError("pattern cannot be empty")
        if indices[0] != 0:
            raise ValueError("pattern must start at 0")
        if any(a >= b for a, b in zip(indices, indices[1:], strict=False)):
            raise ValueError("pattern must be strictly increasing")

        p = list(indices)
        shape: list[tuple[int, int]] = []
        while len(p) > 1:
            found = False
            for period in range(1, len(p)):
                if len(p) % period != 0:
                    continue
                stride = p[period]
                if all(p[i] + stride == p[i + period] for i in range(len(p) - period)):
                    shape.append((stride, len(p) // period))
                    p = p[:period]
                    found = True
                    break
            if not found:
                raise ValueError("pattern is not periodic")

        shape.reverse()
        last_period = shape[-1][0] * shape[-1][1] if shape else 1
        while len(shape) < 3:
            shape.append((last_period, 1))
        result = PeriodicPattern(tuple(shape[:3]))  # type: ignore[arg-type]
        result.to_bytes()
        return result

    def to_list(self) -> list[int]:
        result = [0]
        for stride, length in self.shape:
            result = [base + i * stride for i in range(length) for base in result]
        return result

    def to_bytes(self) -> bytes:
        out = bytearray()
        min_stride = 1
        done = False
        for stride, length in self.shape:
            if length == 1 or done:
                if stride != min_stride or length != 1:
                    raise ValueError("non-canonical periodic pattern")
                done = True
            factor = stride // min_stride
            if factor < 1 or factor > 256 or length < 1 or length > 256:
                raise ValueError("periodic pattern does not fit byte encoding")
            out.append(factor - 1)
            out.append(length - 1)
            min_stride = stride * length
        return bytes(out)

    def offset_is_valid(self, offset: int) -> bool:
        for stride, length in reversed(self.shape):
            offset %= stride * length
            if offset >= stride:
                return False
        return True

    def period(self) -> int:
        stride, length = self.shape[-1]
        return stride * length

    def size(self) -> int:
        out = 1
        for _, length in self.shape:
            out *= length
        return out

    def max(self) -> int:
        return max(self.to_list())


@dataclass(frozen=True)
class IncompleteBlockHeader:
    version: int
    prev_block: bytes
    merkle_root: bytes
    timestamp: int
    nbits: int

    def to_bytes(self) -> bytes:
        if len(self.prev_block) != 32 or len(self.merkle_root) != 32:
            raise ValueError("prev_block and merkle_root must be 32 bytes")
        out = bytearray()
        out.extend(self.version.to_bytes(4, "little", signed=False))
        out.extend(reversed(self.prev_block))
        out.extend(reversed(self.merkle_root))
        out.extend(self.timestamp.to_bytes(4, "little", signed=False))
        out.extend(self.nbits.to_bytes(4, "little", signed=False))
        return bytes(out)


@dataclass(frozen=True)
class MoEConfiguration:
    experts: int
    top_k: int


@dataclass(frozen=True)
class MiningConfiguration:
    common_dim: int
    rank: int
    rows_pattern: PeriodicPattern
    cols_pattern: PeriodicPattern
    reserved: bytes = b"\x00" * RESERVED_SIZE
    mma_type: int = MMA_TYPE_INT7
    moe: MoEConfiguration | None = None

    def to_bytes(self) -> bytes:
        if len(self.reserved) != RESERVED_SIZE:
            raise ValueError(f"reserved must be {RESERVED_SIZE} bytes")
        out = bytearray()
        out.extend(self.common_dim.to_bytes(4, "little"))
        out.extend(self.rank.to_bytes(2, "little"))
        out.extend(self.mma_type.to_bytes(2, "little"))
        out.extend(self.rows_pattern.to_bytes())
        out.extend(self.cols_pattern.to_bytes())
        if self.moe is None:
            out.extend(self.reserved)
        else:
            if self.moe.experts <= 0 or self.moe.experts > 0xFFFF:
                raise ValueError("MoE experts must fit u16")
            if self.moe.top_k <= 0 or self.moe.top_k > 0xFFFF:
                raise ValueError("MoE top_k must fit u16")
            if self.reserved[4:] != b"\x00" * (RESERVED_SIZE - 4):
                raise ValueError("MoE reserved trailer padding must be zero")
            trailer = bytearray(RESERVED_SIZE)
            trailer[0:2] = self.moe.experts.to_bytes(2, "little")
            trailer[2:4] = self.moe.top_k.to_bytes(2, "little")
            out.extend(trailer)
        if len(out) != 52:
            raise AssertionError(f"mining config serialized to {len(out)} bytes")
        return bytes(out)

    def dot_product_length(self) -> int:
        return self.common_dim - (self.common_dim % self.rank)


@dataclass(frozen=True)
class NoiseSlice:
    a: np.ndarray
    b: np.ndarray


def default_header(nbits: int = 0x207FFFFF) -> IncompleteBlockHeader:
    return IncompleteBlockHeader(
        version=0,
        prev_block=b"\x01" * 32,
        merkle_root=b"\x02" * 32,
        timestamp=0x66666666,
        nbits=nbits,
    )


def config_from_indices(
    *,
    common_dim: int,
    rank: int,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
    moe: MoEConfiguration | None = None,
) -> MiningConfiguration:
    row_offset = row_indices[0]
    col_offset = col_indices[0]
    rows_pattern = PeriodicPattern.from_list([idx - row_offset for idx in row_indices])
    cols_pattern = PeriodicPattern.from_list([idx - col_offset for idx in col_indices])
    if not rows_pattern.offset_is_valid(row_offset):
        raise ValueError("row offset is invalid for pattern")
    if not cols_pattern.offset_is_valid(col_offset):
        raise ValueError("col offset is invalid for pattern")
    return MiningConfiguration(
        common_dim=common_dim,
        rank=rank,
        rows_pattern=rows_pattern,
        cols_pattern=cols_pattern,
        moe=moe,
    )


def job_key(header: IncompleteBlockHeader, config: MiningConfiguration) -> bytes:
    return blake3_digest(header.to_bytes() + config.to_bytes())


def commitment_hash(job_key_bytes: bytes, hash_a: bytes, hash_b: bytes) -> tuple[bytes, bytes]:
    b_noise_seed = blake3_digest(job_key_bytes + hash_b)
    a_noise_seed = blake3_digest(b_noise_seed + hash_a)
    return b_noise_seed, a_noise_seed


def moe_routing_offsets_hash(job_key_bytes: bytes, routing_end_offsets: tuple[int, ...]) -> bytes:
    if len(job_key_bytes) != 32:
        raise ValueError("job key must be 32 bytes")
    payload = bytearray(1024)
    for index, offset in enumerate(routing_end_offsets):
        payload[index * 4 : index * 4 + 4] = int(offset).to_bytes(4, "little", signed=False)
    return blake3_digest(bytes(payload), key=job_key_bytes)


def moe_router_hash(
    job_key_bytes: bytes,
    routing_hash: bytes,
    routing_end_offsets: tuple[int, ...],
) -> bytes:
    if len(routing_hash) != 32:
        raise ValueError("routing hash must be 32 bytes")
    offsets_hash = moe_routing_offsets_hash(job_key_bytes, routing_end_offsets)
    return blake3_digest(routing_hash + offsets_hash)


def moe_hash_activations(
    job_key_bytes: bytes,
    hash_a: bytes,
    routing_hash: bytes,
    routing_end_offsets: tuple[int, ...],
) -> bytes:
    if len(hash_a) != 32:
        raise ValueError("hash_a must be 32 bytes")
    return blake3_digest(hash_a + moe_router_hash(job_key_bytes, routing_hash, routing_end_offsets))


def moe_commitment_hash(
    job_key_bytes: bytes,
    hash_a: bytes,
    hash_b: bytes,
    routing_hash: bytes,
    routing_end_offsets: tuple[int, ...],
) -> tuple[bytes, bytes]:
    b_noise_seed = blake3_digest(job_key_bytes + hash_b)
    a_noise_seed = blake3_digest(
        b_noise_seed + moe_hash_activations(job_key_bytes, hash_a, routing_hash, routing_end_offsets)
    )
    return b_noise_seed, a_noise_seed


def _seed_label(label: bytes) -> bytes:
    return label + b"\x00" * (32 - len(label))


SEED_LABEL_A = _seed_label(b"A_tensor")
SEED_LABEL_B = _seed_label(b"B_tensor")


def _random_hash(index: int, seed: bytes, key: bytes, prepend_index: int) -> bytes:
    message = bytearray(64)
    message[prepend_index * 4 : prepend_index * 4 + 4] = (1 + index).to_bytes(
        4, "little", signed=True
    )
    message[32:64] = seed
    return blake3_digest(bytes(message), key=key)


def _uniform_matrix(seed: bytes, key: bytes, row_indices: tuple[int, ...], num_cols: int) -> np.ndarray:
    rows: list[list[int]] = []
    for row_idx in row_indices:
        start = row_idx * num_cols
        end = start + num_cols
        values: list[int] = []
        for block in range(start // 32, (end + 31) // 32):
            digest = _random_hash(block, seed, key, 0)
            for offset, byte in enumerate(digest):
                absolute = block * 32 + offset
                if start <= absolute < end:
                    values.append((byte & 63) - 32)
        rows.append(values)
    return np.array(rows, dtype=np.int8)


def _mul_hi_u32(a: int, b: int) -> int:
    return ((a * b) >> 32) & 0xFFFFFFFF


def _permutation_pairs(seed: bytes, key: bytes, k: int, rank: int) -> np.ndarray:
    if rank & (rank - 1):
        raise ValueError("rank must be a power of two")
    rank_mask = rank - 1
    pairs = np.zeros((k, 2), dtype=np.uint32)
    lines_per_hash = 8
    for block in range((k + lines_per_hash - 1) // lines_per_hash):
        digest = _random_hash(block, seed, key, 1)
        for j in range(lines_per_hash):
            line = block * lines_per_hash + j
            if line >= k:
                break
            random_u32 = int.from_bytes(digest[j * 4 : j * 4 + 4], "little")
            first = random_u32 & rank_mask
            second = first ^ (1 + _mul_hi_u32(rank - 1, random_u32))
            pairs[line] = (first, second)
    return pairs


def _matvec_sparse_perm(pairs: np.ndarray, vector: np.ndarray) -> np.ndarray:
    pos = vector[pairs[:, 0]].astype(np.int16)
    neg = vector[pairs[:, 1]].astype(np.int16)
    return (pos - neg).astype(np.int8)


def compute_noise_for_indices(
    *,
    k: int,
    rank: int,
    seeds: tuple[bytes, bytes],
    a_row_indices: tuple[int, ...],
    b_col_indices: tuple[int, ...],
) -> NoiseSlice:
    b_noise_seed, a_noise_seed = seeds
    e_al = _uniform_matrix(SEED_LABEL_A, a_noise_seed, a_row_indices, rank)
    e_ar_t = _permutation_pairs(SEED_LABEL_A, a_noise_seed, k, rank)
    e_bl = _permutation_pairs(SEED_LABEL_B, b_noise_seed, k, rank)
    e_br_t = _uniform_matrix(SEED_LABEL_B, b_noise_seed, b_col_indices, rank)

    noise_a = np.vstack([_matvec_sparse_perm(e_ar_t, row) for row in e_al]).astype(np.int8)
    noise_b = np.vstack([_matvec_sparse_perm(e_bl, row) for row in e_br_t]).astype(np.int8)
    return NoiseSlice(a=noise_a, b=noise_b)


def compute_jackpot(
    *,
    a_strips: np.ndarray,
    bt_strips: np.ndarray,
    noise: NoiseSlice,
    rank: int,
) -> tuple[int, ...]:
    a = a_strips.astype(np.int32) + noise.a.astype(np.int32)
    b = bt_strips.astype(np.int32) + noise.b.astype(np.int32)
    h, k = a.shape
    w = b.shape[0]
    if b.shape[1] != k:
        raise ValueError("A and B strips must have the same common dimension")

    jackpot_tile = np.zeros((h, w), dtype=np.int64)
    jackpot = [0] * JACKPOT_SIZE
    for ll in range(rank, k + 1, rank):
        left = a[:, ll - rank : ll].astype(np.int64)
        right = b[:, ll - rank : ll].astype(np.int64)
        jackpot_tile += left @ right.T
        as_u32 = jackpot_tile.astype(np.int32).view(np.uint32)
        xored = int(np.bitwise_xor.reduce(as_u32.reshape(-1), initial=np.uint32(0)))
        tid = (ll // rank - 1) % JACKPOT_SIZE
        jackpot[tid] = _rotl32(jackpot[tid], LROT_PER_TILE) ^ xored
    return tuple(value & 0xFFFFFFFF for value in jackpot)


def compute_jackpot_for_pairs(
    *,
    a_strips: np.ndarray,
    bt_strips: np.ndarray,
    noise: NoiseSlice,
    rank: int,
    row_indices: tuple[int, ...],
    col_indices: tuple[int, ...],
    register_pairs: tuple[tuple[int, int], ...],
) -> tuple[int, ...]:
    a = a_strips.astype(np.int32) + noise.a.astype(np.int32)
    b = bt_strips.astype(np.int32) + noise.b.astype(np.int32)
    if a.shape[0] != len(row_indices):
        raise ValueError("A strips do not match row index count")
    if b.shape[0] != len(col_indices):
        raise ValueError("B strips do not match column index count")
    if a.shape[1] != b.shape[1]:
        raise ValueError("A and B strips must have the same common dimension")

    row_positions = {int(row): pos for pos, row in enumerate(row_indices)}
    col_positions = {int(col): pos for pos, col in enumerate(col_indices)}
    pair_positions: list[tuple[int, int]] = []
    for row, col in register_pairs:
        try:
            pair_positions.append((row_positions[int(row)], col_positions[int(col)]))
        except KeyError as exc:
            raise ValueError(f"register pair {(row, col)} is outside selected strips") from exc

    k = a.shape[1]
    pair_accum = np.zeros((len(pair_positions),), dtype=np.int64)
    jackpot = [0] * JACKPOT_SIZE
    for ll in range(rank, k + 1, rank):
        for pair_index, (row_pos, col_pos) in enumerate(pair_positions):
            left = a[row_pos, ll - rank : ll].astype(np.int64)
            right = b[col_pos, ll - rank : ll].astype(np.int64)
            pair_accum[pair_index] += int(left @ right)
        as_u32 = pair_accum.astype(np.int32).view(np.uint32)
        xored = int(np.bitwise_xor.reduce(as_u32.reshape(-1), initial=np.uint32(0)))
        tid = (ll // rank - 1) % JACKPOT_SIZE
        jackpot[tid] = _rotl32(jackpot[tid], LROT_PER_TILE) ^ xored
    return tuple(value & 0xFFFFFFFF for value in jackpot)


def compute_jackpot_hash(jackpot: tuple[int, ...], a_noise_seed: bytes) -> bytes:
    if len(jackpot) != JACKPOT_SIZE:
        raise ValueError("jackpot must contain 16 u32 words")
    msg = b"".join((word & 0xFFFFFFFF).to_bytes(4, "little") for word in jackpot)
    return blake3_digest(msg, key=a_noise_seed)


def nbits_to_target(nbits: int) -> int:
    exponent = (nbits >> 24) & 0xFF
    mantissa = nbits & 0x00FFFFFF
    if exponent == 0 or mantissa == 0 or (mantissa & 0x00800000):
        return 0
    target = mantissa
    if exponent <= 3:
        return target >> (8 * (3 - exponent))
    return target << (8 * (exponent - 3))


def adjusted_difficulty_bound(nbits: int, config: MiningConfiguration) -> int:
    target = nbits_to_target(nbits)
    factor = config.rows_pattern.size() * config.cols_pattern.size() * config.dot_product_length()
    max_u256 = (1 << 256) - 1
    if factor == 0 or target > max_u256 // factor:
        return max_u256
    return target * factor


def hash_meets_target(hash_bytes: bytes, nbits: int, config: MiningConfiguration) -> bool:
    return int.from_bytes(hash_bytes, "little") <= adjusted_difficulty_bound(nbits, config)

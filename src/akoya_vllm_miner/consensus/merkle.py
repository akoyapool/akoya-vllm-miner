from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hashing import blake3_digest

LEAF_SIZE = 1024


def pad_to_chunk_boundary(data: bytes) -> bytes:
    if not data:
        return b""
    padded_len = ((len(data) + LEAF_SIZE - 1) // LEAF_SIZE) * LEAF_SIZE
    return data + b"\x00" * (padded_len - len(data))


def matrix_bytes(matrix: np.ndarray) -> bytes:
    arr = np.asarray(matrix)
    if arr.dtype != np.int8:
        raise ValueError(f"matrix must be int8, got {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"matrix must be 2D, got {arr.ndim}D")
    return np.ascontiguousarray(arr).tobytes(order="C")


def compute_leaf_indices_from_rows(row_indices: list[int] | tuple[int, ...], shape: tuple[int, int]) -> list[int]:
    rows, row_width = shape
    if rows <= 0 or row_width <= 0:
        raise ValueError("shape values must be positive")
    indices: set[int] = set()
    for row in row_indices:
        if row < 0 or row >= rows:
            raise ValueError(f"row index {row} out of bounds for {rows} rows")
        first = (row * row_width) // LEAF_SIZE
        last = ((row + 1) * row_width - 1) // LEAF_SIZE
        indices.update(range(first, last + 1))
    return sorted(indices)


def _leaf_hash(key: bytes, leaf_index: int, leaf_data: bytes) -> bytes:
    return blake3_digest(leaf_index.to_bytes(8, "little") + leaf_data, key=key)


def _parent_hash(key: bytes, level: int, left: bytes, right: bytes) -> bytes:
    return blake3_digest(level.to_bytes(4, "little") + left + right, key=key)


@dataclass(frozen=True)
class AuditPath:
    leaf_index: int
    leaf_data: bytes
    siblings: tuple[bytes, ...]
    total_leaves: int

    def verify(self, key: bytes, expected_root: bytes) -> bool:
        if len(self.leaf_data) != LEAF_SIZE:
            return False
        if self.leaf_index < 0 or self.leaf_index >= self.total_leaves:
            return False
        node = _leaf_hash(key, self.leaf_index, self.leaf_data)
        idx = self.leaf_index
        level_len = self.total_leaves
        for level, sibling in enumerate(self.siblings):
            if idx & 1:
                node = _parent_hash(key, level, sibling, node)
            else:
                node = _parent_hash(key, level, node, sibling)
            idx //= 2
            level_len = (level_len + 1) // 2
        return idx == 0 and level_len == 1 and node == expected_root


@dataclass(frozen=True)
class MatrixOpening:
    shape: tuple[int, int]
    row_indices: tuple[int, ...]
    root: bytes
    paths: tuple[AuditPath, ...]

    def leaf_by_index(self) -> dict[int, bytes]:
        return {path.leaf_index: path.leaf_data for path in self.paths}

    def verify_paths(self, key: bytes) -> bool:
        return all(path.verify(key, self.root) for path in self.paths)

    def extract_rows(self) -> np.ndarray:
        rows, row_width = self.shape
        leaf_data = self.leaf_by_index()
        out = np.zeros((len(self.row_indices), row_width), dtype=np.int8)
        for out_row, row in enumerate(self.row_indices):
            if row < 0 or row >= rows:
                raise ValueError(f"row index {row} out of bounds for {rows} rows")
            start = row * row_width
            end = start + row_width
            cursor = start
            dst = 0
            while cursor < end:
                leaf_index = cursor // LEAF_SIZE
                if leaf_index not in leaf_data:
                    raise ValueError(f"missing leaf {leaf_index} for row {row}")
                leaf_offset = cursor % LEAF_SIZE
                take = min(end - cursor, LEAF_SIZE - leaf_offset)
                chunk = leaf_data[leaf_index][leaf_offset : leaf_offset + take]
                out[out_row, dst : dst + take] = np.frombuffer(chunk, dtype=np.int8)
                cursor += take
                dst += take
        return out


class KeyedMerkleTree:
    """Small BLAKE3-keyed audit tree for pool-side verifier tests.

    Native Pearl conformance uses the `pearl_mining` bridge; this tree is only
    the CPU-fast verifier surface for adapter and replay behavior.
    """

    def __init__(self, data: bytes, key: bytes):
        if len(key) != 32:
            raise ValueError("key must be 32 bytes")
        padded = pad_to_chunk_boundary(data)
        if not padded:
            raise ValueError("data must be non-empty")
        self.key = key
        self.data = padded
        self.leaves = [
            padded[i : i + LEAF_SIZE] for i in range(0, len(padded), LEAF_SIZE)
        ]
        self.layers: list[list[bytes]] = [
            [_leaf_hash(key, i, leaf) for i, leaf in enumerate(self.leaves)]
        ]
        level = 0
        while len(self.layers[-1]) > 1:
            current = self.layers[-1]
            parent: list[bytes] = []
            for i in range(0, len(current), 2):
                left = current[i]
                right = current[i + 1] if i + 1 < len(current) else current[i]
                parent.append(_parent_hash(key, level, left, right))
            self.layers.append(parent)
            level += 1

    @property
    def root(self) -> bytes:
        return self.layers[-1][0]

    @property
    def total_leaves(self) -> int:
        return len(self.leaves)

    def open_leaf(self, leaf_index: int) -> AuditPath:
        if leaf_index < 0 or leaf_index >= self.total_leaves:
            raise ValueError(f"leaf index {leaf_index} out of bounds")
        siblings: list[bytes] = []
        idx = leaf_index
        for level in range(len(self.layers) - 1):
            nodes = self.layers[level]
            sibling_idx = idx ^ 1
            sibling = nodes[sibling_idx] if sibling_idx < len(nodes) else nodes[idx]
            siblings.append(sibling)
            idx //= 2
        return AuditPath(
            leaf_index=leaf_index,
            leaf_data=self.leaves[leaf_index],
            siblings=tuple(siblings),
            total_leaves=self.total_leaves,
        )

    def open_rows(self, row_indices: tuple[int, ...], shape: tuple[int, int]) -> MatrixOpening:
        leaf_indices = compute_leaf_indices_from_rows(row_indices, shape)
        return MatrixOpening(
            shape=shape,
            row_indices=tuple(row_indices),
            root=self.root,
            paths=tuple(self.open_leaf(idx) for idx in leaf_indices),
        )


def build_matrix_tree(matrix: np.ndarray, key: bytes) -> KeyedMerkleTree:
    return KeyedMerkleTree(matrix_bytes(matrix), key)

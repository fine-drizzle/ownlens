"""Content hashing, perceptual hashing, EXIF date extraction, and duplicate
grouping. No third-party hashing library is used — BLAKE2b and a manual
difference-hash are both stdlib/PIL/numpy only, which sidesteps the wheel-
availability risk some hashing packages have on Windows/newer Python.
"""
import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.neighbors import NearestNeighbors

PHASH_SIZE = 8  # -> 64 bits -> 8 bytes
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_PHASH_BLOCK_SIZE = 256


def _bit_counts(xor: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(xor)
    # NumPy 1.26 is still supported. Byte order does not affect the popcount.
    counts = _POPCOUNT[xor.view(np.uint8).reshape(*xor.shape, 8)]
    return counts.sum(axis=-1, dtype=np.uint8)


def _hamming_pairs(hashes: np.ndarray, max_distance: int):
    """Exact matches in bounded-size tiles, emitting only the upper triangle."""
    for start in range(0, len(hashes), _PHASH_BLOCK_SIZE):
        left = hashes[start:start + _PHASH_BLOCK_SIZE]
        for stop in range(start, len(hashes), _PHASH_BLOCK_SIZE):
            right = hashes[stop:stop + _PHASH_BLOCK_SIZE]
            within = _bit_counts(left[:, None] ^ right) <= max_distance
            left_rows, right_rows = np.divmod(np.flatnonzero(within), len(right))
            if start == stop:
                upper = left_rows < right_rows
                left_rows, right_rows = left_rows[upper], right_rows[upper]
            yield from zip(left_rows + start, right_rows + stop)


def _embedding_neighbors(matrix: np.ndarray, cosine_threshold: float):
    """Exact unit-vector cosine candidates without an N x N matrix."""
    if matrix.shape[0] < 2:
        return []
    radius = float(np.sqrt(max(0.0, 2.0 - 2.0 * cosine_threshold)))
    nn = NearestNeighbors(radius=radius, metric="euclidean", algorithm="auto",
                          n_jobs=-1).fit(matrix)
    neighbours = nn.radius_neighbors(matrix, return_distance=False)
    return ((i, int(j)) for i, js in enumerate(neighbours)
            for j in js if i < int(j))


def content_hash(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(img: Image.Image) -> bytes:
    """Difference hash (dHash): robust to resaves/minor edits, cheap to
    compute, packs to a fixed 8-byte value that's easy to store as a BLOB
    and compare with a popcount-based Hamming distance."""
    small = img.convert("L").resize((PHASH_SIZE + 1, PHASH_SIZE), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    return np.packbits(bits).tobytes()


def hamming_distance(a: bytes, b: bytes) -> int:
    xor = np.frombuffer(a, dtype=np.uint8) ^ np.frombuffer(b, dtype=np.uint8)
    return int(_POPCOUNT[xor].sum())


def extract_taken_at(img: Image.Image) -> str | None:
    """Best-effort EXIF DateTimeOriginal (falls back to the base DateTime
    tag). Returned as a naive ISO string for sorting/filtering — EXIF rarely
    carries real timezone info, so no tzinfo is attached."""
    try:
        exif = img.getexif()
        if not exif:
            return None
        exif_ifd = exif.get_ifd(0x8769)  # Exif sub-IFD
        raw = exif_ifd.get(36867) or exif_ifd.get(36868) or exif.get(306)
        if not raw:
            return None
        return datetime.strptime(raw, "%Y:%m:%d %H:%M:%S").isoformat()
    except Exception:
        return None


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def find_duplicate_groups(
    rows: list[dict],                       # each: {id, content_hash, phash(bytes|None)}
    phash_max_distance: int = 8,
    embed_ids: list[int] | None = None,
    embed_matrix: np.ndarray | None = None,
    embed_cos_threshold: float = 0.985,
) -> list[list[int]]:
    """Group images that are exact-duplicate (content hash), near-duplicate
    (perceptual hash within a Hamming radius), or near-identical in the
    primary embedding space (cosine above threshold — catches recompressed/
    resized copies a pixel-level hash can miss)."""
    n = len(rows)
    if n == 0:
        return []
    uf = _UnionFind(n)
    ids = [r["id"] for r in rows]

    by_hash: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r.get("content_hash"):
            by_hash.setdefault(r["content_hash"], []).append(i)
    for group in by_hash.values():
        for i in group[1:]:
            uf.union(group[0], i)

    if phash_max_distance >= 0:
        representatives: dict[bytes, int] = {}
        for i, row in enumerate(rows):
            phash = row.get("phash")
            if phash:
                uf.union(representatives.setdefault(phash, i), i)
        if phash_max_distance > 0 and len(representatives) > 1:
            indices = list(representatives.values())
            if phash_max_distance >= 64:
                for right in indices[1:]:
                    uf.union(indices[0], right)
            else:
                hashes = np.frombuffer(b"".join(representatives), dtype=np.uint64)
                for left, right in _hamming_pairs(hashes, phash_max_distance):
                    uf.union(indices[left], indices[right])

    if embed_ids and embed_matrix is not None and len(embed_ids) > 1:
        pos = {img_id: i for i, img_id in enumerate(ids)}
        idx_in_rows = [pos[i] for i in embed_ids if i in pos]
        idx_in_embed = [j for j, i in enumerate(embed_ids) if i in pos]
        if idx_in_rows:
            sub = embed_matrix[idx_in_embed]
            for left, right in _embedding_neighbors(sub, embed_cos_threshold):
                if float(sub[left] @ sub[right]) >= embed_cos_threshold:
                    uf.union(idx_in_rows[left], idx_in_rows[right])

    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = uf.find(i)
        groups.setdefault(root, []).append(ids[i])
    return [g for g in groups.values() if len(g) > 1]

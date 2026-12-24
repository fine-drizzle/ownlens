"""重複分組的排序契約:每組第 0 個就是「該保留的」——先看解析度
(像素多、細節多),同解析度時再看檔案大小(壓縮少、通常比較清晰),
最後用 id 讓完全一樣的副本順序穩定。前端的「保留」預設與相簿頁的預覽
縮圖都直接取 g[0]。"""
import numpy as np
import pytest

from app import hashing, search


def _add_image(db, path, content_hash, size, width, height):
    return db.execute(
        "INSERT INTO images(path, size, mtime, width, height, indexed_at, "
        "content_hash, missing) VALUES (?,?,?,?,?,?,?,0)",
        (path, size, 0.0, width, height, db.now(), content_hash))


def test_group_keeps_highest_resolution_first(app_db):
    # 解析度優先:即使某張檔案最大,像素最少還是排到最後。
    db = app_db
    big_file_low_res = _add_image(db, "a.jpg", "hash-x", size=900_000, width=1600, height=1200)
    hi_res = _add_image(db, "b.jpg", "hash-x", size=500_000, width=4000, height=3000)
    mid_res = _add_image(db, "c.jpg", "hash-x", size=300_000, width=2400, height=1800)

    groups = search.duplicate_groups()

    assert len(groups) == 1
    assert groups[0] == [hi_res, mid_res, big_file_low_res]


def test_file_size_breaks_resolution_ties(app_db):
    db = app_db
    small = _add_image(db, "small.png", "hash-y", size=200_000, width=2000, height=1500)
    large = _add_image(db, "large.png", "hash-y", size=800_000, width=2000, height=1500)

    groups = search.duplicate_groups()

    assert groups[0] == [large, small]


@pytest.mark.parametrize("use_byte_counts", [False, True])
@pytest.mark.parametrize(("distance", "expected"), [
    (0, [[1, 4], [3, 7]]),
    (2, [[1, 4, 5, 6], [3, 7]]),
    (64, [[1, 2, 4, 5, 6], [3, 7]]),
])
def test_perceptual_groups_preserve_exact_radius_across_tiles(
        monkeypatch, use_byte_counts, distance, expected):
    monkeypatch.setattr(hashing, "_PHASH_BLOCK_SIZE", 2)
    if use_byte_counts:
        monkeypatch.delattr(np, "bitwise_count", raising=False)
    hashes = [0, 0xFFFFFFFFFFFFFFFF, None, 0, 0b11, 0b1111, None]
    rows = [
        {"id": i, "phash": h.to_bytes(8, "little") if h is not None else None,
         "content_hash": "same" if h is None else None}
        for i, h in enumerate(hashes, start=1)
    ]

    assert hashing.find_duplicate_groups(rows, phash_max_distance=distance) == expected

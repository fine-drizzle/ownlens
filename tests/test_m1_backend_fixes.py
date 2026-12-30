"""Regression tests for Milestone 1 backend media, indexing, and lifecycle fixes."""

from __future__ import annotations

import builtins
import json
import math
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app import (
    auth,
    axis_map,
    collections,
    db,
    doctor,
    downloads,
    licenses,
    minor_guard,
    model_residency,
    models,
    nudenet_index,
    ocr,
    person_masks,
    pose,
    pose_backends,
    regions,
    uploads,
    util,
    video,
    visual_model,
)
from conftest import PRIMARY_MODEL, make_image, unit_vec


def _dummy_context():
    return SimpleNamespace(
        checkpoint=lambda: None,
        report_progress=lambda *_a, **_kw: None,
        payload={},
    )


def _kp_with_chest(conf: float = 0.9) -> np.ndarray:
    kp = np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32)
    for idx, (x, y) in {
        pose.L_SH: (0.4, 0.25),
        pose.R_SH: (0.6, 0.25),
        pose.L_HIP: (0.42, 0.55),
        pose.R_HIP: (0.58, 0.55),
        pose.L_EL: (0.35, 0.4),
        pose.R_EL: (0.65, 0.4),
        pose.L_WR: (0.35, 0.52),
        pose.R_WR: (0.65, 0.52),
        pose.L_KN: (0.43, 0.75),
        pose.R_KN: (0.57, 0.75),
        pose.L_AN: (0.43, 0.92),
        pose.R_AN: (0.57, 0.92),
    }.items():
        kp[idx] = [x, y, conf]
    return kp


# ---------- BUG-01: collection_video_items in uploads ----------


def test_bug01_video_upload_album_linking_uses_collection_video_items(app_db, tmp_path):
    cid = collections.create_collection("Video Album")
    dir_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(tmp_path), app_db.now()),
    )

    v1_path = tmp_path / "dup.mp4"
    v1_path.write_bytes(b"video-1")
    v1_id = app_db.execute(
        "INSERT INTO videos(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,0)",
        (str(v1_path), dir_id, 7, 1.0),
    )

    assert uploads.link_existing_to_collection(cid, "video", v1_id) is True
    assert uploads.link_existing_to_collection(cid, "video", v1_id) is False

    v2_path = tmp_path / "fresh.mp4"
    v2_path.write_bytes(b"video-2")
    uploads.queue_collection_link(v2_path, cid)
    v2_id = app_db.execute(
        "INSERT INTO videos(path, directory_id, size, mtime, missing) VALUES (?,?,?,?,0)",
        (str(v2_path), dir_id, 7, 2.0),
    )

    linked = uploads.apply_pending_collections()
    assert linked == 1
    assert app_db.query("SELECT COUNT(*) c FROM pending_upload_collections")[0]["c"] == 0

    items = collections.collection_items(cid)
    video_ids = {item["video_id"] for item in items if item["type"] == "video"}
    assert video_ids == {v1_id, v2_id}


# ---------- BUG-02: minor_guard YuNet memory buffer load on non-ASCII Windows paths ----------


def test_bug02_minor_guard_loads_yunet_via_bytes_on_non_ascii_path(
    app_db, tmp_path, monkeypatch
):
    import cv2

    # conftest.no_network_model replaces minor_guard._load; restore the real
    # implementation temporarily for this test.
    orig_load = next(
        val
        for obj, name, val in monkeypatch._setattr
        if obj is minor_guard and name == "_load"
    )
    monkeypatch.setattr(minor_guard, "_load", orig_load)

    non_ascii_dir = tmp_path / "測試_日本語_é"
    non_ascii_dir.mkdir(parents=True)
    onnx_path = non_ascii_dir / "face_detection_yunet_2023mar.onnx"
    onnx_bytes = b"fake-yunet-onnx-payload"
    onnx_path.write_bytes(onnx_bytes)
    model_dir = non_ascii_dir / "age_model"
    model_dir.mkdir()

    monkeypatch.setattr(minor_guard, "download", lambda progress_cb=None: None)
    monkeypatch.setattr(minor_guard, "detector_path", lambda: onnx_path)
    monkeypatch.setattr(minor_guard, "model_dir", lambda: model_dir)
    monkeypatch.setattr(minor_guard, "_state", {})

    calls: list[tuple] = []
    sentinel_detector = object()

    def fake_create(*args):
        calls.append(args)
        return sentinel_detector

    monkeypatch.setattr(cv2.FaceDetectorYN, "create", fake_create)
    monkeypatch.setattr(
        "transformers.AutoImageProcessor.from_pretrained",
        lambda *_a, **_kw: object(),
    )

    class _FakeModel:
        def eval(self):
            return self

        def to(self, _dev):
            return self

    monkeypatch.setattr(
        "transformers.SiglipForImageClassification.from_pretrained",
        lambda *_a, **_kw: _FakeModel(),
    )

    state = minor_guard._load()
    assert state["detector"] is sentinel_detector
    assert len(calls) == 1
    assert calls[0][0] == "onnx"
    assert calls[0][1] == onnx_bytes
    assert calls[0][2] == b""
    assert calls[0][3] == (320, 320)
    assert calls[0][4] == minor_guard.FACE_DETECTION_THRESHOLD


# ---------- BUG-03: prepare_ort_gpu() before ort.get_available_providers() ----------


def test_bug03_prepare_ort_gpu_runs_before_ort_providers(monkeypatch, tmp_path):
    order: list[str] = []

    def fake_prepare():
        order.append("prepare_ort_gpu")

    def fake_providers():
        order.append("get_available_providers")
        return ["CPUExecutionProvider"]

    monkeypatch.setattr(util, "prepare_ort_gpu", fake_prepare)
    fake_ort = SimpleNamespace(
        __version__="1.0.0",
        get_available_providers=fake_providers,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    # 1) doctor._onnx()
    res = doctor._onnx()
    assert res["value"] == "CPU"
    assert order == ["prepare_ort_gpu", "get_available_providers"]

    # 2) pose._detector()
    order.clear()
    fake_model_path = tmp_path / "m.onnx"
    fake_model_path.write_bytes(b"onnx")
    monkeypatch.setattr(pose, "_ensure_model", lambda *_a, **_kw: fake_model_path)
    monkeypatch.setattr(pose, "_det_state", {})
    fake_rtmlib = SimpleNamespace(
        YOLOX=lambda **_kw: object(),
        RTMPose=lambda **_kw: object(),
    )
    monkeypatch.setitem(sys.modules, "rtmlib", fake_rtmlib)

    pose._detector()
    assert order == ["prepare_ort_gpu", "get_available_providers"]

    # 3) pose_backends._detect()
    order.clear()
    monkeypatch.setattr(pose_backends, "_sessions", {})
    monkeypatch.setattr(pose, "person_boxes", lambda *_a, **_kw: np.zeros((0, 4)))
    pose_backends._detect(Image.new("RGB", (32, 32)), "rtmpose_m")
    assert order == ["prepare_ort_gpu", "get_available_providers"]


# ---------- BUG-04: video sync, preset change, and purge derived cleanup ----------


def _seed_video_derived(db_mod, dir_id: int, path: Path, *, preset: str = "中") -> tuple[int, int]:
    st = path.stat()
    vid = db_mod.execute(
        "INSERT INTO videos(path, directory_id, size, mtime, duration, preset, "
        "indexed_at, play_status, play_path) VALUES (?,?,?,?,10.0,?,?,'ready',?)",
        (
            str(path),
            dir_id,
            st.st_size,
            st.st_mtime,
            preset,
            db_mod.now(),
            str(db_mod.TRANSCODE_DIR / "placeholder.mp4"),
        ),
    )
    transcode = db_mod.TRANSCODE_DIR / f"{vid}.mp4"
    transcode.parent.mkdir(parents=True, exist_ok=True)
    transcode.write_bytes(b"mp4")
    db_mod.execute("UPDATE videos SET play_path=? WHERE id=?", (str(transcode), vid))

    thumb = db_mod.VIDEO_THUMB_DIR / f"{vid}_1.0.jpg"
    thumb.parent.mkdir(parents=True, exist_ok=True)
    thumb.write_bytes(b"jpg")

    vec = unit_vec(4, 0).tobytes()
    db_mod.execute(
        "INSERT INTO video_frames(video_id, ts, model, vector, thumb) VALUES (?,?,?,?,1)",
        (vid, 1.0, PRIMARY_MODEL, vec),
    )
    db_mod.execute(
        "INSERT INTO video_frame_regions(video_id, ts, space, model, vector) VALUES (?,?,?,?,?)",
        (vid, 1.0, regions.SCENE_SPACE, "dino", vec),
    )
    db_mod.execute(
        "INSERT INTO video_axis_scans(video_id, ts, axis, scanned_at) VALUES (?,?,?,?)",
        (vid, 1.0, regions.AXIS_SCENE, db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO video_faces(video_id, ts, face_idx, bbox, embedding, det_score) "
        "VALUES (?,?,0,'[0,0,1,1]',?,0.9)",
        (vid, 1.0, vec),
    )
    db_mod.execute(
        "INSERT INTO video_face_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
        (vid, 1.0, db_mod.now()),
    )
    inst_id = db_mod.execute(
        "INSERT INTO video_pose_instances(video_id, ts, person_idx, bbox, kp2d, "
        "desc2d, desc2d_mirror, conf2d, quality2d) VALUES (?,?,0,'[0,0,1,1]',?,?,?,?,1.0)",
        (vid, 1.0, vec, vec, vec, vec),
    )
    db_mod.execute(
        "INSERT INTO video_pose_scans(video_id, ts, scanned_at) VALUES (?,?,?)",
        (vid, 1.0, db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO region_embeddings(scope, ref_id, space, model, vector) VALUES (?,?,?,?,?)",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, inst_id, regions.COVER_SPACE, regions.COVER_MODEL, vec),
    )
    db_mod.execute(
        "INSERT INTO nudenet_persons(scope, ref_id, media_id, ts, model, crop, boxes, indexed_at) "
        "VALUES (?,?,?,?,?,'[0,0,1,1]','[]',?)",
        (nudenet_index.SCOPE_FRAME, inst_id, vid, 1.0, "640m", db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO nudenet_scenes(scope, media_id, ts, boxes, indexed_at) "
        "VALUES (?,?,?,'[]',?)",
        (nudenet_index.SCENE_FRAME, vid, 1.0, db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO ocr_frame_texts(video_id, ts, model, lines, search_text, indexed_at) "
        "VALUES (?,?,?,'[]',?,?)",
        (vid, 1.0, "ppocrv6", f"招牌文字video{vid}", db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO video_shots(video_id, source, idx, start_ts, end_ts, keyframe_ts, "
        "frame_count, created_at) VALUES (?,'frames',0,0.0,5.0,1.0,1,?)",
        (vid, db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO reference_frames(video_id, ts, created_at) VALUES (?,?,?)",
        (vid, 2.5, db_mod.now()),
    )
    db_mod.execute(
        "INSERT INTO artifact_status(entity_type, entity_id, artifact, model, state, updated_at) "
        "VALUES ('video',?,'frames',?,'ready',?)",
        (vid, PRIMARY_MODEL, db_mod.now()),
    )
    return vid, inst_id


def _assert_video_derived_cleared(db_mod, vid: int, inst_id: int) -> None:
    assert not db_mod.query("SELECT 1 FROM video_frames WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_frame_regions WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_axis_scans WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_faces WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_face_scans WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_pose_instances WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM video_pose_scans WHERE video_id=?", (vid,))
    assert not db_mod.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, inst_id),
    )
    assert not db_mod.query(
        "SELECT 1 FROM nudenet_persons WHERE scope=? AND media_id=?",
        (nudenet_index.SCOPE_FRAME, vid),
    )
    assert not db_mod.query(
        "SELECT 1 FROM nudenet_scenes WHERE scope=? AND media_id=?",
        (nudenet_index.SCENE_FRAME, vid),
    )
    assert not db_mod.query("SELECT 1 FROM ocr_frame_texts WHERE video_id=?", (vid,))
    assert not db_mod.query(
        "SELECT 1 FROM ocr_frame_fts WHERE ocr_frame_fts MATCH ?",
        (f"招牌文字video{vid}",),
    )
    assert not db_mod.query("SELECT 1 FROM video_shots WHERE video_id=?", (vid,))
    assert not db_mod.query("SELECT 1 FROM reference_frames WHERE video_id=?", (vid,))
    assert not db_mod.query(
        "SELECT 1 FROM artifact_status WHERE entity_type='video' AND entity_id=?",
        (vid,),
    )
    assert not list(db_mod.VIDEO_THUMB_DIR.glob(f"{vid}_*.jpg"))


def test_bug04_video_sync_file_change_clears_all_derived_and_preserves_other_video(
    app_db, tmp_path, monkeypatch
):
    dir_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(tmp_path), app_db.now()),
    )
    v1_path = tmp_path / "one.mp4"
    v2_path = tmp_path / "two.mp4"
    v1_path.write_bytes(b"original-1")
    v2_path.write_bytes(b"original-2")

    v1_id, v1_inst = _seed_video_derived(app_db, dir_id, v1_path)
    v2_id, v2_inst = _seed_video_derived(app_db, dir_id, v2_path)

    # Replace video 1 on disk so size changes.
    v1_path.write_bytes(b"replaced-video-content")
    monkeypatch.setattr(
        video,
        "probe",
        lambda _p: {
            "duration": 12.0,
            "container": ".mp4",
            "vcodec": "h264",
            "acodec": "aac",
            "width": 640,
            "height": 360,
            "fps": 30.0,
        },
    )

    video._sync_scanned(
        {str(v1_path): (dir_id, v1_path), str(v2_path): (dir_id, v2_path)},
        {},
        lambda _p: None,
    )

    _assert_video_derived_cleared(app_db, v1_id, v1_inst)
    assert not (app_db.TRANSCODE_DIR / f"{v1_id}.mp4").exists()
    v1_row = app_db.query("SELECT play_path, indexed_at FROM videos WHERE id=?", (v1_id,))[0]
    assert v1_row["play_path"] is None and v1_row["indexed_at"] is None

    # Video 2 remained untouched on disk, so its derived state must stay intact.
    assert app_db.query("SELECT 1 FROM ocr_frame_texts WHERE video_id=?", (v2_id,))
    assert app_db.query(
        "SELECT 1 FROM nudenet_persons WHERE scope=? AND media_id=?",
        (nudenet_index.SCOPE_FRAME, v2_id),
    )
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_VIDEO_POSE_INSTANCE, v2_inst),
    )
    assert (app_db.VIDEO_THUMB_DIR / f"{v2_id}_1.0.jpg").is_file()
    assert (app_db.TRANSCODE_DIR / f"{v2_id}.mp4").is_file()


def test_bug04_video_preset_change_and_purge_clear_all_derived(
    app_db, tmp_path, monkeypatch
):
    dir_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(tmp_path), app_db.now()),
    )
    v1_path = tmp_path / "preset.mp4"
    v1_path.write_bytes(b"video-bytes")
    v1_id, v1_inst = _seed_video_derived(app_db, dir_id, v1_path, preset="低")

    class _StopAfterReset(RuntimeError):
        pass

    monkeypatch.setattr(
        video,
        "_segments",
        lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterReset("stop")),
    )
    ctx = SimpleNamespace(
        checkpoint=lambda: None,
        report_progress=lambda *_a, **_kw: None,
        payload={"video_id": v1_id, "preset": "高", "model": PRIMARY_MODEL},
    )
    with pytest.raises(_StopAfterReset):
        video._run_video_index_job(ctx)

    _assert_video_derived_cleared(app_db, v1_id, v1_inst)
    # Transcode is preserved across sampling preset changes.
    assert (app_db.TRANSCODE_DIR / f"{v1_id}.mp4").is_file()

    # Also verify _purge_video_derived(None) cleans nudenet, ocr, reference_frames, shots, files.
    v2_path = tmp_path / "purge.mp4"
    v2_path.write_bytes(b"video-bytes-2")
    v2_id, v2_inst = _seed_video_derived(app_db, dir_id, v2_path, preset="中")
    video._purge_video_derived(None)
    _assert_video_derived_cleared(app_db, v2_id, v2_inst)
    assert not (app_db.TRANSCODE_DIR / f"{v1_id}.mp4").exists()
    assert not (app_db.TRANSCODE_DIR / f"{v2_id}.mp4").exists()


# ---------- BUG-05: ocr.bound_image extreme aspect ratios ----------


@pytest.mark.parametrize("shape", [(10, 3000, 3), (3000, 10, 3), (10, 100, 3)])
def test_bug05_ocr_bound_image_handles_extreme_aspect_ratios(shape):
    img = np.zeros(shape, dtype=np.uint8)
    out, ratio_h, ratio_w = ocr.bound_image(img)
    assert out is not None
    assert out.shape[0] >= 32 and out.shape[1] >= 32
    assert out.shape[0] % 32 == 0 and out.shape[1] % 32 == 0
    assert math.isfinite(ratio_h) and ratio_h > 0
    assert math.isfinite(ratio_w) and ratio_w > 0


def test_bug05_ocr_resize_32_default_still_rejects_degenerate_crops():
    tiny = np.zeros((1, 100, 3), dtype=np.uint8)
    assert ocr._resize_32(tiny, 0.1) is None


# ---------- BUG-06: regions batch re-indexing deletes stale vectors when result is None ----------


def test_bug06_index_exposure_batch_deletes_stale_vector_when_none(app_db, tmp_path):
    p = tmp_path / "exp.png"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(p)
    img_id = make_image(app_db, str(p), unit_vec(4, 0))
    kp_blob = _kp_with_chest(conf=0.9).tobytes()
    inst_id = app_db.execute(
        "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,0,'[0.1,0.1,0.9,0.9]',?,?,?,?,0.9)",
        (img_id, kp_blob, b"\x00" * 16, b"\x00" * 16, b"\x00" * 16),
    )
    stale = np.ones(len(regions.COVER_PARTS) * 2, dtype=np.float32)
    regions.store(regions.SCOPE_POSE_INSTANCE, inst_id, regions.COVER_SPACE, regions.COVER_MODEL, stale)

    # Zero-confidence keypoints yield coverage_vector(...) == None.
    app_db.execute(
        "UPDATE pose_instances SET kp2d=? WHERE id=?",
        (np.zeros((pose.N_KEYPOINTS, 3), dtype=np.float32).tobytes(), inst_id),
    )
    row = app_db.query("SELECT id, path FROM images WHERE id=?", (img_id,))[0]
    stored, skipped, errors = regions.index_exposure_batch([row])
    assert (stored, skipped, errors) == (0, 1, [])
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_POSE_INSTANCE, inst_id, regions.COVER_SPACE, regions.COVER_MODEL),
    )
    assert app_db.query("SELECT cover_indexed_at FROM images WHERE id=?", (img_id,))[0]["cover_indexed_at"] is not None


def test_bug06_index_interaction_batch_deletes_stale_vector_when_none(
    app_db, tmp_path, monkeypatch
):
    p_none = tmp_path / "single.png"
    p_pair = tmp_path / "pair.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(p_none)
    Image.new("RGB", (64, 64), (40, 50, 60)).save(p_pair)
    id_none = make_image(app_db, str(p_none), unit_vec(4, 0))
    id_pair = make_image(app_db, str(p_pair), unit_vec(4, 1))

    # Give id_pair two close people so crops is non-empty in the mixed batch case.
    for idx, box in enumerate(([0.1, 0.1, 0.4, 0.8], [0.35, 0.1, 0.65, 0.8])):
        app_db.execute(
            "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
            "desc2d_mirror, conf2d, quality2d) VALUES (?,?,?,?,?,?,?,0.9)",
            (id_pair, idx, json.dumps(box), b"\x00" * 16, b"\x00" * 16, b"\x00" * 16, b"\x00" * 16),
        )

    # 1) Case where crops is empty (id_none has no pair).
    regions.store(regions.SCOPE_IMAGE, id_none, regions.PAIR_SPACE, "dino", unit_vec(4, 0))
    row_none = app_db.query("SELECT id, path FROM images WHERE id=?", (id_none,))[0]
    stored, skipped, errors = regions.index_interaction_batch([row_none], "dino")
    assert (stored, skipped, errors) == (0, 1, [])
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, id_none, regions.PAIR_SPACE, "dino"),
    )

    # 2) Case where crops is non-empty (id_pair + id_none) and embed_images fails -> stale stays.
    regions.store(regions.SCOPE_IMAGE, id_none, regions.PAIR_SPACE, "dino", unit_vec(4, 0))
    monkeypatch.setattr(
        visual_model,
        "embed_images",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("dino down")),
    )
    rows_both = app_db.query("SELECT id, path FROM images WHERE id IN (?,?) ORDER BY id", (id_none, id_pair))
    stored, skipped, errors = regions.index_interaction_batch(rows_both, "dino")
    assert (stored, skipped) == (0, 0) and len(errors) == 1
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, id_none, regions.PAIR_SPACE, "dino"),
    )

    # 3) Case where crops is non-empty and embed_images succeeds -> id_none stale vector deleted, id_pair stored.
    monkeypatch.setattr(
        visual_model,
        "embed_images",
        lambda crops, **_kw: np.stack([unit_vec(4, 2) for _ in crops]),
    )
    stored, skipped, errors = regions.index_interaction_batch(rows_both, "dino")
    assert (stored, skipped, errors) == (1, 1, [])
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, id_none, regions.PAIR_SPACE, "dino"),
    )
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, id_pair, regions.PAIR_SPACE, "dino"),
    )


def test_bug06_index_scene_batch_deletes_stale_vector_when_none(
    app_db, tmp_path, monkeypatch
):
    p = tmp_path / "scene.png"
    Image.new("RGB", (64, 64), (20, 80, 140)).save(p)
    img_id = make_image(app_db, str(p), unit_vec(4, 0))
    app_db.execute(
        "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,0,'[0.0,0.0,1.0,1.0]',?,?,?,?,0.9)",
        (img_id, b"\x00" * 16, b"\x00" * 16, b"\x00" * 16, b"\x00" * 16),
    )
    regions.store(regions.SCOPE_IMAGE, img_id, regions.SCENE_SPACE, "dino", unit_vec(4, 0))

    geometry = {
        "grid": (4, 4),
        "patch": 16,
        "pixel_hw": (64, 64),
        "shortest_edge": 64,
        "crop_hw": (64, 64),
    }
    monkeypatch.setattr(
        visual_model,
        "embed_images_with_patches",
        lambda imgs, **_kw: (
            np.ones((len(imgs), 4), dtype=np.float32),
            np.ones((len(imgs), 4, 4, 4), dtype=np.float32),
            geometry,
        ),
    )
    row = app_db.query("SELECT id, path FROM images WHERE id=?", (img_id,))[0]
    stored, skipped, errors = regions.index_scene_batch([row], "dino")
    assert (stored, skipped, errors) == (0, 1, [])
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, img_id, regions.SCENE_SPACE, "dino"),
    )


def test_bug06_index_scene_sam2_batch_deletes_stale_vector_only_when_settled_none(
    app_db, tmp_path, monkeypatch
):
    p = tmp_path / "scene_sam2.png"
    Image.new("RGB", (64, 64), (30, 90, 150)).save(p)
    img_id = make_image(app_db, str(p), unit_vec(4, 0))
    regions.store(regions.SCOPE_IMAGE, img_id, regions.SCENE_SPACE_SAM2, "dino", unit_vec(4, 0))

    geometry = {
        "grid": (4, 4),
        "patch": 16,
        "pixel_hw": (64, 64),
        "shortest_edge": 64,
        "crop_hw": (64, 64),
    }
    monkeypatch.setattr(
        visual_model,
        "embed_images_with_patches",
        lambda imgs, **_kw: (
            np.ones((len(imgs), 4), dtype=np.float32),
            np.ones((len(imgs), 4, 4, 4), dtype=np.float32),
            geometry,
        ),
    )
    monkeypatch.setattr(
        visual_model,
        "patch_coverage",
        lambda union, _geom: np.ones((4, 4), dtype=np.float32) if union.all() else np.zeros((4, 4), dtype=np.float32),
    )

    row = app_db.query("SELECT id, path FROM images WHERE id=?", (img_id,))[0]

    # 1) Segmentation error -> leave stale vector untouched for retry.
    monkeypatch.setattr(
        person_masks,
        "segment_people",
        lambda *_a, **_kw: {
            "version": "sam2",
            "device": "cpu",
            "seconds": 0.01,
            "status": person_masks.STATUS_ERROR,
            "reason": "oom",
            "union": np.zeros((64, 64), dtype=bool),
            "union_sources": [],
            "people": [],
        },
    )
    counts = regions.index_scene_sam2_batch([row], "dino")
    assert len(counts["errors"]) == 1
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, img_id, regions.SCENE_SPACE_SAM2, "dino"),
    )

    # 2) Settled full-foreground union -> vector is None -> stale vector deleted.
    monkeypatch.setattr(
        person_masks,
        "segment_people",
        lambda *_a, **_kw: {
            "version": "sam2",
            "device": "cpu",
            "seconds": 0.01,
            "status": person_masks.STATUS_READY,
            "reason": None,
            "union": np.ones((64, 64), dtype=bool),
            "union_sources": ["sam2"],
            "people": [],
        },
    )
    counts = regions.index_scene_sam2_batch([row], "dino")
    assert counts["no_scene"] == 1 and counts["errors"] == []
    assert not app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=? AND space=? AND model=?",
        (regions.SCOPE_IMAGE, img_id, regions.SCENE_SPACE_SAM2, "dino"),
    )


# ---------- BUG-07: pose.run_pose_index_job transaction atomicity ----------


def test_bug07_pose_index_job_rolls_back_forget_instances_on_error(
    app_db, tmp_path, monkeypatch
):
    p = tmp_path / "pose.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(p)
    img_id = make_image(app_db, str(p), unit_vec(4, 0))
    old_kp = _kp_with_chest(conf=0.8)
    old_inst_id = app_db.execute(
        "INSERT INTO pose_instances(image_id, person_idx, bbox, kp2d, desc2d, "
        "desc2d_mirror, conf2d, quality2d) VALUES (?,0,'[0.1,0.1,0.9,0.9]',?,?,?,?,0.8)",
        (img_id, old_kp.tobytes(), b"\x00" * 16, b"\x00" * 16, b"\x00" * 16),
    )
    regions.store(
        regions.SCOPE_POSE_INSTANCE, old_inst_id,
        regions.cloth_space("upper", "color"), regions.COLOR_MODEL, unit_vec(4, 0),
    )
    # Mark image needing re-pose (indexed_at > pose_indexed_at).
    app_db.execute(
        "UPDATE images SET pose_indexed_at=?, indexed_at=? WHERE id=?",
        ("2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00", img_id),
    )

    monkeypatch.setattr(visual_model, "active_key", lambda: "dinov2-base")
    monkeypatch.setattr(
        pose,
        "detect_image",
        lambda *_a, **_kw: [{
            "person_idx": 0,
            "bbox": [0.2, 0.2, 0.8, 0.8],
            "kp2d": old_kp,
            "desc2d": np.zeros((14, 2), dtype=np.float32),
            "desc2d_mirror": np.zeros((14, 2), dtype=np.float32),
            "conf2d": np.ones(14, dtype=np.float32),
            "quality2d": 0.9,
        }],
    )
    monkeypatch.setattr(pose, "_embed_person_crops", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        pose,
        "_store_person_dino",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("injected failure")),
    )

    progress_updates: list[dict] = []
    ctx = SimpleNamespace(
        checkpoint=lambda: None,
        report_progress=lambda info: progress_updates.append(dict(info)),
    )
    pose.run_pose_index_job(ctx)

    assert any("injected failure" in err for err in progress_updates[-1]["errors"])
    # Prior pose_instance and its region_embeddings vector MUST remain intact.
    rows = app_db.query("SELECT id FROM pose_instances WHERE image_id=?", (img_id,))
    assert [r["id"] for r in rows] == [old_inst_id]
    assert app_db.query(
        "SELECT 1 FROM region_embeddings WHERE scope=? AND ref_id=?",
        (regions.SCOPE_POSE_INSTANCE, old_inst_id),
    )


# ---------- BUG-08: model_residency.tick gated before setup & onboarding ----------


def test_bug08_model_residency_tick_skips_before_setup_and_onboarding(app_db, monkeypatch):
    model_residency._reset_for_tests()
    monkeypatch.setattr(model_residency, "hardware", lambda: {"device": "cpu", "ram_gb": 12.0})
    monkeypatch.setattr(models, "primary_model", lambda: "SigLIP2-B16")
    monkeypatch.setattr(visual_model, "active_key", lambda: visual_model.DEFAULT_VISUAL_MODEL)
    loaded: list[str] = []
    monkeypatch.setattr(model_residency, "_is_loaded", lambda slot: slot in loaded)
    monkeypatch.setattr(model_residency, "_load", lambda slot: loaded.append(slot))
    monkeypatch.setattr(models, "unload_idle", lambda *a, **k: [])
    monkeypatch.setattr(visual_model, "unload_idle", lambda *a, **k: False)

    try:
        # 1) Fresh DB: auth.needs_setup() is True, onboarding_complete is None -> skipped.
        assert auth.needs_setup() is True
        model_residency.tick(now=1000.0)
        assert loaded == []

        # 2) Password set, onboarding_complete="0" -> still skipped.
        auth.set_password("test-pass-only")
        app_db.set_setting("onboarding_complete", "0")
        model_residency.tick(now=1005.0)
        assert loaded == []

        # 3) onboarding_complete="1" -> preloading proceeds.
        app_db.set_setting("onboarding_complete", "1")
        model_residency.tick(now=1010.0)
        assert loaded == ["clip"]

        # 4) Legacy upgraded library: password set, onboarding_complete is None -> proceeds.
        model_residency._reset_for_tests()
        loaded.clear()
        app_db.delete_setting("onboarding_complete")
        model_residency.tick(now=1020.0)
        assert loaded == ["clip"]
    finally:
        model_residency._reset_for_tests()


# ---------- BUG-09: axis_map.warm closes thread-local DB connection ----------


@pytest.mark.parametrize("should_raise", [False, True])
def test_bug09_axis_map_warm_closes_thread_db_connection(
    app_db, monkeypatch, should_raise
):
    def fake_library():
        db.query("SELECT 1")
        assert getattr(db._local, "conn", None) is not None
        if should_raise:
            raise RuntimeError("warm boom")
        return SimpleNamespace()

    monkeypatch.setattr(axis_map, "library", fake_library)
    observed: dict[str, object] = {}

    def runner():
        axis_map.warm()
        observed["conn_after"] = getattr(db._local, "conn", None)

    t = threading.Thread(target=runner)
    t.start()
    t.join(timeout=5)
    assert not t.is_alive()
    assert observed["conn_after"] is None


# ---------- BUG-10: APACHE_2_DATA_SOURCE_UNSTATED attention & downloads.dir_bytes ----------


def test_bug10_license_attention_and_downloads_dir_bytes_handles_disappearing_files(
    tmp_path, monkeypatch
):
    assert licenses.APACHE_2_DATA_SOURCE_UNSTATED["attention"] is True

    keep = tmp_path / "keep.bin"
    vanish = tmp_path / "vanish.incomplete"
    keep.write_bytes(b"12345")
    vanish.write_bytes(b"67890")

    orig_stat = Path.stat

    def flaky_stat(self, *args, **kwargs):
        if self.name == "vanish.incomplete":
            raise FileNotFoundError(self)
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    assert downloads.dir_bytes(tmp_path) == 5


# ---------- BUG-15 (backend): uploads.resolve_target_directory use_builtin ----------


def test_bug15_resolve_target_directory_use_builtin_overrides_custom_default(
    app_db, tmp_path
):
    custom_dir = tmp_path / "custom_uploads"
    custom_dir.mkdir()
    custom_id = app_db.execute(
        "INSERT INTO directories(path, added_at) VALUES (?,?)",
        (str(custom_dir.resolve()), app_db.now()),
    )
    uploads.set_default_directory_id(custom_id)

    assert not db.UPLOAD_DIR.exists()
    assert not app_db.query(
        "SELECT 1 FROM directories WHERE path=?", (str(db.UPLOAD_DIR.resolve()),)
    )

    # Default (use_builtin=False) still uses custom default.
    assert uploads.resolve_target_directory(None) == (custom_id, custom_dir.resolve())

    # use_builtin=True bypasses custom default and creates/registers data/uploads.
    builtin_id, builtin_path = uploads.resolve_target_directory(None, use_builtin=True)
    assert builtin_id != custom_id
    assert builtin_path == db.UPLOAD_DIR.resolve()
    assert builtin_path.is_dir()

    # Explicit directory_id still takes precedence even when use_builtin=True.
    assert uploads.resolve_target_directory(custom_id, use_builtin=True) == (
        custom_id,
        custom_dir.resolve(),
    )

"""Pure unit tests for video sampling density and adaptive probing."""
from PIL import Image, ImageDraw

from app import video


MID = {"cap_at_1h_sec": 60.0, "short_interval_sec": 4.0}


def _frames(duration, pp):
    return duration / video.effective_cap_sec(duration, pp)


def test_anchor_points():
    # 12s -> at least 3 frames (4s); 1h -> 1 frame per 60s (~60 frames)
    assert abs(video.effective_cap_sec(12, MID) - 4.0) < 1e-6
    assert abs(video.effective_cap_sec(3600, MID) - 60.0) < 1e-6
    assert video.estimated_frame_count(12, MID) >= 3


def test_density_short_higher_long_lower():
    d_short = 1 / video.effective_cap_sec(120, MID)
    d_mid = 1 / video.effective_cap_sec(600, MID)
    d_long = 1 / video.effective_cap_sec(3600, MID)
    assert d_short > d_mid > d_long
    # Total frame count still increases monotonically with duration
    assert _frames(3600, MID) > _frames(600, MID) > _frames(120, MID)


def test_clamps_outside_anchors():
    # Shorter than 12s still guarantees 3 frames; longer than 1h keeps minimum density
    assert video.estimated_frame_count(6, MID) >= 3
    assert video.effective_cap_sec(7200, MID) == video.effective_cap_sec(3600, MID)


def test_legacy_fixed_cap_fallback():
    assert video.effective_cap_sec(3600, {"frame_cap_sec": 5.0}) == 5.0
    assert video.effective_cap_sec(3600, {}) == 5.0


def test_unknown_duration_defaults_sane():
    cap = video.effective_cap_sec(None, MID)
    assert 4.0 < cap < 60.0


def test_estimate_uses_same_curve():
    est = video._duration_estimate(3600)
    assert abs(est["中"] - 60) < 2
    assert est["高"] > est["中"] > est["低"]


def test_sampling_profile_exposes_short_and_long_anchors():
    profile = video.sampling_profiles()["中"]
    by_duration = {p["duration"]: p for p in profile}
    assert by_duration[12]["frames"] >= 3
    assert by_duration[3600]["frames"] == 60


def test_sparse_timestamps_really_keep_three_frames_for_12_seconds():
    cap = video.effective_cap_sec(12, MID)
    times = video._sample_times(0, 12, cap)
    assert len(times) >= 3
    assert times == sorted(times)
    assert all(0 <= t < 12 for t in times)


def test_segments_single_span():
    # scenedetect removed: return one full span for the job to chunk
    assert video._segments("whatever.mp4", 100.0) == [(0.0, 100.0)]
    assert video._segments("whatever.mp4", 0.0) == [(0.0, 1.0)]


def _adaptive_cfg(**overrides):
    return {
        **video.DEFAULT_CONFIG,
        "adaptive_global_mad": 1.0,
        "adaptive_border_mad": 0.10,
        "adaptive_hist_distance": 1.0,
        "adaptive_max_selected_per_hour": 1000,
        **overrides,
    }


def test_adaptive_probe_can_distinguish_center_motion_from_background_change():
    base = Image.new("RGB", (160, 90), "black")
    center = base.copy()
    ImageDraw.Draw(center).rectangle((55, 25, 105, 65), fill="white")
    border = base.copy()
    ImageDraw.Draw(border).rectangle((0, 0, 159, 12), fill="white")

    center_metrics = video._probe_change(base, center)
    border_metrics = video._probe_change(base, border)

    assert center_metrics["border_mad"] == 0.0
    assert not video._probe_changed(center_metrics, _adaptive_cfg())
    assert border_metrics["border_mad"] > 0.10
    assert video._probe_changed(border_metrics, _adaptive_cfg())


def test_adaptive_stable_span_uses_a_lower_expensive_frame_density():
    still = Image.new("RGB", (32, 18), "gray")
    probes = [(float(ts), still) for ts in range(0, 121, 15)]

    selected, changes = video._adaptive_selected_times(
        probes, duration=120.0, cap=30.0, cfg=_adaptive_cfg())

    assert selected == [0.0, 60.0, 120.0]
    assert not any(row["changed"] for row in changes)


def test_adaptive_change_keeps_both_sides_of_a_viewpoint_transition():
    dark = Image.new("RGB", (32, 18), "black")
    light = Image.new("RGB", (32, 18), "white")
    probes = [(0.0, dark), (15.0, dark), (30.0, light),
              (45.0, light), (60.0, light)]
    cfg = _adaptive_cfg(adaptive_global_mad=0.20,
                        adaptive_hist_distance=0.12)

    selected, changes = video._adaptive_selected_times(
        probes, duration=60.0, cap=30.0, cfg=cfg)

    assert 15.0 in selected and 30.0 in selected
    assert sum(row["changed"] for row in changes) == 1


def test_adaptive_plan_refines_a_changed_interval_in_batched_levels(monkeypatch):
    dark = Image.new("RGB", (32, 18), "black")
    light = Image.new("RGB", (32, 18), "white")
    calls = []

    def extract(_path, times, _side, **_kwargs):
        calls.append(list(times))
        return [(ts, dark if ts < 8.0 else light) for ts in times]

    monkeypatch.setattr(video, "_extract_times_sparse", extract)
    cfg = _adaptive_cfg(adaptive_probe_interval_sec=15.0,
                        adaptive_min_interval_sec=2.0,
                        adaptive_global_mad=0.20,
                        adaptive_hist_distance=0.12)

    selected, detail = video.adaptive_sampling_plan(
        "movie.mp4", duration=30.0, cap=30.0, cfg=cfg)

    assert len(calls) > 1
    assert detail["probe_count"] > len(calls[0])
    assert detail["changed_intervals"] >= 1
    assert any(6.0 <= ts <= 10.0 for ts in selected)

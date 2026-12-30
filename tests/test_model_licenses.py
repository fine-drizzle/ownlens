"""Every downloadable model must declare licensing metadata.

Guards the required fields documented in `docs/MODEL-LICENSES.md` §4 so a new
model without license info fails here before release. License metadata flows
from the registries into API responses so users see it before enabling a model.
"""
import pytest

import app.face as face
import app.licenses as licenses
import app.nudenet as nudenet
import app.models as models
import app.ocr as ocr
import app.pose as pose
import app.pose_backends as pose_backends
import app.sam2_seg as sam2_seg
import app.visual_model as visual_model

# (human-readable name, spec dict) for every selectable/downloadable model.
ALL_MODELS = [
    *[(f"CLIP {k}", v) for k, v in models.MODEL_REGISTRY.items()],
    *[(f"DINO {k}", v) for k, v in visual_model.VISUAL_MODELS.items()],
    ("nudenet 640m", nudenet.MODEL),
    ("ocr ppocrv6 small", ocr.MODEL),
    ("sam2 person silhouettes", sam2_seg.MODEL),
]

ALL_LICENSES = [
    *[v["license"] for _, v in ALL_MODELS],
    *pose.MODEL_LICENSES.values(),
    licenses.NONCOMMERCIAL,          # face model is outside registries; exposed via status()
]


@pytest.mark.parametrize("name,spec", ALL_MODELS, ids=[n for n, _ in ALL_MODELS])
def test_every_selectable_model_declares_a_license(name, spec):
    assert "license" in spec, f"{name} 沒有授權欄位(見 docs/MODEL-LICENSES.md §4)"


def test_every_downloadable_pose_model_declares_a_license():
    """Pose detection is enabled by default, so missing its license leaves an unchecked default."""
    assert set(pose.MODEL_LICENSES) == set(pose.MODEL_URLS)


def test_the_face_model_declares_its_license_through_status(app_db):
    """Face recognition is outside registries; its license must come through status()."""
    assert face.status()["license"] == licenses.NONCOMMERCIAL  # localized() returns a copy


@pytest.mark.parametrize("license_", ALL_LICENSES)
def test_license_facts_are_shaped_for_the_ui(license_):
    """Field names are part of the frontend contract defined in app/licenses.py."""
    assert isinstance(license_["label"], str) and license_["label"]
    assert license_["commercial"] in (True, False, None)
    assert license_["caveat"] is None or isinstance(license_["caveat"], str)
    assert license_["doc"] == licenses.DOC
    # Backend computes `attention` so the frontend has no duplicate rule.
    assert license_["attention"] is licenses.needs_attention(license_)


def test_anything_not_plainly_commercial_carries_an_explanation():
    """Non-commercial or unclear licenses must explain why so users can decide."""
    for license_ in ALL_LICENSES:
        if license_["commercial"] is not True:
            assert license_["caveat"], f"{license_['label']} 沒有說明原因"


def test_needs_attention_flags_exactly_the_ones_worth_reading():
    assert licenses.needs_attention(licenses.APACHE_2) is False
    assert licenses.needs_attention(licenses.MIT) is False
    assert licenses.needs_attention(licenses.UNDECLARED) is True
    assert licenses.needs_attention(licenses.NONCOMMERCIAL) is True
    # MIT with additional author guidance: commercial, but still worth noting.
    assert licenses.needs_attention(licenses.MIT_LAION) is True
    assert licenses.needs_attention(None) is False


def test_a_model_needing_attention_is_never_downloaded_without_asking():
    """Models requiring license attention must stay off by default (no implicit download).

    Previously guarded captioning (removed in schema 25); now guards NudeNet
    (excluded from onboarding defaults) and SAM2 (explicit download only)."""
    from app import sam2_seg
    assert licenses.needs_attention(nudenet.MODEL["license"])
    # Apache-2.0 has attention=False, yet still must not be implicitly downloaded.
    assert licenses.needs_attention(sam2_seg.MODEL["license"]) is False
    assert sam2_seg.download.__doc__ and "Explicit" in sam2_seg.download.__doc__


def test_pose_backends_report_the_detector_license_too(app_db):
    """Every pose backend runs the same YOLOX detector first; report its license too."""
    for backend in pose_backends.list_backends():
        assert backend["license"] == licenses.APACHE_2_WEIGHTS_UNSTATED
        assert backend["detector"]["license"] == licenses.NONCOMMERCIAL_TRAINING_DATA


def test_the_licence_doc_lists_every_model_the_code_can_download(app_db):
    """Keep docs/MODEL-LICENSES.md in sync with every model the code can download."""
    doc = (pytest.importorskip("pathlib").Path(__file__).resolve().parent.parent
           / licenses.DOC).read_text(encoding="utf-8")
    expected = [
        *(spec["open_clip_name"] for spec in models.MODEL_REGISTRY.values()),
        *(spec["hf_id"] for spec in visual_model.VISUAL_MODELS.values()),
        sam2_seg.MODEL["hf_id"],
    ]
    missing = [name for name in expected if name not in doc]
    assert not missing, f"docs/MODEL-LICENSES.md 沒有列到:{missing}"


# Verify every picker endpoint forwards license metadata (custom dict builders
# like /api/visual/status could otherwise drop it).
def test_every_model_picker_endpoint_carries_the_license(api_client):
    def labels(items):
        return [(i.get("license") or {}).get("label") for i in items]

    onboarding = api_client.get("/api/onboarding/status").json()
    for field in ("clip_models", "dino_models"):
        got = labels(onboarding[field])
        assert got and all(got), f"/api/onboarding/status 的 {field} 少了授權:{got}"
    # The caption feature was removed in schema 25. The key survives for
    # older clients, and all([]) is vacuously true, so if a caption model
    # ever comes back without a licence this line is what catches it.
    assert onboarding["caption_models"] == []
    assert all(labels(onboarding["caption_models"]))

    clip = api_client.get("/api/models").json()
    assert all(m["info"]["license"]["label"] for m in clip)

    visual = api_client.get("/api/visual/status").json()["models"]
    got = labels(visual)
    assert got and all(got), f"/api/visual/status 少了授權:{got}"

    # Clothing no longer has its own weights (crops come from NudeNet boxes),
    # so it should not carry a second parser license.
    region_spaces = api_client.get("/api/regions/status").json().get("spaces", {})
    assert "parser" not in region_spaces.get("clothing", {})

    assert api_client.get("/api/face/status").json()["license"]["label"]

    for backend in api_client.get("/api/pose/backends").json()["backends"]:
        assert backend["license"]["label"]
        assert backend["detector"]["license"]["label"]

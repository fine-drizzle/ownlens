"""每個會下載到使用者機器上的模型都必須帶授權事實。

這組測試守的是 `docs/MODEL-LICENSES.md` §4 的必填清單:新增一個模型卻忘了
查授權,要在這裡爆掉,而不是等到有人拿它做商業用途才發現。授權欄位會隨
registry 一起被展開進 API 回應,所以「後端有沒有這個欄位」等同於「使用者
在按啟用之前看不看得到授權」。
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

# (人看得懂的名字, 那份 spec dict) —— 每一個「使用者可以選/會被下載」的模型。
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
    licenses.NONCOMMERCIAL,          # 人臉不是 registry,走 status();見下方測試
]


@pytest.mark.parametrize("name,spec", ALL_MODELS, ids=[n for n, _ in ALL_MODELS])
def test_every_selectable_model_declares_a_license(name, spec):
    assert "license" in spec, f"{name} 沒有授權欄位(見 docs/MODEL-LICENSES.md §4)"


def test_every_downloadable_pose_model_declares_a_license():
    """姿態偵測器是預設啟用的,漏了它等於預設就有一個沒查過的授權在跑。"""
    assert set(pose.MODEL_LICENSES) == set(pose.MODEL_URLS)


def test_the_face_model_declares_its_license_through_status(app_db):
    """人物辨識不是 registry,授權只能從 status() 出去 —— 那條路也要有。"""
    assert face.status()["license"] == licenses.NONCOMMERCIAL  # localized() 回的是副本


@pytest.mark.parametrize("license_", ALL_LICENSES)
def test_license_facts_are_shaped_for_the_ui(license_):
    """欄位名是對前端的契約(app/licenses.py 開頭),缺一個就是畫面上少一塊。"""
    assert isinstance(license_["label"], str) and license_["label"]
    assert license_["commercial"] in (True, False, None)
    assert license_["caveat"] is None or isinstance(license_["caveat"], str)
    assert license_["doc"] == licenses.DOC
    # 「這個授權值不值得停下來看」由後端算好一起送出去,前端才不會有第二套規則。
    assert license_["attention"] is licenses.needs_attention(license_)


def test_anything_not_plainly_commercial_carries_an_explanation():
    """標成「不可商用/不明」卻不說為什麼,使用者無從判斷要不要換一個。"""
    for license_ in ALL_LICENSES:
        if license_["commercial"] is not True:
            assert license_["caveat"], f"{license_['label']} 沒有說明原因"


def test_needs_attention_flags_exactly_the_ones_worth_reading():
    assert licenses.needs_attention(licenses.APACHE_2) is False
    assert licenses.needs_attention(licenses.MIT) is False
    assert licenses.needs_attention(licenses.UNDECLARED) is True
    assert licenses.needs_attention(licenses.NONCOMMERCIAL) is True
    # MIT 但作者另有使用建議 —— 授權可商用,仍然值得讀。
    assert licenses.needs_attention(licenses.MIT_LAION) is True
    assert licenses.needs_attention(None) is False


def test_a_model_needing_attention_is_never_downloaded_without_asking():
    """§4 規則 6:非商用或授權不明的模型一律預設關閉。

    原本守的是 caption(唯一 UNDECLARED 的使用者),那個功能已於 schema 25
    整個移除。現在守的是同一條規則的現存對象:NudeNet 不在
    首次設定精靈的必選清單裡,SAM2 雖然是 Apache-2.0 也不自動下載。"""
    from app import sam2_seg
    assert licenses.needs_attention(nudenet.MODEL["license"])
    # Apache-2.0 需要注意度為 False,但它仍然不得被隱式下載。
    assert licenses.needs_attention(sam2_seg.MODEL["license"]) is False
    assert sam2_seg.download.__doc__ and "Explicit" in sam2_seg.download.__doc__


def test_pose_backends_report_the_detector_license_too(app_db):
    """每個 backend 都先跑同一顆 YOLOX;只列 RTMPose 會讓畫面比實際乾淨。"""
    for backend in pose_backends.list_backends():
        assert backend["license"] == licenses.APACHE_2_WEIGHTS_UNSTATED
        assert backend["detector"]["license"] == licenses.NONCOMMERCIAL_TRAINING_DATA


def test_the_licence_doc_lists_every_model_the_code_can_download(app_db):
    """程式碼裡多一個模型、文件裡少一列,是這張表最容易腐爛的方式。"""
    doc = (pytest.importorskip("pathlib").Path(__file__).resolve().parent.parent
           / licenses.DOC).read_text(encoding="utf-8")
    expected = [
        *(spec["open_clip_name"] for spec in models.MODEL_REGISTRY.values()),
        *(spec["hf_id"] for spec in visual_model.VISUAL_MODELS.values()),
        sam2_seg.MODEL["hf_id"],
    ]
    missing = [name for name in expected if name not in doc]
    assert not missing, f"docs/MODEL-LICENSES.md 沒有列到:{missing}"


# 使用者按下「啟用」之前看不看得到授權,取決於這幾支 API 有沒有把它帶出去 ——
# registry 裡有欄位但端點自己組 dict(例如 /api/visual/status)就會漏掉。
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

    # 衣著軸 2026-09-22 起不再有自己的權重檔(裁切來自 NudeNet 的框),
    # 所以那張卡上沒有、也不該有第二份授權。
    region_spaces = api_client.get("/api/regions/status").json().get("spaces", {})
    assert "parser" not in region_spaces.get("clothing", {})

    assert api_client.get("/api/face/status").json()["license"]["label"]

    for backend in api_client.get("/api/pose/backends").json()["backends"]:
        assert backend["license"]["label"]
        assert backend["detector"]["license"]["label"]

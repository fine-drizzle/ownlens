"""姿態模型比較後端(app/pose_backends.py)的靜態約定。

這裡刻意不跑真的模型推論——那需要下載上百 MB 權重、而且結果本來就是拿來
給人目視判斷的,沒有可斷言的正確答案。能自動驗的是「前端照著畫不會爆」的
契約:edges 的索引不能超出 Halpe-26 的關鍵點數、backend 必須對應到 pose.py
真的存在的 variant、以及 list_backends() 的形狀。

edges 越界是這個功能最可能出現又最難目視發現的 bug:畫出來只是少一根骨頭
或連錯人,不會報錯。
"""
import app.pose as pose
import app.pose_backends as pb


def test_halpe26_edges_within_the_keypoint_count():
    flat = [i for edge in pb.EDGES_HALPE26 for i in edge]
    assert min(flat) >= 0
    assert max(flat) < pose.N_KEYPOINTS


def test_no_self_loop_or_duplicate_edges():
    assert all(a != b for a, b in pb.EDGES_HALPE26), "halpe26 has a self-loop"
    canon = {tuple(sorted(e)) for e in pb.EDGES_HALPE26}
    assert len(canon) == len(pb.EDGES_HALPE26), "halpe26 has a duplicate edge"


def test_halpe26_covers_every_keypoint():
    """26 點全部都要連到骨架上,否則前端會畫出孤立的點。"""
    used = {i for edge in pb.EDGES_HALPE26 for i in edge}
    assert used == set(range(pose.N_KEYPOINTS))


def test_backends_reference_real_model_urls():
    for spec in pb.BACKENDS.values():
        assert spec["variant"] in pose.MODEL_URLS
        assert spec["variant"] in pose.POSE_VARIANTS
    # 人框偵測器是共用的第一階段,少了它 _detect 會 KeyError。
    assert pose.DETECTOR_MODEL in pose.MODEL_URLS


def test_the_indexing_variant_is_offered_for_comparison():
    """索引用的模型必須也在比較面板裡,否則使用者沒辦法把「索引存下的骨架」
    跟「面板即時算的骨架」對起來看。"""
    variants = {spec["variant"] for spec in pb.BACKENDS.values()}
    assert str(pose.DEFAULT_CONFIG["model_variant"]) in variants


def test_list_backends_shape():
    listed = pb.list_backends()
    assert [b["id"] for b in listed] == list(pb.BACKENDS)
    for b in listed:
        # license/detector 是給 UI 的授權晶片用的:第一次點某個 backend 就會下載
        # 權重,所以授權必須跟按鈕一起出現(見 tests/test_model_licenses.py)。
        assert set(b) == {"id", "label", "installed", "license", "detector"}
        assert isinstance(b["installed"], bool)
        assert b["label"]
        assert b["license"]["label"]
        assert b["detector"]["id"] and b["detector"]["license"]["label"]

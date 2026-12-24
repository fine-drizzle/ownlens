"""模型授權事實 —— `docs/MODEL-LICENSES.md` 的程式碼對應物。

為什麼這是一個獨立模組而不是散在各 registry 裡:授權是**使用者在按下
「啟用」之前**需要知道的事,而那顆按鈕出現在四個不同的地方(首次設定精靈、
設定頁的 CLIP / DINO / 人物辨識各一段)。把事實集中在這裡,各
registry 只引用一個常數,UI 就不可能出現「有些模型標了授權、有些沒標」。

這些 dict **直接被展開進 API 回應**(`/api/models`、`/api/onboarding/status` …),
所以欄位名是對前端的契約:

    label        給人看的短標籤,直接印在晶片上("MIT"、"授權不明")
    commercial   True = 可商用 / False = 不可 / None = 無法判斷
    caveat       只有在「不是單純可以用」時才有;UI 展開後顯示的一句話
    doc          指回 docs/MODEL-LICENSES.md 的哪一節

`commercial is None`(不明)與 `False`(明確禁止)刻意分開:對使用者來說
「作者沒說」和「作者說不行」是兩件不同的事,合併成一個布林會讓前者看起來
比實際更確定。

**這不是法律意見**,查證過程與出處全部寫在 docs/MODEL-LICENSES.md。
新增模型時的必填清單見該文件 §4。
"""
from __future__ import annotations

from .i18n import N_, tr

DOC = "docs/MODEL-LICENSES.md"

MIT = {
    "label": "MIT", "commercial": True, "caveat": None, "doc": DOC,
}

APACHE_2 = {
    "label": "Apache-2.0", "commercial": True, "caveat": None, "doc": DOC,
}

# LAION 的 model card 建議「任何已部署的用途都在範圍之外」,並把監控與人臉
# 辨識列為永遠不適用。那是作者的使用建議,不是 MIT 授權書裡的條件 —— 兩者
# 都照實說,不幫使用者選一邊。
MIT_LAION = {
    "label": "MIT", "commercial": True,
    "caveat": N_("授權是 MIT(無使用領域限制),但作者在 model card 建議不要用於"
                 "已部署的用途,並且永遠不要用於監控或人臉辨識。"),
    "doc": DOC,
}

# MMPose 只說「本專案以 Apache 2.0 釋出」,沒有區分程式碼與權重,
# download.openmmlab.com 也沒有另外的條款頁。
APACHE_2_WEIGHTS_UNSTATED = {
    "label": N_("Apache-2.0（權重未另外宣告）"), "commercial": True,
    "caveat": N_("上游只宣告整個專案是 Apache-2.0,沒有區分程式碼與權重。"
                 "訓練資料混合了七個資料集,其中只有 COCO 的標註授權可以確認。"),
    "doc": DOC,
}

# ⚠️ 預設啟用的路徑。YOLOX 偵測器訓練自 Human-Art,該資料集明確只授權非商業
# 用途。資料集限制是否傳遞到訓練出來的權重法律上未有定論,但曝險是真的。
NONCOMMERCIAL_TRAINING_DATA = {
    "label": N_("權重訓練自非商用資料集"), "commercial": False,
    "caveat": N_("程式碼是 Apache-2.0,但這份權重訓練自 Human-Art,而該資料集"
                 "只授權非商業用途。限制是否傳遞到權重法律上未有定論;商業情境"
                 "應改用其他偵測器或自行確認。"),
    "doc": DOC,
}

NONCOMMERCIAL = {
    "label": N_("僅限非商業研究"), "commercial": False,
    "caveat": N_("上游 README 明確寫明所提供的預訓練模型僅供非商業研究用途,"
                 "包含自動下載與手動下載的模型。商業使用需另外向 InsightFace "
                 "取得授權。"),
    "doc": DOC,
}

# model card 是一份未填寫的範本:授權欄 [More Information Needed]、沒有宣告
# base model、訓練資料未知。沒有宣告授權即適用預設著作權 —— 上游 Florence-2
# 的 MIT 不會自動流到作者從未授權的微調版本。
# 目前沒有任何 registry 用到它:唯一的使用者是 Florence NSFW checkpoint,
# 而 caption 功能已於 2026-09-23 整個移除(schema 25)。保留這個常數是因為
# 「作者沒宣告授權」這個狀態的措辭與 `commercial=None` 的語意不該由下一個
# 遇到它的人重新發明;docs/MODEL-LICENSES.md §1.3 仍然引用這段文字。
UNDECLARED = {
    "label": N_("授權不明"), "commercial": None,
    "caveat": N_("這個 checkpoint 沒有宣告任何授權,也沒有宣告 base model 或訓練"
                 "資料。沒有宣告授權即適用預設著作權,也就是並沒有人授予你使用它"
                 "的權利;上游 Florence-2 的 MIT 不會自動流到它。"),
    "doc": DOC,
}

# 兒童照片判斷用的臉部年齡分類器:模型與資料集都宣告 Apache-2.0,但資料集
# 沒有說明照片從哪裡來(常見的年齡資料集如 UTKFace 只授權非商業研究)。
APACHE_2_DATA_SOURCE_UNSTATED = {
    "label": N_("Apache-2.0（訓練資料來源未說明）"), "commercial": True,
    "caveat": N_("模型與訓練資料集都宣告 Apache-2.0,但資料集沒有說明照片的來源;"
                 "若來源是只授權非商業研究的年齡資料集,限制是否傳遞到權重法律上未有定論。"),
    "doc": DOC,
}

# NudeNet 640m:模型檔自己的 metadata 寫著「AGPL-3.0 License」(Ultralytics 匯出時
# 烙進去的),repo 的 LICENSE 也是 AGPL-3.0;權重的訓練資料與標註來源沒有公開。
# 本專案沒有用上游任何程式碼(推論是自己用 onnxruntime 寫的),權重由使用者自己
# 下載、預設關閉。AGPL 對「只在本機跑的權重」到底要求什麼,法律上沒有定論 ——
# 這裡只照實標,不代為解釋。
AGPL_3_WEIGHTS = {
    "label": N_("AGPL-3.0(權重 metadata 自述)"), "commercial": None,
    "caveat": N_("模型檔 metadata 與上游 repo 都是 AGPL-3.0;訓練資料未公開。"
                 "AGPL 對本機推論用的權重有何要求並無定論,商業情境請自行確認。"
                 "本專案不散布此權重,預設關閉,僅在你手動下載後用於裸露篩選。"),
    "doc": DOC,
}


def localized(license_: dict | None) -> dict | None:
    """授權事實的副本,``label`` 與 ``caveat`` 翻成目前的語言。

    上面的 dict 是模組層級常數(import 時還不知道語言),只存原文;送進 API 回應之前
    過這一關。其餘欄位(commercial、doc、attention …)原樣保留。
    """
    if not license_:
        return license_
    out = dict(license_)
    for field in ("label", "caveat"):
        if out.get(field):
            out[field] = tr(out[field])
    return out


def localized_spec(spec: dict) -> dict:
    """模型 spec(registry 的一列)的副本:``note`` 與 ``license`` 翻成目前的語言。"""
    out = dict(spec)
    if out.get("note"):
        out["note"] = tr(out["note"])
    if "license" in out:
        out["license"] = localized(out["license"])
    return out


def needs_attention(license_: dict | None) -> bool:
    """UI 是否應該把這個授權標成需要注意(而不是安靜地印個標籤)。

    判斷刻意放在後端:同一條規則要用在四個畫面上,寫在前端就會有四份。
    """
    if not license_:
        return False
    return (license_.get("commercial") is not True
            or bool(license_.get("caveat")))


# 把判斷結果直接烙在事實上,讓它跟著 spec 一起被展開進 API 回應 —— 前端就不必
# 重寫一次規則(見上面 needs_attention 的註解:四個畫面不該有四套判斷)。
# 在這裡算而不是寫死在每個 dict 裡,是為了規則改了以後不會有人忘了同步。
for _license in (MIT, APACHE_2, MIT_LAION, APACHE_2_WEIGHTS_UNSTATED,
                 NONCOMMERCIAL_TRAINING_DATA, NONCOMMERCIAL, UNDECLARED,
                 AGPL_3_WEIGHTS):
    _license["attention"] = needs_attention(_license)
del _license

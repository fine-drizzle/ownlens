"""Model licence facts — code counterpart of `docs/MODEL-LICENSES.md`.

Kept in a single module rather than scattered across registries because users
need to see licensing **before clicking Enable**, and that button appears in
four places (onboarding wizard plus the CLIP / DINO / face settings sections).
Centralising facts here so every registry references one constant prevents the
UI from showing licences for some models and omitting them for others.

These dicts are **expanded directly into API responses** (``/api/models``,
``/api/onboarding/status``, etc.), so field names form the frontend contract:

    label        Short display label shown on chips (e.g. "MIT", "Unknown licence")
    commercial   True = commercial OK / False = prohibited / None = unknown
    caveat       Present only when use is not unconditional; shown when expanded in UI
    doc          Section reference in docs/MODEL-LICENSES.md

``commercial is None`` (unknown) and ``False`` (explicitly prohibited) are kept
distinct: "the author did not state a licence" and "the author disallowed
commercial use" mean different things, and collapsing them into a boolean would
make the former look more certain than it is.

**This is not legal advice.** Verification notes and sources live in
docs/MODEL-LICENSES.md; see §4 there for the checklist when adding a model.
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

# LAION's model card recommends against any deployed use and lists surveillance
# and facial recognition as never in scope. That is the authors' usage guidance,
# not a restriction in the MIT licence — state both factually without choosing a side.
MIT_LAION = {
    "label": "MIT", "commercial": True,
    "caveat": N_("授權是 MIT(無使用領域限制),但作者在 model card 建議不要用於"
                 "已部署的用途,並且永遠不要用於監控或人臉辨識。"),
    "doc": DOC,
}

# MMPose only states "released under Apache 2.0" without distinguishing code vs
# weights, and download.openmmlab.com provides no separate terms page.
APACHE_2_WEIGHTS_UNSTATED = {
    "label": N_("Apache-2.0（權重未另外宣告）"), "commercial": True,
    "caveat": N_("上游只宣告整個專案是 Apache-2.0,沒有區分程式碼與權重。"
                 "訓練資料混合了七個資料集,其中只有 COCO 的標註授權可以確認。"),
    "doc": DOC,
}

# Default-enabled path. The YOLOX detector is trained on Human-Art, which is
# explicitly restricted to non-commercial use. Whether dataset restrictions
# propagate to trained weights is legally unsettled, but the exposure is real.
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

# The model card is an unfilled template: licence field says [More Information Needed],
# no base model is declared, and training data is unknown. Without a declared licence
# default copyright applies — upstream Florence-2's MIT licence does not flow to an
# unlicensed fine-tune.
# Currently unused by any registry (its only consumer was the removed Florence NSFW
# caption checkpoint). Kept so the phrasing and `commercial=None` semantics do not
# have to be reinvented if encountered again; docs/MODEL-LICENSES.md §1.3 still cites it.
UNDECLARED = {
    "label": N_("授權不明"), "commercial": None,
    "caveat": N_("這個 checkpoint 沒有宣告任何授權,也沒有宣告 base model 或訓練"
                 "資料。沒有宣告授權即適用預設著作權,也就是並沒有人授予你使用它"
                 "的權利;上游 Florence-2 的 MIT 不會自動流到它。"),
    "doc": DOC,
}

# Face age classifier for minor guarding: both model and dataset declare Apache-2.0,
# but the dataset does not disclose image sources (common age datasets such as UTKFace
# are restricted to non-commercial research).
APACHE_2_DATA_SOURCE_UNSTATED = {
    "label": N_("Apache-2.0（訓練資料來源未說明）"), "commercial": True,
    "caveat": N_("模型與訓練資料集都宣告 Apache-2.0,但資料集沒有說明照片的來源;"
                 "若來源是只授權非商業研究的年齡資料集,限制是否傳遞到權重法律上未有定論。"),
    "doc": DOC,
}

# NudeNet 640m: the weights file metadata and repo LICENSE both state AGPL-3.0;
# training data and annotation sources are unpublished. This app uses no upstream
# code (inference runs via our own onnxruntime wrapper), and weights are downloaded
# by the user and disabled by default. What AGPL requires of locally executed
# weights is legally unsettled — label it factually without interpreting it.
AGPL_3_WEIGHTS = {
    "label": N_("AGPL-3.0(權重 metadata 自述)"), "commercial": None,
    "caveat": N_("模型檔 metadata 與上游 repo 都是 AGPL-3.0;訓練資料未公開。"
                 "AGPL 對本機推論用的權重有何要求並無定論,商業情境請自行確認。"
                 "本專案不散布此權重,預設關閉,僅在你手動下載後用於裸露篩選。"),
    "doc": DOC,
}


def localized(license_: dict | None) -> dict | None:
    """Copy of a licence fact with ``label`` and ``caveat`` translated into the current language.

    The module-level dicts store source strings (language is unknown at import time);
    pass them through here before sending in an API response. Other fields remain as-is.
    """
    if not license_:
        return license_
    out = dict(license_)
    for field in ("label", "caveat"):
        if out.get(field):
            out[field] = tr(out[field])
    return out


def localized_spec(spec: dict) -> dict:
    """Copy of a model spec (registry row) with ``note`` and ``license`` translated."""
    out = dict(spec)
    if out.get("note"):
        out["note"] = tr(out["note"])
    if "license" in out:
        out["license"] = localized(out["license"])
    return out


def needs_attention(license_: dict | None) -> bool:
    """Whether the UI should highlight this licence as requiring attention.

    Kept on the backend so all four screens share a single rule.
    """
    if not license_:
        return False
    return (license_.get("commercial") is not True
            or bool(license_.get("caveat")))


# Stamp the flag directly onto each fact dict so it ships with every spec in API
# responses without duplicating the rule in frontend code. Computed here rather
# than hardcoded per dict so future rule changes stay in sync.
for _license in (MIT, APACHE_2, MIT_LAION, APACHE_2_WEIGHTS_UNSTATED,
                 NONCOMMERCIAL_TRAINING_DATA, NONCOMMERCIAL, UNDECLARED,
                 APACHE_2_DATA_SOURCE_UNSTATED, AGPL_3_WEIGHTS):
    _license["attention"] = needs_attention(_license)
del _license

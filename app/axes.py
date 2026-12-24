"""Declarative Axis Registry — single source of truth for visual similarity axes.

Visual neighborhood, composition search, and region indexing all slice the
same set of axes in different ways. Defining each axis once here lets
``regions.py``, ``search.py``, and ``composition.py`` derive their compatibility
constants without drifting out of sync.
"""
from __future__ import annotations

from dataclasses import dataclass

from .i18n import N_


@dataclass(frozen=True, slots=True)
class AxisSpec:
    name: str
    noun: str
    in_neighborhood: bool = False
    in_composition: bool = False
    composition_role: str | None = None  # "media" | "subject" | "face" | None
    composition_order: int = 99
    is_region_axis: bool = False
    is_sam2: bool = False
    mark_column: str | None = None
    reach_noun: str | None = None
    reach_none: str | None = None
    reach_reason: str | None = None
    dino_free: bool = False
    frame_capable_always: bool = False
    video_frame_axis: bool = False
    video_frame_order: int = 99
    video_frame_sam2: bool = False


AXIS_REGISTRY: dict[str, AxisSpec] = {
    "overall": AxisSpec(
        name="overall",
        noun=N_("整體"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="media",
        composition_order=0,
        frame_capable_always=True,
    ),
    "pose": AxisSpec(
        name="pose",
        noun=N_("姿勢"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="subject",
        composition_order=3,
        frame_capable_always=True,
    ),
    "scene": AxisSpec(
        name="scene",
        noun=N_("場景"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="media",
        composition_order=1,
        is_region_axis=True,
        mark_column="scene_indexed_at",
        reach_noun=N_("場景"),
        reach_none=N_("可分離的背景(人物以外的畫面)"),
        reach_reason=N_("多數照片被人物填滿"),
        video_frame_axis=True,
        video_frame_order=0,
    ),
    "person": AxisSpec(
        name="person",
        noun=N_("人物"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="face",
        composition_order=4,
        frame_capable_always=True,
    ),
    "clothing": AxisSpec(
        name="clothing",
        noun=N_("衣著"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="subject",
        composition_order=2,
        is_region_axis=True,
        mark_column="cloth_indexed_at",
        reach_noun=N_("衣著"),
        reach_none=N_("可用的衣著裁切"),
        reach_reason=N_("多數照片裁不出夠大的上下半身"),
        video_frame_axis=True,
        video_frame_order=2,
    ),
    "interaction": AxisSpec(
        name="interaction",
        noun=N_("互動"),
        in_neighborhood=True,
        in_composition=False,
        is_region_axis=True,
        mark_column="pair_indexed_at",
        reach_noun=N_("互動"),
        reach_none=N_("兩個靠得夠近的人"),
        reach_reason=N_("多數照片只有一個人"),
    ),
    "exposure": AxisSpec(
        name="exposure",
        noun=N_("穿著程度"),
        in_neighborhood=True,
        in_composition=True,
        composition_role="subject",
        composition_order=5,
        is_region_axis=True,
        mark_column="cover_indexed_at",
        reach_noun=N_("穿著程度"),
        reach_none=N_("量得到的身體區域"),
        reach_reason=N_("多數照片的人太小或只有半身"),
        dino_free=True,
        video_frame_axis=True,
        video_frame_order=1,
    ),
    "scene_sam2": AxisSpec(
        name="scene_sam2",
        noun=N_("場景(SAM2 輪廓版)"),
        is_region_axis=True,
        is_sam2=True,
        mark_column="scene_sam2_indexed_at",
        reach_noun=N_("場景(SAM2 輪廓版)"),
        reach_none=N_("可分離的背景(人物輪廓以外的畫面)"),
        reach_reason=N_("多數照片被人物填滿"),
        video_frame_sam2=True,
    ),
    "clothing_sam2": AxisSpec(
        name="clothing_sam2",
        noun=N_("衣著(SAM2 輪廓版)"),
        is_region_axis=True,
        is_sam2=True,
        mark_column="cloth_sam2_indexed_at",
        reach_noun=N_("衣著(SAM2 輪廓版)"),
        reach_none=N_("可信的衣著區域"),
        reach_reason=N_("輪廓未通過品質檢查、或衣物框裡屬於這個人的像素太少"),
        video_frame_sam2=True,
    ),
    "exposure_sam2": AxisSpec(
        name="exposure_sam2",
        noun=N_("穿著程度(SAM2 輪廓版)"),
        is_region_axis=True,
        is_sam2=True,
        mark_column="cover_sam2_indexed_at",
        reach_noun=N_("穿著程度(SAM2 輪廓版)"),
        reach_none=N_("量得到的軀幹或臀腿"),
        reach_reason=N_("多數照片的人太小、只有半身,或輪廓未通過品質檢查"),
        dino_free=True,
        video_frame_sam2=True,
    ),
}


def neighborhood_axes() -> tuple[str, ...]:
    return tuple(name for name, spec in AXIS_REGISTRY.items() if spec.in_neighborhood)


def axis_nouns(*, neighborhood_only: bool = True) -> dict[str, str]:
    return {
        name: spec.noun
        for name, spec in AXIS_REGISTRY.items()
        if not neighborhood_only or spec.in_neighborhood
    }


def frame_capable_always() -> tuple[str, ...]:
    return tuple(name for name, spec in AXIS_REGISTRY.items() if spec.frame_capable_always)


def composition_axes(*, role: str | None = None) -> tuple[str, ...]:
    specs = [
        spec for spec in AXIS_REGISTRY.values()
        if spec.in_composition and (role is None or spec.composition_role == role)
    ]
    specs.sort(key=lambda s: s.composition_order)
    return tuple(spec.name for spec in specs)


def region_axes(*, sam2: bool | None = None) -> tuple[str, ...]:
    return tuple(
        name for name, spec in AXIS_REGISTRY.items()
        if spec.is_region_axis and (sam2 is None or spec.is_sam2 == sam2)
    )


def region_mark_columns() -> dict[str, str]:
    return {
        name: spec.mark_column
        for name, spec in AXIS_REGISTRY.items()
        if spec.is_region_axis and spec.mark_column is not None
    }


def region_reach_wording() -> dict[str, dict[str, str]]:
    return {
        name: {
            "noun": spec.reach_noun or spec.noun,
            "none": spec.reach_none or "",
            "reason": spec.reach_reason or "",
        }
        for name, spec in AXIS_REGISTRY.items()
        if spec.is_region_axis
    }


def dino_free_axes(*, video_only: bool = False) -> tuple[str, ...]:
    return tuple(
        name for name, spec in AXIS_REGISTRY.items()
        if spec.is_region_axis and spec.dino_free
        and (not video_only or spec.video_frame_axis or spec.video_frame_sam2)
    )


def video_frame_axes(*, sam2: bool = False) -> tuple[str, ...]:
    if sam2:
        return tuple(name for name, spec in AXIS_REGISTRY.items() if spec.video_frame_sam2)
    specs = [spec for spec in AXIS_REGISTRY.values() if spec.video_frame_axis]
    specs.sort(key=lambda s: s.video_frame_order)
    return tuple(spec.name for spec in specs)

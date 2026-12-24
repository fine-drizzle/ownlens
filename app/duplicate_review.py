"""Conservative review data for duplicate cleanup.

Visual duplicate groups are useful for finding related images, but they can
contain resized, recompressed, edited, or transitively connected variants.
This module keeps those groups for review and separately identifies only
clusters whose stored content hashes match exactly. Listing reads stored
hashes; an explicit bulk cleanup rehashes only the selected original files.
"""
from __future__ import annotations

from pathlib import Path

from . import db, hashing, i18n, search, trash as trash_mod, util


def list_groups() -> dict:
    """Return review groups and their same-content-hash clusters.

    ``exact_clusters`` preserves the ordering from ``search.duplicate_groups``;
    that function places the preferred image first, so each cluster's first id
    is the default keeper. Hash values are used for classification only and are
    not returned to the client.
    """
    groups = search.duplicate_groups()
    all_ids = [image_id for group in groups for image_id in group]
    meta = util.hydrate_image_meta(all_ids, "id, path, width, height, size, content_hash")

    reviewed = []
    for group in groups:
        items = []
        hash_members: dict[str, list[int]] = {}
        hashes = []
        for image_id in group:
            row = meta.get(image_id)
            if row is None:
                continue
            path = row["path"] or ""
            items.append({
                "id": row["id"],
                "path": path,
                "name": util.basename(path),
                "width": row["width"],
                "height": row["height"],
                "size": row["size"],
            })
            content_hash = row["content_hash"]
            hashes.append(content_hash)
            if content_hash:
                hash_members.setdefault(content_hash, []).append(row["id"])

        if len(items) < 2:
            continue
        exact_clusters = [members for members in hash_members.values()
                          if len(members) > 1]
        is_exact_group = (len(hashes) == len(items) and bool(hashes[0])
                          and all(value == hashes[0] for value in hashes))
        reviewed.append({
            "classification": "exact" if is_exact_group else "similar",
            "items": items,
            "exact_clusters": exact_clusters,
        })
    return {"groups": reviewed}


def trash_exact_copies(groups: list[dict], *, include_undo: bool = False) -> dict:
    """Rehash requested copies and move only current exact matches to trash.

    The request comes from the review UI, but the server independently checks
    every keeper/copy pair against current file bytes. Database hashes only
    decide which groups are shown; they are not trusted for this destructive
    operation.
    """
    specs: dict[int, tuple[int | None, bool]] = {}
    requested: list[int] = []
    keepers: set[int] = set()
    for group in groups or []:
        keeper_id = group.get("keeper_id")
        if isinstance(keeper_id, int):
            keepers.add(keeper_id)
        for copy_id in group.get("copy_ids") or []:
            if not isinstance(copy_id, int):
                continue
            requested.append(copy_id)
            if copy_id in specs:
                _previous_keeper, _ambiguous = specs[copy_id]
                specs[copy_id] = (_previous_keeper, True)
            else:
                specs[copy_id] = (keeper_id if isinstance(keeper_id, int) else None, False)

    # Treat repeated candidates as failures instead of silently letting request
    # ordering decide which keeper authorizes their deletion.
    requested = list(dict.fromkeys(requested))
    all_ids = list(dict.fromkeys([*keepers, *requested]))
    rows_by_id = util.hydrate_image_meta(all_ids, "id, path, missing", where="")

    # Hash each selected file at most once for this request. This keeps work
    # proportional to the user's cleanup action, never to the review listing.
    hash_cache: dict[int, tuple[str | None, str | None]] = {}

    def fresh_hash(image_id: int) -> tuple[str | None, str | None]:
        if image_id in hash_cache:
            return hash_cache[image_id]
        row = rows_by_id.get(image_id)
        if row is None or row["missing"] or not row["path"]:
            result = (None, "missing")
        else:
            path = Path(row["path"])
            try:
                before = path.stat()
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                digest = hashing.content_hash(path)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    result = (None, "changed")
                else:
                    result = (digest, None)
            except FileNotFoundError:
                result = (None, "missing")
            except Exception as exc:
                result = (None, str(exc))
        hash_cache[image_id] = result
        return result

    failed: list[dict] = []
    verified: list[int] = []
    for copy_id in requested:
        keeper_id, ambiguous = specs[copy_id]
        if ambiguous:
            failed.append({"id": copy_id,
                           "error": i18n.tr("候選項目在批次中重複，未移除")})
            continue
        if copy_id in keepers:
            failed.append({"id": copy_id,
                           "error": i18n.tr("此項目目前是保留項目，未移除")})
            continue
        if keeper_id is None:
            failed.append({"id": copy_id,
                           "error": i18n.tr("項目已不在圖庫或檔案不存在，未移除")})
            continue

        keeper_hash, keeper_error = fresh_hash(keeper_id)
        copy_hash, copy_error = fresh_hash(copy_id)
        if keeper_error == "missing" or copy_error == "missing":
            failed.append({"id": copy_id,
                           "error": i18n.tr("項目已不在圖庫或檔案不存在，未移除")})
            continue
        if keeper_error == "changed" or copy_error == "changed":
            failed.append({"id": copy_id,
                           "error": i18n.tr("檔案在驗證期間發生變更，未移除")})
            continue
        if keeper_error:
            failed.append({
                "id": copy_id,
                "error": i18n.tr("無法讀取保留檔案進行驗證：{reason}",
                                 reason=keeper_error),
            })
            continue
        if copy_error:
            failed.append({
                "id": copy_id,
                "error": i18n.tr("無法讀取候選檔案進行驗證：{reason}",
                                 reason=copy_error),
            })
            continue
        if not keeper_hash or copy_hash != keeper_hash:
            failed.append({"id": copy_id,
                           "error": i18n.tr("檔案內容目前與保留項目不同，未移除")})
            continue
        verified.append(copy_id)

    result = trash_mod.trash_images(verified, include_undo=include_undo)
    return {
        **result,
        "requested": requested,
        "requested_count": len(requested),
        "failed": [*failed, *result["failed"]],
    }

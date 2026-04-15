"""Unify image IDs in a target COCO JSON to match a base/canonical COCO JSON."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any


def _key_from_filename(file_name: str, mode: str, case_insensitive: bool) -> str:
    fn = file_name or ""
    if mode == "basename":
        fn = os.path.basename(fn)
    elif mode == "stem":
        fn = os.path.splitext(os.path.basename(fn))[0]
    return fn.lower() if case_insensitive else fn


def _index_base_images(
    base_coco: dict[str, Any], match_by: str, case_insensitive: bool
) -> dict[str, dict]:
    index: dict[str, dict] = {}
    dup_keys: dict[str, list] = defaultdict(list)
    for im in base_coco.get("images", []):
        k = _key_from_filename(im.get("file_name", ""), match_by, case_insensitive)
        if k in index:
            dup_keys[k].append(im.get("id"))
        else:
            index[k] = {
                "id": im["id"],
                "file_name": im.get("file_name", ""),
                "width": im.get("width"),
                "height": im.get("height"),
            }
    if dup_keys:
        print(
            f"[warn] Base JSON has duplicate keys for {len(dup_keys)} images "
            f"(match_by='{match_by}'). Using first occurrence."
        )
    return index


def align_to_base(
    base_coco: dict[str, Any],
    target_coco: dict[str, Any],
    *,
    match_by: str = "basename",
    case_insensitive: bool = True,
    append_unmatched: bool = False,
    sync_size: bool = False,
    reassign_ann_ids: bool = True,
) -> dict[str, Any]:
    """Remap image IDs in *target_coco* to match *base_coco*, using file_name matching.

    Returns a new COCO dict with remapped IDs.
    """
    base_index = _index_base_images(base_coco, match_by, case_insensitive)
    base_ids = {im["id"] for im in base_coco.get("images", [])}
    next_img_id = (max(base_ids) + 1) if base_ids else 1

    old_to_new: dict[int, int] = {}
    used_base_ids: set[int] = set()
    new_images: list[dict] = []
    matched = dropped = appended = dup_target = 0

    for im in target_coco.get("images", []):
        old_id = im["id"]
        key = _key_from_filename(im.get("file_name", ""), match_by, case_insensitive)

        if key in base_index:
            base_entry = base_index[key]
            new_id = base_entry["id"]
            if new_id in used_base_ids:
                dup_target += 1
                continue

            im_new = dict(im)
            im_new["id"] = new_id
            im_new["file_name"] = base_entry["file_name"]
            if sync_size:
                if base_entry.get("width") is not None:
                    im_new["width"] = base_entry["width"]
                if base_entry.get("height") is not None:
                    im_new["height"] = base_entry["height"]

            old_to_new[old_id] = new_id
            used_base_ids.add(new_id)
            new_images.append(im_new)
            matched += 1
        else:
            if append_unmatched:
                new_id = next_img_id
                next_img_id += 1
                im_new = dict(im)
                im_new["id"] = new_id
                old_to_new[old_id] = new_id
                new_images.append(im_new)
                appended += 1
            else:
                dropped += 1

    new_annotations = []
    for a in target_coco.get("annotations", []):
        if a.get("image_id") in old_to_new:
            a2 = dict(a)
            a2["image_id"] = old_to_new[a["image_id"]]
            new_annotations.append(a2)

    if reassign_ann_ids:
        for i, a in enumerate(new_annotations, start=1):
            a["id"] = i

    out = dict(target_coco)
    out["images"] = new_images
    out["annotations"] = new_annotations

    print(
        f"[done] Matched: {matched} | Dropped: {dropped} | "
        f"Appended: {appended} | Dup collisions: {dup_target}"
    )
    print(f"[done] Annotations kept: {len(new_annotations)} (reassign_ids={reassign_ann_ids})")
    return out

"""Merge two COCO annotation files into one."""

from __future__ import annotations

from typing import Any


def merge_coco(
    coco1: dict[str, Any],
    coco2: dict[str, Any],
) -> dict[str, Any]:
    """Merge two COCO dicts, deduplicating images by file_name and
    unifying category IDs by name.

    Returns a new COCO dict with merged images, annotations, and categories.
    """
    merged: dict[str, Any] = {"images": [], "annotations": [], "categories": []}

    # Unify categories by name
    cat_name_to_id: dict[str, int] = {}
    next_cat_id = 1
    for coco in (coco1, coco2):
        for cat in coco.get("categories", []):
            if cat["name"] not in cat_name_to_id:
                cat_name_to_id[cat["name"]] = next_cat_id
                merged["categories"].append(
                    {
                        "id": next_cat_id,
                        "name": cat["name"],
                        "supercategory": cat.get("supercategory", ""),
                    }
                )
                next_cat_id += 1

    # Merge images (deduplicate by file_name)
    img_fname_to_id: dict[str, int] = {}
    next_img_id = 1
    for coco in (coco1, coco2):
        for img in coco.get("images", []):
            if img["file_name"] not in img_fname_to_id:
                img_fname_to_id[img["file_name"]] = next_img_id
                new_img = dict(img)
                new_img["id"] = next_img_id
                merged["images"].append(new_img)
                next_img_id += 1

    # Merge annotations with remapped IDs
    next_ann_id = 1
    for coco in (coco1, coco2):
        imgid_to_fname = {img["id"]: img["file_name"] for img in coco.get("images", [])}
        catid_to_name = {cat["id"]: cat["name"] for cat in coco.get("categories", [])}

        for ann in coco.get("annotations", []):
            fname = imgid_to_fname.get(ann["image_id"])
            cname = catid_to_name.get(ann["category_id"])
            if fname is None or cname is None:
                continue
            new_ann = dict(ann)
            new_ann["image_id"] = img_fname_to_id[fname]
            new_ann["category_id"] = cat_name_to_id[cname]
            new_ann["id"] = next_ann_id
            next_ann_id += 1
            merged["annotations"].append(new_ann)

    return merged

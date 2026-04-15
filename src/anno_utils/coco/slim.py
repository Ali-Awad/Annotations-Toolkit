"""Slim a COCO JSON to a minimal schema, dropping unneeded fields."""

from __future__ import annotations

from typing import Any


def _slim_items(items: list[dict], keep_fields: set[str]) -> list[dict]:
    return [{k: obj[k] for k in keep_fields if k in obj} for obj in items]


def _round_bbox(b: list, nd: int | None) -> list[float]:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return b
    if nd is None:
        return [float(v) for v in b]
    return [round(float(v), nd) for v in b]


def slim_coco(
    coco: dict[str, Any],
    *,
    keep_image_size: bool = False,
    keep_segmentation: bool = False,
    keep_iscrowd: bool = False,
    keep_area: bool = False,
    keep_keypoints: bool = False,
    keep_supercategory: bool = False,
    keep_skeleton: bool = False,
    extra_image_fields: list[str] | None = None,
    extra_annotation_fields: list[str] | None = None,
    extra_category_fields: list[str] | None = None,
    round_bbox: int | None = None,
    drop_empty_images: bool = False,
    drop_unused_categories: bool = False,
) -> dict[str, Any]:
    """Return a new COCO dict with only the requested fields."""
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    keep_img = {"id", "file_name"}
    if keep_image_size:
        keep_img |= {"width", "height"}
    if extra_image_fields:
        keep_img |= set(extra_image_fields)

    keep_ann = {"id", "image_id", "category_id", "bbox"}
    if keep_segmentation:
        keep_ann.add("segmentation")
    if keep_iscrowd:
        keep_ann.add("iscrowd")
    if keep_area:
        keep_ann.add("area")
    if keep_keypoints:
        keep_ann |= {"keypoints", "num_keypoints"}
    if extra_annotation_fields:
        keep_ann |= set(extra_annotation_fields)

    keep_cat = {"id", "name"}
    if keep_supercategory:
        keep_cat.add("supercategory")
    if keep_keypoints:
        keep_cat.add("keypoints")
    if keep_skeleton:
        keep_cat.add("skeleton")
    if extra_category_fields:
        keep_cat |= set(extra_category_fields)

    images_slim = _slim_items(images, keep_img)
    annotations_slim = _slim_items(annotations, keep_ann)

    if "bbox" in keep_ann and round_bbox is not None:
        for a in annotations_slim:
            if "bbox" in a:
                a["bbox"] = _round_bbox(a["bbox"], round_bbox)
    categories_slim = _slim_items(categories, keep_cat)

    if drop_empty_images:
        kept_img_ids = {a["image_id"] for a in annotations_slim}
        images_slim = [im for im in images_slim if im.get("id") in kept_img_ids]

    if drop_unused_categories:
        used_cat_ids = {a["category_id"] for a in annotations_slim}
        categories_slim = [c for c in categories_slim if c.get("id") in used_cat_ids]

    return {
        "images": images_slim,
        "annotations": annotations_slim,
        "categories": categories_slim,
    }

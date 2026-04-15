"""Filter COCO images by annotation count."""

from __future__ import annotations

from collections import Counter
from typing import Any


def filter_by_max_boxes(
    coco: dict[str, Any],
    max_boxes: int,
) -> dict[str, Any]:
    """Remove images (and their annotations) that exceed *max_boxes* annotations.

    Returns a new COCO dict with the filtered results.
    """
    ann_counts: Counter[int] = Counter()
    for a in coco.get("annotations", []):
        ann_counts[a["image_id"]] += 1

    keep_ids = {iid for iid, cnt in ann_counts.items() if cnt <= max_boxes}
    keep_ids |= {
        im["id"] for im in coco.get("images", []) if im["id"] not in ann_counts
    }

    dropped_imgs = sum(
        1 for im in coco.get("images", []) if im["id"] not in keep_ids
    )
    new_images = [im for im in coco.get("images", []) if im["id"] in keep_ids]
    new_annotations = [a for a in coco.get("annotations", []) if a["image_id"] in keep_ids]
    dropped_anns = len(coco.get("annotations", [])) - len(new_annotations)

    out = dict(coco)
    out["images"] = new_images
    out["annotations"] = new_annotations

    print(
        f"[done] Kept {len(new_images)} images, dropped {dropped_imgs} "
        f"(>{max_boxes} boxes)"
    )
    print(f"[done] Annotations kept: {len(new_annotations)}, dropped: {dropped_anns}")
    print(f"[done] Result: {len(new_images)} images, {len(new_annotations)} instances")
    return out

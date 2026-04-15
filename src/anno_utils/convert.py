"""Convert between COCO and YOLO annotation formats."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from anno_utils.io import load_coco


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(v, hi))


def coco_to_yolo(
    coco_json: str,
    output_dir: str,
    *,
    use_segments: bool = False,
    clamp: bool = True,
) -> int:
    """Convert a COCO JSON to YOLO txt label files.

    Each image gets a .txt file with lines: <class_idx> <xc> <yc> <w> <h>
    where class_idx is 0-based (category list order), coords are normalized.

    Returns number of label files written.
    """
    coco = load_coco(coco_json)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    cat_id_to_idx = {cat["id"]: idx for idx, cat in enumerate(categories)}

    id2img = {im["id"]: im for im in images}
    anns_by_img: dict[int, list] = defaultdict(list)
    for ann in annotations:
        anns_by_img[ann["image_id"]].append(ann)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for im in images:
        img_id = im["id"]
        w, h = im["width"], im["height"]
        stem = os.path.splitext(im["file_name"])[0]
        label_path = out_dir / f"{os.path.basename(stem)}.txt"

        lines = []
        for ann in anns_by_img.get(img_id, []):
            cat_idx = cat_id_to_idx.get(ann["category_id"])
            if cat_idx is None:
                continue

            if use_segments and "segmentation" in ann and isinstance(ann["segmentation"], list):
                for seg in ann["segmentation"]:
                    if len(seg) < 6:
                        continue
                    norm_seg = []
                    for i, v in enumerate(seg):
                        nv = v / w if i % 2 == 0 else v / h
                        norm_seg.append(_clamp(nv) if clamp else nv)
                    coords_str = " ".join(f"{v:.6f}" for v in norm_seg)
                    lines.append(f"{cat_idx} {coords_str}")
            else:
                bx, by, bw, bh = ann["bbox"]
                xc = (bx + bw / 2) / w
                yc = (by + bh / 2) / h
                nw = bw / w
                nh = bh / h
                if clamp:
                    x1 = max(0.0, xc - nw / 2)
                    y1 = max(0.0, yc - nh / 2)
                    x2 = min(1.0, xc + nw / 2)
                    y2 = min(1.0, yc + nh / 2)
                    xc = (x1 + x2) / 2
                    yc = (y1 + y2) / 2
                    nw = x2 - x1
                    nh = y2 - y1
                lines.append(f"{cat_idx} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        count += 1

    names_path = out_dir / "classes.txt"
    with open(names_path, "w", encoding="utf-8") as f:
        for cat in categories:
            f.write(cat["name"] + "\n")

    print(f"[done] Wrote {count} YOLO label files to {out_dir}")
    print(f"[done] Class names saved to {names_path}")
    return count


def yolo_to_coco(
    label_dir: str,
    image_dir: str | None = None,
    names_file: str | None = None,
    *,
    image_width: int = 0,
    image_height: int = 0,
) -> dict[str, Any]:
    """Convert YOLO txt labels back to a COCO dict.

    If *image_dir* is provided, reads actual image sizes. Otherwise uses
    *image_width* / *image_height* as defaults.
    """
    from anno_utils.yolo.labels import read_yolo_labels

    label_path = Path(label_dir)
    names: list[str] = []
    if names_file:
        with open(names_file, "r", encoding="utf-8") as f:
            names = [ln.strip() for ln in f if ln.strip()]

    txt_files = sorted(label_path.glob("*.txt"))
    if names_file:
        txt_files = [t for t in txt_files if t.name != Path(names_file).name]

    images: list[dict] = []
    annotations: list[dict] = []
    ann_id = 1

    for img_id, txt in enumerate(txt_files, start=1):
        stem = txt.stem
        w, h = image_width, image_height

        if image_dir:
            for ext in (".jpg", ".jpeg", ".png", ".bmp"):
                img_file = Path(image_dir) / f"{stem}{ext}"
                if img_file.exists():
                    import cv2
                    img = cv2.imread(str(img_file))
                    if img is not None:
                        h, w = img.shape[:2]
                    break

        images.append({"id": img_id, "file_name": f"{stem}.jpg", "width": w, "height": h})

        for cls, xc, yc, bw, bh, _conf in read_yolo_labels(txt):
            bbox_w = bw * w
            bbox_h = bh * h
            bbox_x = xc * w - bbox_w / 2
            bbox_y = yc * h - bbox_h / 2
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cls + 1,
                "bbox": [round(bbox_x, 2), round(bbox_y, 2), round(bbox_w, 2), round(bbox_h, 2)],
                "area": round(bbox_w * bbox_h, 2),
                "iscrowd": 0,
            })
            ann_id += 1

    all_cls = set()
    for a in annotations:
        all_cls.add(a["category_id"])

    categories = []
    max_cls = max(all_cls) if all_cls else 0
    for i in range(1, max_cls + 1):
        name = names[i - 1] if i - 1 < len(names) else str(i)
        categories.append({"id": i, "name": name})

    return {"images": images, "annotations": annotations, "categories": categories}

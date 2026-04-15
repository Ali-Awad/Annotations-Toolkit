"""Resize COCO annotations to match resized images."""

from __future__ import annotations

import csv
from typing import Any


def _scale_bbox(
    b: list, sx: float, sy: float,
    clamp_w: float | None = None, clamp_h: float | None = None,
    dx: float = 0.0, dy: float = 0.0,
) -> list[float]:
    x, y, w, h = b
    x = x * sx + dx
    y = y * sy + dy
    w = w * sx
    h = h * sy
    if clamp_w is not None and clamp_h is not None:
        x = max(0.0, min(x, clamp_w))
        y = max(0.0, min(y, clamp_h))
        w = max(0.0, min(w, clamp_w - x))
        h = max(0.0, min(h, clamp_h - y))
    return [float(x), float(y), float(w), float(h)]


def _scale_polygon(seg: list, sx: float, sy: float, dx: float = 0.0, dy: float = 0.0) -> list:
    out = []
    for poly in seg:
        scaled = []
        for i, v in enumerate(poly):
            scaled.append(v * sx + dx if i % 2 == 0 else v * sy + dy)
        out.append(scaled)
    return out


def _scale_keypoints(kps: list, sx: float, sy: float, dx: float = 0.0, dy: float = 0.0) -> list:
    out = list(kps)
    for i in range(0, len(out), 3):
        out[i] = out[i] * sx + dx
        out[i + 1] = out[i + 1] * sy + dy
    return out


def _resize_rle(rle: dict, new_w: int, new_h: int) -> tuple[dict | None, float | None]:
    try:
        import numpy as np
        from PIL import Image
        from pycocotools import mask as mask_util
    except ImportError:
        return None, None

    m = mask_util.decode(rle)
    if m.ndim == 3:
        m = m[:, :, 0]
    pil = Image.fromarray((m * 255).astype("uint8"), mode="L")
    pil_resized = pil.resize((int(new_w), int(new_h)), resample=Image.NEAREST)
    m2 = (np.array(pil_resized) > 0).astype("uint8")
    rle2 = mask_util.encode(np.asfortranarray(m2))
    rle2["counts"] = rle2["counts"].decode("ascii")
    area = float(mask_util.area(rle2))
    return rle2, area


def load_size_map(csv_path: str, id2img: dict, file2id: dict) -> dict[int, tuple]:
    """Load per-image (sx, sy, new_w, new_h) from a CSV file."""
    per_image = {}
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            fn, nw, nh = row[0], int(row[1]), int(row[2])
            if fn not in file2id:
                continue
            iid = file2id[fn]
            w0, h0 = id2img[iid]["width"], id2img[iid]["height"]
            per_image[iid] = (nw / float(w0), nh / float(h0), nw, nh)
    return per_image


def load_size_map_from_coco(
    ref_coco: dict[str, Any], id2img: dict, file2id: dict,
    match_by: str = "basename",
) -> dict[int, tuple]:
    """Build per-image (sx, sy, new_w, new_h) from a reference COCO JSON."""
    import os

    def _key(fn: str) -> str:
        if match_by == "stem":
            return os.path.splitext(os.path.basename(fn))[0]
        if match_by == "basename":
            return os.path.basename(fn)
        return fn

    ref_index: dict[str, tuple[int, int]] = {}
    for im in ref_coco.get("images", []):
        k = _key(im.get("file_name", ""))
        ref_index[k] = (im["width"], im["height"])

    per_image: dict[int, tuple] = {}
    matched = missed = 0
    for fn, iid in file2id.items():
        k = _key(fn)
        if k not in ref_index:
            missed += 1
            continue
        nw, nh = ref_index[k]
        w0, h0 = id2img[iid]["width"], id2img[iid]["height"]
        per_image[iid] = (nw / float(w0), nh / float(h0), nw, nh)
        matched += 1

    print(f"[info] Size map from JSON: matched {matched}, missed {missed}")
    return per_image


def resize_annotations(
    coco: dict[str, Any],
    *,
    scale: tuple[float, float] | None = None,
    to_size: tuple[int, int] | None = None,
    size_map_csv: str | None = None,
    size_map_coco: dict[str, Any] | None = None,
    match_by: str = "basename",
    pad: tuple[float, float] = (0.0, 0.0),
    clamp: bool = True,
    update_rle: bool = False,
    drop_tiny: float = 0.0,
) -> dict[str, Any]:
    """Resize all annotations in a COCO dict. Exactly one of scale, to_size,
    size_map_csv, or size_map_coco must be provided."""
    id2img = {im["id"]: im for im in coco.get("images", [])}
    file2id = {im.get("file_name", ""): im["id"] for im in coco.get("images", [])}

    per_image: dict[int, tuple[float, float, int, int]] = {}
    if scale:
        sx, sy = scale
        for im in coco["images"]:
            per_image[im["id"]] = (sx, sy, int(round(im["width"] * sx)), int(round(im["height"] * sy)))
    elif to_size:
        wt, ht = to_size
        for im in coco["images"]:
            per_image[im["id"]] = (wt / float(im["width"]), ht / float(im["height"]), wt, ht)
    elif size_map_csv:
        per_image = load_size_map(size_map_csv, id2img, file2id)
    elif size_map_coco:
        per_image = load_size_map_from_coco(size_map_coco, id2img, file2id, match_by)
    else:
        raise ValueError("Provide one of: scale, to_size, size_map_csv, or size_map_coco")

    dx, dy = pad

    for iid, (sx, sy, wn, hn) in per_image.items():
        id2img[iid]["width"] = wn
        id2img[iid]["height"] = hn

    skipped_rle = 0
    for a in coco.get("annotations", []):
        iid = a["image_id"]
        if iid not in per_image:
            continue
        sx, sy, wn, hn = per_image[iid]

        if "bbox" in a and a["bbox"] is not None:
            a["bbox"] = _scale_bbox(a["bbox"], sx, sy, wn if clamp else None, hn if clamp else None, dx, dy)

        if "keypoints" in a and isinstance(a["keypoints"], list):
            a["keypoints"] = _scale_keypoints(a["keypoints"], sx, sy, dx, dy)

        seg = a.get("segmentation")
        if seg:
            if isinstance(seg, list):
                a["segmentation"] = _scale_polygon(seg, sx, sy, dx, dy)
            elif isinstance(seg, dict) and update_rle:
                new_rle, new_area = _resize_rle(seg, wn, hn)
                if new_rle is None:
                    skipped_rle += 1
                else:
                    a["segmentation"] = new_rle
                    a["area"] = new_area

        if "area" in a and not (isinstance(seg, dict) and update_rle):
            a["area"] = float(a["bbox"][2] * a["bbox"][3])

        if drop_tiny > 0.0 and a.get("bbox") and a["bbox"][2] * a["bbox"][3] < drop_tiny:
            a["_drop"] = True

    if drop_tiny > 0.0:
        coco["annotations"] = [a for a in coco["annotations"] if not a.pop("_drop", False)]

    if skipped_rle and update_rle:
        print(f"[warn] Skipped resizing {skipped_rle} RLE masks (pycocotools/Pillow not available).")

    return coco

"""Visualize COCO annotations on images."""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import cv2
import numpy as np

try:
    from pycocotools import mask as mask_util

    _HAS_PYCOCO = True
except ImportError:
    _HAS_PYCOCO = False


def _color_from_id(i: int) -> tuple[int, int, int]:
    hue = (int(i) * 37) % 180
    color = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return int(color[0]), int(color[1]), int(color[2])


def _put_label(
    img: np.ndarray, text: str, org: tuple, color: tuple,
    font_scale: float = 0.5, thickness: int = 1,
) -> None:
    x, y = int(org[0]), int(org[1])
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(img, (x, y - th - bl - 2), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y - 2), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _draw_polygon_overlay(
    img: np.ndarray, polys: list, color: tuple,
    alpha: float = 0.35, edge_thickness: int = 2,
) -> None:
    overlay = img.copy()
    for poly in polys:
        if len(poly) < 6:
            continue
        pts = np.round(np.asarray(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(overlay, [pts], isClosed=True, color=color, thickness=edge_thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def _draw_rle_overlay(
    img: np.ndarray, rle: dict, color: tuple,
    alpha: float = 0.35, edge_thickness: int = 2,
) -> None:
    if not _HAS_PYCOCO:
        return
    m = mask_util.decode(rle)
    if m.ndim == 3:
        m = m[:, :, 0]
    overlay = img.copy()
    mask_bool = m.astype(bool)
    overlay[mask_bool] = (overlay[mask_bool] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, color, edge_thickness)
    cv2.addWeighted(overlay, 1.0, img, 0.0, 0, img)


def _draw_keypoints(
    img: np.ndarray, kps: list, color: tuple,
    skeleton: list | None = None, radius: int = 2, thickness: int = 2,
) -> None:
    n = len(kps) // 3
    pts = []
    for i in range(n):
        x, y, v = kps[3 * i], kps[3 * i + 1], kps[3 * i + 2]
        pts.append((x, y, v))
        if v > 0:
            cv2.circle(img, (int(round(x)), int(round(y))), radius, color, -1, lineType=cv2.LINE_AA)
    if skeleton:
        for a, b in skeleton:
            if 1 <= a <= n and 1 <= b <= n:
                xa, ya, va = pts[a - 1]
                xb, yb, vb = pts[b - 1]
                if va > 0 and vb > 0:
                    cv2.line(
                        img,
                        (int(round(xa)), int(round(ya))),
                        (int(round(xb)), int(round(yb))),
                        color, thickness, lineType=cv2.LINE_AA,
                    )


def visualize_coco(
    image_dir: str,
    coco: dict[str, Any],
    out_dir: str,
    *,
    draw_bbox: bool = True,
    draw_seg: bool = True,
    draw_kps: bool = True,
    classes: str | None = None,
    limit: int | None = None,
    font_scale: float = 0.5,
    thickness: int = 2,
    alpha: float = 0.35,
) -> int:
    """Draw annotations on images and save to *out_dir*. Returns count of images saved."""
    os.makedirs(out_dir, exist_ok=True)

    images = coco.get("images", [])
    anns = coco.get("annotations", [])
    cats = coco.get("categories", [])
    id2cat = {c["id"]: c for c in cats}
    name2id = {c["name"]: c["id"] for c in cats}

    keep_cids = set(id2cat)
    if classes:
        names = {s.strip() for s in classes.split(",") if s.strip()}
        keep_cids = {name2id[n] for n in names if n in name2id}

    catid2skeleton = {
        c["id"]: c["skeleton"]
        for c in cats
        if "skeleton" in c and isinstance(c["skeleton"], list)
    }

    anns_by_img: dict[int, list] = defaultdict(list)
    for a in anns:
        if a.get("category_id") in keep_cids:
            anns_by_img[a["image_id"]].append(a)

    count = 0
    for im in images:
        if limit is not None and count >= limit:
            break
        if not anns_by_img.get(im["id"]):
            continue
        file_name = im.get("file_name", "")
        path = os.path.join(image_dir, file_name)
        if not os.path.isfile(path):
            continue

        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        for a in anns_by_img.get(im["id"], []):
            cid = a.get("category_id")
            cname = id2cat.get(cid, {}).get("name", str(cid))
            color = _color_from_id(cid)

            if draw_seg and "segmentation" in a and a["segmentation"]:
                seg = a["segmentation"]
                if isinstance(seg, list):
                    _draw_polygon_overlay(img, seg, color, alpha=alpha, edge_thickness=thickness)
                elif isinstance(seg, dict) and _HAS_PYCOCO:
                    _draw_rle_overlay(img, seg, color, alpha=alpha, edge_thickness=thickness)

            if draw_bbox and "bbox" in a and a["bbox"]:
                x, y, w, h = a["bbox"]
                x1, y1 = int(round(x)), int(round(y))
                x2, y2 = int(round(x + w)), int(round(y + h))
                cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
                _put_label(img, f"{cname}#{a.get('id', '')}", (x1, max(0, y1 - 3)), color, font_scale=font_scale)

            if draw_kps and "keypoints" in a and isinstance(a["keypoints"], list):
                skel = catid2skeleton.get(cid)
                _draw_keypoints(img, a["keypoints"], color, skeleton=skel, radius=max(2, thickness), thickness=thickness)

        out_path = os.path.join(out_dir, file_name.replace("/", "_"))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cv2.imwrite(out_path, img)
        count += 1

    print(f"Saved {count} annotated image(s) to: {out_dir}")
    if draw_seg and not _HAS_PYCOCO:
        print("[note] pycocotools not found; RLE segmentations were skipped.")
    return count

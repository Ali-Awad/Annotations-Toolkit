"""Visualize YOLO detection annotations on images."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from anno_utils.yolo.labels import read_yolo_labels

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _color_for_class(cls_id: int) -> tuple[int, ...]:
    rng = np.random.RandomState((cls_id * 9973) % (2**32 - 1))
    return tuple(int(x) for x in rng.randint(64, 255, size=3))


def _denorm(xc: float, yc: float, w: float, h: float, W: int, H: int) -> tuple[int, int, int, int]:
    bw, bh = w * W, h * H
    cx, cy = xc * W, yc * H
    x1 = max(0, int(round(cx - bw / 2)))
    y1 = max(0, int(round(cy - bh / 2)))
    x2 = min(W - 1, int(round(cx + bw / 2)))
    y2 = min(H - 1, int(round(cy + bh / 2)))
    return x1, y1, x2, y2


def _draw_box(
    img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
    color: tuple, label: str | None = None, thickness: int | None = None,
) -> None:
    H, W = img.shape[:2]
    if thickness is None:
        thickness = max(1, int(round(0.002 * (H + W) / 2)))
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, lineType=cv2.LINE_AA)
    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.5 * thickness / 2.0
        (tw, th), base = cv2.getTextSize(label, font, fs, max(1, thickness - 1))
        th = th + base
        x2t = min(W - 1, x1 + tw + 6)
        y2t = min(H - 1, y1 + th + 6)
        cv2.rectangle(img, (x1, y1), (x2t, y2t), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 + th + 1), font, fs, (0, 0, 0), max(1, thickness - 1), cv2.LINE_AA)


def load_names(names_path: str | Path | None) -> list[str] | None:
    """Load class names from a text file (one per line)."""
    if not names_path:
        return None
    p = Path(names_path)
    if not p.exists():
        return None
    return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def visualize_yolo(
    image_dir: str,
    label_dir: str,
    out_dir: str,
    *,
    names: list[str] | None = None,
    show: bool = False,
    save: bool = True,
) -> int:
    """Draw YOLO annotations on all images. Returns number of images rendered."""
    images_path = Path(image_dir)
    labels_path = Path(label_dir)
    out_path = Path(out_dir) if save else None

    if images_path.is_dir():
        imgs = sorted(p for p in images_path.iterdir() if p.suffix.lower() in IMG_EXTS)
    else:
        imgs = [images_path]

    count = 0
    for img_p in imgs:
        raw = cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
        if raw is None:
            continue
        if raw.ndim == 2:
            img_bgr = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        elif raw.ndim == 3 and raw.shape[2] == 4:
            img_bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
        else:
            img_bgr = raw.copy()
        H, W = img_bgr.shape[:2]

        txt = labels_path / (img_p.stem + ".txt")
        boxes = read_yolo_labels(txt)

        for cls, xc, yc, w, h, conf in boxes:
            x1, y1, x2, y2 = _denorm(xc, yc, w, h, W, H)
            color = _color_for_class(cls)
            name = names[cls] if (names and 0 <= cls < len(names)) else str(cls)
            label = f"{name}" + (f" {conf:.2f}" if conf is not None else "")
            _draw_box(img_bgr, x1, y1, x2, y2, color, label)

        if show:
            cv2.imshow("YOLO Viz", img_bgr)
            cv2.waitKey(0)

        if save and out_path:
            out_path.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path / f"{img_p.stem}_viz.png"), img_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            count += 1

    print(f"Saved {count} annotated image(s) to: {out_dir}")
    return count

"""Common I/O helpers for loading and saving COCO JSON files."""

from __future__ import annotations

import gzip
import json
import pathlib
from typing import Any


def load_coco(path: str | pathlib.Path) -> dict[str, Any]:
    """Load a COCO-format JSON (plain or gzipped)."""
    path = pathlib.Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_coco(
    data: dict[str, Any],
    path: str | pathlib.Path,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
    minify: bool = False,
) -> pathlib.Path:
    """Save a COCO-format JSON (gzipped if path ends with .gz)."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    kwargs: dict[str, Any] = {"sort_keys": sort_keys, "ensure_ascii": False}
    if minify:
        kwargs.update(separators=(",", ":"))
    else:
        kwargs["indent"] = indent

    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(data, f, **kwargs)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, **kwargs)
    return path


def coco_summary(coco: dict[str, Any]) -> dict[str, int]:
    """Return a quick count summary of a COCO dict."""
    return {
        "images": len(coco.get("images", [])),
        "annotations": len(coco.get("annotations", [])),
        "categories": len(coco.get("categories", [])),
    }

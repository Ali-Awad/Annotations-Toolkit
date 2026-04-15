"""Reorder, remap, and remove COCO categories."""

from __future__ import annotations

import json
import os
from typing import Any


def load_category_order(path_or_csv: str) -> list[str]:
    """Load desired category name order from a comma-separated string,
    a JSON list file, or a text file (one name per line)."""
    if os.path.isfile(path_or_csv):
        with open(path_or_csv, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        try:
            data = json.loads(txt)
            if isinstance(data, list):
                return [str(x).strip() for x in data if str(x).strip()]
        except (json.JSONDecodeError, ValueError):
            pass
        return [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    return [s.strip() for s in path_or_csv.split(",") if s.strip()]


def reorder_categories(
    coco: dict[str, Any],
    desired_names: list[str],
    *,
    start_id: int = 1,
    append_missing: bool = True,
    drop_unlisted: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """Reorder categories to match *desired_names* and remap all category IDs."""
    cats = coco.get("categories", [])
    if not cats:
        raise ValueError("No categories found in the input COCO JSON.")

    name_to_cat: dict[str, dict] = {}
    for c in cats:
        name = c.get("name")
        if name in name_to_cat:
            raise ValueError(f"Duplicate category name in dataset: '{name}'")
        name_to_cat[name] = c

    mapping: dict[int, int] = {}
    new_categories: list[dict] = []
    cur = start_id
    not_found: list[str] = []

    for name in desired_names:
        if name not in name_to_cat:
            not_found.append(name)
            continue
        old_id = name_to_cat[name]["id"]
        if old_id in mapping:
            raise ValueError(f"Name '{name}' appears multiple times in the provided order.")
        new_obj = dict(name_to_cat[name])
        new_obj["id"] = cur
        new_categories.append(new_obj)
        mapping[old_id] = cur
        cur += 1

    if strict and not_found:
        raise ValueError(f"Names in order not found in dataset: {not_found}")

    unlisted = [c for c in cats if c["id"] not in mapping]
    if unlisted and not drop_unlisted:
        if append_missing:
            for c in unlisted:
                new_obj = dict(c)
                new_obj["id"] = cur
                mapping[c["id"]] = cur
                new_categories.append(new_obj)
                cur += 1
    elif strict and unlisted:
        raise ValueError(f"Dataset has categories not in your order: {[c['name'] for c in unlisted]}")

    new_annotations = []
    dropped_anns = 0
    for a in coco.get("annotations", []):
        old_cid = a.get("category_id")
        if old_cid in mapping:
            a2 = dict(a)
            a2["category_id"] = mapping[old_cid]
            new_annotations.append(a2)
        else:
            dropped_anns += 1

    out = dict(coco)
    out["categories"] = new_categories
    out["annotations"] = new_annotations

    if dropped_anns:
        print(f"[info] Dropped {dropped_anns} annotations with unmapped categories.")
    if not_found:
        print(f"[warn] Names not found in dataset (ignored): {not_found}")

    return out


def remove_class(
    coco: dict[str, Any],
    class_name: str,
) -> dict[str, Any]:
    """Remove a class (by name) and all its annotations from a COCO dict."""
    categories = coco.get("categories", [])
    remove_ids = {cat["id"] for cat in categories if cat["name"] == class_name}

    if not remove_ids:
        print(f"[warn] Class '{class_name}' not found in categories.")
        return coco

    out = dict(coco)
    out["categories"] = [cat for cat in categories if cat["id"] not in remove_ids]
    out["annotations"] = [ann for ann in coco.get("annotations", []) if ann["category_id"] not in remove_ids]
    return out

"""Compare per-class annotation counts between two COCO JSON files."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def _counts_by_name(coco: dict[str, Any]) -> dict[str, int]:
    """Return {category_name: annotation_count}."""
    id_to_name = {c["id"]: c.get("name", str(c["id"])) for c in coco.get("categories", [])}
    raw = Counter(a["category_id"] for a in coco.get("annotations", []))
    merged: dict[str, int] = {}
    for cid, cnt in raw.items():
        name = id_to_name.get(cid, str(cid))
        merged[name] = merged.get(name, 0) + cnt
    for name in id_to_name.values():
        merged.setdefault(name, 0)
    return merged


def build_diff_table(
    old_coco: dict[str, Any],
    new_coco: dict[str, Any],
    sort_by: str = "name",
) -> pd.DataFrame:
    """Build a DataFrame comparing per-class counts between two COCO dicts.

    Categories are matched **by name** so that different category IDs for the
    same class (e.g. after a re-export) are correctly paired.

    Columns: category_name, old_count, new_count, diff, pct_increase
    """
    old_counts = _counts_by_name(old_coco)
    new_counts = _counts_by_name(new_coco)

    all_names = sorted(set(old_counts) | set(new_counts))
    rows = []
    for name in all_names:
        old_n = old_counts.get(name, 0)
        new_n = new_counts.get(name, 0)
        diff = new_n - old_n
        pct = 100.0 * diff / old_n if old_n > 0 else (np.nan if new_n == 0 else np.inf)
        rows.append(
            {
                "category_name": name,
                "old_count": old_n,
                "new_count": new_n,
                "diff": diff,
                "pct_increase": pct,
            }
        )

    df = pd.DataFrame(rows)
    if sort_by == "diff":
        df = df.sort_values(["diff", "category_name"], ascending=[False, True])
    else:
        df = df.sort_values("category_name")

    old_total = int(df["old_count"].sum())
    new_total = int(df["new_count"].sum())
    diff_total = new_total - old_total
    pct_total = (100.0 * diff_total / old_total) if old_total > 0 else np.nan
    total_row = pd.DataFrame(
        [
            {
                "category_name": "TOTAL",
                "old_count": old_total,
                "new_count": new_total,
                "diff": diff_total,
                "pct_increase": pct_total,
            }
        ]
    )
    return pd.concat([df, total_row], ignore_index=True)

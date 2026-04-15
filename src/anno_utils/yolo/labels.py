"""YOLO label file manipulation: remap, fix bounds, remove classes."""

from __future__ import annotations

import glob
import os
from pathlib import Path


def remap_class(
    label_dir: str,
    old_label: int,
    new_label: int,
) -> int:
    """Remap *old_label* -> *new_label* in all .txt files under *label_dir*.
    Returns the number of files modified."""
    modified = 0
    for fpath in glob.glob(os.path.join(label_dir, "*.txt")):
        with open(fpath, "r") as f:
            lines = f.readlines()

        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == str(old_label):
                parts[0] = str(new_label)
                changed = True
            new_lines.append(" ".join(parts))

        if changed:
            with open(fpath, "w") as f:
                f.write("\n".join(new_lines) + "\n")
            modified += 1

    print(f"[done] Remapped class {old_label} -> {new_label} in {modified} file(s).")
    return modified


def remove_class(
    label_dir: str,
    class_id: int,
) -> int:
    """Remove all lines with *class_id* from YOLO .txt files. Returns count of modified files."""
    prefix = f"{class_id} "
    modified = 0
    for fpath in glob.glob(os.path.join(label_dir, "*.txt")):
        with open(fpath, "r") as f:
            lines = f.readlines()

        filtered = [line for line in lines if not line.startswith(prefix)]
        if len(filtered) != len(lines):
            with open(fpath, "w") as f:
                f.writelines(filtered)
            modified += 1

    print(f"[done] Removed class {class_id} from {modified} file(s).")
    return modified


def fix_out_of_bounds(
    label_dir: str,
    *,
    fix: bool = False,
) -> int:
    """Validate YOLO labels for out-of-bounds coordinates (>1 or <0).
    If *fix* is True, clamp values to [0, 1]. Returns count of problematic files."""
    problematic = 0
    for fpath in glob.glob(os.path.join(label_dir, "*.txt")):
        with open(fpath, "r") as f:
            lines = f.readlines()

        new_lines = []
        changed = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            x, y, w, h = map(float, parts[1:5])
            extra = parts[5:]
            if any(v < 0 or v > 1 for v in (x, y, w, h)):
                changed = True
                if fix:
                    x = min(max(x, 0), 1)
                    y = min(max(y, 0), 1)
                    w = min(max(w, 0), 1)
                    h = min(max(h, 0), 1)
            rebuilt = f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
            if extra:
                rebuilt += " " + " ".join(extra)
            new_lines.append(rebuilt)

        if changed:
            problematic += 1
            if fix:
                with open(fpath, "w") as f:
                    f.write("\n".join(new_lines) + "\n")

    action = "Fixed" if fix else "Found"
    print(f"[done] {action} {problematic} file(s) with out-of-bounds labels.")
    return problematic


def read_yolo_labels(txt_path: str | Path) -> list[tuple[int, float, float, float, float, float | None]]:
    """Parse a single YOLO label file. Returns list of (cls, xc, yc, w, h, conf_or_None)."""
    txt_path = Path(txt_path)
    boxes = []
    if not txt_path.exists():
        return boxes
    with open(txt_path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            p = ln.split()
            if len(p) < 5:
                continue
            try:
                cls = int(float(p[0]))
                xc, yc, w, h = map(float, p[1:5])
                conf = float(p[5]) if len(p) >= 6 else None
                boxes.append((cls, xc, yc, w, h, conf))
            except (ValueError, IndexError):
                continue
    return boxes

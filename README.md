<p align="center">
  <img src="assets/banner.png" alt="anno-utils banner" width="100%">
</p>

<p align="center">
  <strong>Annotation utilities for COCO & YOLO format conversion, manipulation, and visualization.</strong>
</p>

`anno-utils` is a Python toolkit and CLI for managing computer-vision annotations across old and revised annotation versions. It focuses on core dataset operations such as comparing class counts, aligning IDs, reordering/removing/filtering classes, resizing labels, and visualization, with COCO/YOLO conversion provided as a secondary utility.

---

## Install

```bash
pip install .

# With optional dependencies for RLE masks / ultralytics converter:
pip install ".[all]"
```

After installation, the `anno` CLI is available globally.

## Commands

Run `anno --help` to see all commands, or `anno <command> --help` for details on any command.

### COCO operations

| Command | Description |
|---------|-------------|
| `coco-stats` | Compare per-class annotation counts between old and new COCO JSONs |
| `coco-slim` | Strip a COCO JSON to a minimal schema (keep only needed fields) |
| `coco-merge` | Merge two COCO JSONs into one (deduplicates by file_name) |
| `coco-resize` | Rescale annotations to match resized images |
| `coco-reorder` | Reorder categories and remap category IDs |
| `coco-remove-class` | Remove a class and its annotations |
| `coco-align` | Unify image IDs in a target JSON to match a base/canonical JSON |
| `coco-filter` | Filter out images exceeding a max annotation count |
| `coco-viz` | Draw annotations on images |

### YOLO operations

| Command | Description |
|---------|-------------|
| `yolo-remap` | Remap a class label in YOLO .txt files |
| `yolo-remove-class` | Remove all lines for a class ID from YOLO labels |
| `yolo-fix-bounds` | Find (and optionally fix) out-of-bounds coordinates |
| `yolo-viz` | Draw YOLO annotations on images |

### Format conversion

| Command | Description |
|---------|-------------|
| `coco-to-yolo` | Convert COCO JSON to YOLO txt labels (also writes `classes.txt`) |
| `yolo-to-coco` | Convert YOLO txt labels back to COCO JSON |

## Usage examples

```bash
# Compare annotation counts between old and revised datasets
anno coco-stats \
  --old revised_ruod/old/instances_train.json \
  --new revised_ruod/new/train/COCO/output.json \
  --out-csv train_diff.csv

# Align new annotations to use the same image IDs as old
anno coco-align \
  revised_ruod/old/instances_train.json \
  revised_ruod/new/train/COCO/output.json \
  aligned_train.json \
  --match-by stem --case-insensitive --sync-size

# Reorder categories to match the old order (sequential 1-10)
anno coco-reorder \
  aligned_train.json reordered_train.json \
  --order "holothurian,echinus,scallop,starfish,fish,corals,diver,cuttlefish,turtle,jellyfish" \
  --drop-unlisted

# Remove the "unsure echinus" class
anno coco-remove-class \
  revised_ruod/new/train/COCO/output.json cleaned.json \
  --class-name "unsure echinus"

# Drop images that have more than 100 boxes
anno coco-filter input.json filtered.json --max-boxes 100

# Resize annotations for images resized to 640x640
anno coco-resize input.json resized.json --to-size 640 640 --clamp

# Slim a JSON to minimal fields
anno coco-slim input.json slim.json --keep-image-size --keep-iscrowd

# Convert COCO to YOLO labels
anno coco-to-yolo input.json yolo_labels/

# Convert YOLO back to COCO
anno yolo-to-coco yolo_labels/ output.json --names yolo_labels/classes.txt

# Validate YOLO labels (dry-run)
anno yolo-fix-bounds yolo_labels/

# Fix out-of-bounds YOLO labels in place
anno yolo-fix-bounds yolo_labels/ --fix

# Remap YOLO class 10 -> 0
anno yolo-remap yolo_labels/ --old-label 10 --new-label 0

# Merge two COCO annotation files
anno coco-merge train.json test.json merged.json
```

## Python API

All functionality is also importable:

```python
from anno_utils.io import load_coco, save_coco
from anno_utils.coco.categories import reorder_categories, remove_class
from anno_utils.coco.align import align_to_base
from anno_utils.coco.stats import build_diff_table
from anno_utils.coco.merge import merge_coco
from anno_utils.coco.resize import resize_annotations
from anno_utils.coco.slim import slim_coco
from anno_utils.convert import coco_to_yolo, yolo_to_coco
from anno_utils.yolo.labels import remap_class, remove_class, fix_out_of_bounds

coco = load_coco("annotations.json")
coco = remove_class(coco, "unsure echinus")
save_coco(coco, "cleaned.json")
```

## Project structure

```
src/anno_utils/
├── __init__.py
├── cli.py              # Unified CLI with subcommands
├── io.py               # Load/save COCO JSON helpers
├── convert.py          # COCO <-> YOLO conversion
├── coco/
│   ├── align.py        # Unify image IDs to a base JSON
│   ├── categories.py   # Reorder/remap/remove categories
│   ├── filter.py       # Filter images by annotation-count threshold
│   ├── merge.py        # Merge COCO files
│   ├── resize.py       # Rescale annotations
│   ├── slim.py         # Minimize JSON fields
│   ├── stats.py        # Per-class count comparison
│   └── visualize.py    # Draw COCO annotations on images
└── yolo/
    ├── labels.py       # Remap, remove, fix YOLO labels
    └── visualize.py    # Draw YOLO annotations on images
```

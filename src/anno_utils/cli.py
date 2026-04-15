"""Unified CLI for annotation utilities.

Usage:  anno <command> [options]
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from anno_utils.io import load_coco, save_coco, coco_summary


def _auto_output(input_path: str, suffix: str) -> str:
    """Generate an output path by inserting *suffix* before the file extension."""
    import os
    base, ext = os.path.splitext(input_path)
    if ext.lower() == ".gz":
        base2, ext2 = os.path.splitext(base)
        return f"{base2}_{suffix}{ext2}{ext}"
    return f"{base}_{suffix}{ext}"


def _add_coco_stats(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-stats", help="Compare per-class counts between two COCO JSONs")
    p.add_argument("--old", required=True, help="Path to old COCO JSON")
    p.add_argument("--new", required=True, help="Path to new COCO JSON")
    p.add_argument("--out-csv", default="per_class_counts_diff.csv", help="Output CSV path")
    p.add_argument("--sort-by", choices=["name", "diff"], default="name")


def _add_coco_slim(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-slim", help="Slim a COCO JSON to a minimal schema")
    p.add_argument("input", help="Input COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output path (default: <input>_slim.json)")
    p.add_argument("--drop-empty-images", action="store_true")
    p.add_argument("--drop-unused-categories", action="store_true")
    p.add_argument("--keep-image-size", action="store_true")
    p.add_argument("--keep-segmentation", action="store_true")
    p.add_argument("--keep-iscrowd", action="store_true")
    p.add_argument("--keep-area", action="store_true")
    p.add_argument("--keep-keypoints", action="store_true")
    p.add_argument("--keep-supercategory", action="store_true")
    p.add_argument("--keep-skeleton", action="store_true")
    p.add_argument("--round-bbox", type=int, default=None)
    p.add_argument("--minify", action="store_true")
    p.add_argument("--sort-keys", action="store_true")


def _add_coco_merge(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-merge", help="Merge two COCO JSONs into one")
    p.add_argument("json1", help="First COCO JSON")
    p.add_argument("json2", help="Second COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output merged JSON (default: <json1>_merged.json)")


def _add_coco_resize(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-resize", help="Resize COCO annotations for resized images")
    p.add_argument("input", help="Input COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output COCO JSON (default: <input>_resized.json)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scale", nargs=2, type=float, metavar=("SX", "SY"))
    g.add_argument("--to-size", nargs=2, type=int, metavar=("W", "H"))
    g.add_argument("--map", type=str, help="CSV: file_name,new_width,new_height")
    g.add_argument("--from-json", type=str, help="Reference COCO JSON to read per-image sizes from")
    p.add_argument("--match-by", choices=["file_name", "basename", "stem"], default="basename")
    p.add_argument("--pad", nargs=2, type=float, default=(0.0, 0.0), metavar=("DX", "DY"))
    p.add_argument("--clamp", action="store_true")
    p.add_argument("--update-rle", action="store_true")
    p.add_argument("--drop-tiny", type=float, default=0.0)


def _add_coco_reorder(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-reorder", help="Reorder COCO categories and remap IDs")
    p.add_argument("input", help="Input COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output COCO JSON (default: <input>_reordered.json)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--order", help="Comma-separated category names or file path")
    g.add_argument("--order-file", help="File with category names (JSON list or one per line)")
    p.add_argument("--start-id", type=int, default=1)
    p.add_argument("--append-missing", action="store_true")
    p.add_argument("--drop-unlisted", action="store_true")
    p.add_argument("--strict", action="store_true")


def _add_coco_remove_class(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-remove-class", help="Remove a class from COCO annotations")
    p.add_argument("input", help="Input COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output COCO JSON (default: <input>_no_<classname>.json)")
    p.add_argument("--class-name", required=True, help="Name of class to remove")


def _add_coco_align(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-align", help="Align image IDs in target JSON to match a base JSON")
    p.add_argument("base", help="Base/canonical COCO JSON")
    p.add_argument("target", help="Target COCO JSON to remap")
    p.add_argument("output", nargs="?", default=None, help="Output remapped JSON (default: <target>_aligned.json)")
    p.add_argument("--match-by", choices=["file_name", "basename", "stem"], default="basename")
    p.add_argument("--case-insensitive", action="store_true")
    p.add_argument("--append-unmatched", action="store_true")
    p.add_argument("--sync-size", action="store_true")
    p.add_argument("--no-reassign-ann-ids", action="store_true")


def _add_coco_filter(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-filter", help="Filter out images exceeding a max annotation count")
    p.add_argument("input", help="Input COCO JSON")
    p.add_argument("output", nargs="?", default=None, help="Output COCO JSON (default: <input>_filtered.json)")
    p.add_argument("--max-boxes", type=int, default=100, help="Drop images with more than N annotations (default: 100)")


def _add_coco_viz(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-viz", help="Visualize COCO annotations on images")
    p.add_argument("image_dir", help="Folder containing images")
    p.add_argument("coco_json", help="COCO JSON path")
    p.add_argument("-o", "--out", default="viz_out")
    p.add_argument("--no-bbox", action="store_true")
    p.add_argument("--no-seg", action="store_true")
    p.add_argument("--no-kps", action="store_true")
    p.add_argument("--classes", type=str, default="")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--thickness", type=int, default=2)
    p.add_argument("--font-scale", type=float, default=0.5)
    p.add_argument("--alpha", type=float, default=0.35)


def _add_yolo_remap(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("yolo-remap", help="Remap a class label in YOLO txt files")
    p.add_argument("label_dir", help="Directory with YOLO .txt files")
    p.add_argument("--old-label", type=int, required=True)
    p.add_argument("--new-label", type=int, required=True)


def _add_yolo_remove_class(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("yolo-remove-class", help="Remove a class from YOLO labels")
    p.add_argument("label_dir", help="Directory with YOLO .txt files")
    p.add_argument("--class-id", type=int, required=True)


def _add_yolo_fix_bounds(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("yolo-fix-bounds", help="Validate/fix out-of-bounds YOLO labels")
    p.add_argument("label_dir", help="Directory with YOLO .txt files")
    p.add_argument("--fix", action="store_true", help="Clamp values to [0, 1]")


def _add_yolo_viz(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("yolo-viz", help="Visualize YOLO annotations on images")
    p.add_argument("--images", required=True, help="Image file or folder")
    p.add_argument("--labels", required=True, help="Folder with YOLO .txt files")
    p.add_argument("--names", default=None, help="Class-names file (one per line)")
    p.add_argument("--out", default="viz", help="Output folder")
    p.add_argument("--show", action="store_true")
    p.add_argument("--nosave", action="store_true")


def _add_coco_to_yolo(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("coco-to-yolo", help="Convert COCO JSON to YOLO txt labels")
    p.add_argument("coco_json", help="Input COCO JSON")
    p.add_argument("output_dir", nargs="?", default=None, help="Output directory for YOLO labels (default: <coco_json_dir>/yolo_labels)")
    p.add_argument("--use-segments", action="store_true")
    p.add_argument("--no-clamp", action="store_true", help="Disable clamping coordinates to [0, 1]")


def _add_yolo_to_coco(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("yolo-to-coco", help="Convert YOLO txt labels to COCO JSON")
    p.add_argument("label_dir", help="Directory with YOLO .txt files")
    p.add_argument("output_json", nargs="?", default=None, help="Output COCO JSON (default: <label_dir>_coco.json)")
    p.add_argument("--image-dir", default=None, help="Image directory (to read actual sizes)")
    p.add_argument("--names", default=None, help="Class-names file")
    p.add_argument("--image-width", type=int, default=640)
    p.add_argument("--image-height", type=int, default=640)


# ── Dispatch ──────────────────────────────────────────────────────────

def _run_coco_stats(args: argparse.Namespace) -> None:
    from anno_utils.coco.stats import build_diff_table
    old = load_coco(args.old)
    new = load_coco(args.new)
    df = build_diff_table(old, new, sort_by=args.sort_by)

    df_out = df.copy()
    df_out["pct_increase"] = df_out["pct_increase"].replace(np.inf, np.nan).round(2)
    df_out.to_csv(args.out_csv, index=False)

    preview = df.copy()
    preview["pct_increase"] = preview["pct_increase"].apply(
        lambda x: "inf" if np.isinf(x) else (f"{x:.2f}%" if pd.notna(x) else "")
    )
    print(preview.to_string(index=False))
    print(f"\nSaved to {args.out_csv}")


def _run_coco_slim(args: argparse.Namespace) -> None:
    from anno_utils.coco.slim import slim_coco
    if args.output is None:
        args.output = _auto_output(args.input, "slim")
    coco = load_coco(args.input)
    before = coco_summary(coco)
    result = slim_coco(
        coco,
        keep_image_size=args.keep_image_size,
        keep_segmentation=args.keep_segmentation,
        keep_iscrowd=args.keep_iscrowd,
        keep_area=args.keep_area,
        keep_keypoints=args.keep_keypoints,
        keep_supercategory=args.keep_supercategory,
        keep_skeleton=args.keep_skeleton,
        round_bbox=args.round_bbox,
        drop_empty_images=args.drop_empty_images,
        drop_unused_categories=args.drop_unused_categories,
    )
    save_coco(result, args.output, minify=args.minify, sort_keys=args.sort_keys)
    after = coco_summary(result)
    for k in before:
        print(f"{k}: {before[k]} -> {after[k]}")
    print(f"Saved: {args.output}")


def _run_coco_merge(args: argparse.Namespace) -> None:
    from anno_utils.coco.merge import merge_coco
    if args.output is None:
        args.output = _auto_output(args.json1, "merged")
    c1 = load_coco(args.json1)
    c2 = load_coco(args.json2)
    merged = merge_coco(c1, c2)
    save_coco(merged, args.output)
    s = coco_summary(merged)
    print(f"Merged: {s['images']} images, {s['annotations']} annotations, {s['categories']} categories")
    print(f"Saved: {args.output}")


def _run_coco_resize(args: argparse.Namespace) -> None:
    from anno_utils.coco.resize import resize_annotations
    if args.output is None:
        args.output = _auto_output(args.input, "resized")
    coco = load_coco(args.input)
    ref_coco = load_coco(args.from_json) if args.from_json else None
    resize_annotations(
        coco,
        scale=tuple(args.scale) if args.scale else None,
        to_size=tuple(args.to_size) if args.to_size else None,
        size_map_csv=args.map,
        size_map_coco=ref_coco,
        match_by=args.match_by,
        pad=tuple(args.pad),
        clamp=args.clamp,
        update_rle=args.update_rle,
        drop_tiny=args.drop_tiny,
    )
    save_coco(coco, args.output)
    print(f"Saved: {args.output}")


def _run_coco_reorder(args: argparse.Namespace) -> None:
    from anno_utils.coco.categories import load_category_order, reorder_categories
    if args.output is None:
        args.output = _auto_output(args.input, "reordered")
    desired = load_category_order(args.order if args.order else args.order_file)
    coco = load_coco(args.input)
    out = reorder_categories(
        coco, desired,
        start_id=args.start_id,
        append_missing=args.append_missing,
        drop_unlisted=args.drop_unlisted,
        strict=args.strict,
    )
    save_coco(out, args.output)
    print(f"Saved: {args.output}")
    print("Final category order:")
    for c in out["categories"]:
        print(f"  {c['id']:>4} : {c['name']}")


def _run_coco_remove_class(args: argparse.Namespace) -> None:
    from anno_utils.coco.categories import remove_class
    if args.output is None:
        safe_name = args.class_name.replace(" ", "_")
        args.output = _auto_output(args.input, f"no_{safe_name}")
    coco = load_coco(args.input)
    before = coco_summary(coco)
    out = remove_class(coco, args.class_name)
    save_coco(out, args.output)
    after = coco_summary(out)
    print(f"Annotations: {before['annotations']} -> {after['annotations']}")
    print(f"Categories: {before['categories']} -> {after['categories']}")
    print(f"Saved: {args.output}")


def _run_coco_align(args: argparse.Namespace) -> None:
    from anno_utils.coco.align import align_to_base
    if args.output is None:
        args.output = _auto_output(args.target, "aligned")
    base = load_coco(args.base)
    target = load_coco(args.target)
    out = align_to_base(
        base, target,
        match_by=args.match_by,
        case_insensitive=args.case_insensitive,
        append_unmatched=args.append_unmatched,
        sync_size=args.sync_size,
        reassign_ann_ids=not args.no_reassign_ann_ids,
    )
    save_coco(out, args.output)
    print(f"Saved: {args.output}")


def _run_coco_filter(args: argparse.Namespace) -> None:
    from anno_utils.coco.filter import filter_by_max_boxes
    if args.output is None:
        args.output = _auto_output(args.input, f"filtered_{args.max_boxes}")
    coco = load_coco(args.input)
    out = filter_by_max_boxes(coco, args.max_boxes)
    save_coco(out, args.output)
    print(f"Saved: {args.output}")


def _run_coco_viz(args: argparse.Namespace) -> None:
    from anno_utils.coco.visualize import visualize_coco
    coco = load_coco(args.coco_json)
    visualize_coco(
        args.image_dir, coco, args.out,
        draw_bbox=not args.no_bbox,
        draw_seg=not args.no_seg,
        draw_kps=not args.no_kps,
        classes=args.classes if args.classes else None,
        limit=args.limit,
        font_scale=args.font_scale,
        thickness=args.thickness,
        alpha=args.alpha,
    )


def _run_yolo_remap(args: argparse.Namespace) -> None:
    from anno_utils.yolo.labels import remap_class
    remap_class(args.label_dir, args.old_label, args.new_label)


def _run_yolo_remove_class(args: argparse.Namespace) -> None:
    from anno_utils.yolo.labels import remove_class
    remove_class(args.label_dir, args.class_id)


def _run_yolo_fix_bounds(args: argparse.Namespace) -> None:
    from anno_utils.yolo.labels import fix_out_of_bounds
    fix_out_of_bounds(args.label_dir, fix=args.fix)


def _run_yolo_viz(args: argparse.Namespace) -> None:
    from anno_utils.yolo.visualize import load_names, visualize_yolo
    names = load_names(args.names)
    visualize_yolo(
        args.images, args.labels, args.out,
        names=names,
        show=args.show,
        save=not args.nosave,
    )


def _run_coco_to_yolo(args: argparse.Namespace) -> None:
    import os
    from anno_utils.convert import coco_to_yolo
    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(args.coco_json), "yolo_labels")
    coco_to_yolo(args.coco_json, args.output_dir, use_segments=args.use_segments, clamp=not args.no_clamp)


def _run_yolo_to_coco(args: argparse.Namespace) -> None:
    from anno_utils.convert import yolo_to_coco
    if args.output_json is None:
        args.output_json = args.label_dir.rstrip("/\\") + "_coco.json"
    result = yolo_to_coco(
        args.label_dir,
        image_dir=args.image_dir,
        names_file=args.names,
        image_width=args.image_width,
        image_height=args.image_height,
    )
    save_coco(result, args.output_json)
    s = coco_summary(result)
    print(f"Converted: {s['images']} images, {s['annotations']} annotations, {s['categories']} categories")
    print(f"Saved: {args.output_json}")


# ── Mapping ───────────────────────────────────────────────────────────

_COMMANDS = {
    "coco-stats":        (_add_coco_stats, _run_coco_stats),
    "coco-slim":         (_add_coco_slim, _run_coco_slim),
    "coco-merge":        (_add_coco_merge, _run_coco_merge),
    "coco-resize":       (_add_coco_resize, _run_coco_resize),
    "coco-reorder":      (_add_coco_reorder, _run_coco_reorder),
    "coco-remove-class": (_add_coco_remove_class, _run_coco_remove_class),
    "coco-align":        (_add_coco_align, _run_coco_align),
    "coco-filter":       (_add_coco_filter, _run_coco_filter),
    "coco-viz":          (_add_coco_viz, _run_coco_viz),
    "yolo-remap":        (_add_yolo_remap, _run_yolo_remap),
    "yolo-remove-class": (_add_yolo_remove_class, _run_yolo_remove_class),
    "yolo-fix-bounds":   (_add_yolo_fix_bounds, _run_yolo_fix_bounds),
    "yolo-viz":          (_add_yolo_viz, _run_yolo_viz),
    "coco-to-yolo":      (_add_coco_to_yolo, _run_coco_to_yolo),
    "yolo-to-coco":      (_add_yolo_to_coco, _run_yolo_to_coco),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="anno",
        description="Annotation utilities for COCO & YOLO formats",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name, (add_fn, _) in _COMMANDS.items():
        add_fn(sub)

    args = parser.parse_args()
    _, run_fn = _COMMANDS[args.command]
    run_fn(args)


if __name__ == "__main__":
    main()

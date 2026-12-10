#!/usr/bin/env python3
"""
UniSpector-QC: Custom Surface Defect Dataset Capture Helper
===========================================================
Captures raw high-resolution frames from a webcam directly into a structured
YOLO dataset layout (`dataset/images/{train,val}`, `dataset/labels/{train,val}`,
`dataset/data.yaml`, and `dataset/classes.txt`) ready for annotation in
Roboflow or Label Studio.

Controls (in OpenCV preview window):
    [SPACE]  Capture current frame to the active split
    [T]      Toggle active split between `train` and `val`
    [C]      Cycle defect class filename tag (for easier sorting before labeling)
    [A]      Toggle timed auto-capture burst mode
    [G]      Toggle inspection reticle guide (never saved onto raw images)
    [Q/ESC]  Quit and print dataset summary
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

import cv2
import numpy as np
import yaml

DEFAULT_CLASSES = ["scratch", "dent", "abrasion", "damage"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_dataset_structure(dataset_dir: Path, classes: List[str]) -> Path:
    """Create standard YOLO dataset directories, data.yaml, and classes.txt."""
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    classes_file = dataset_dir / "classes.txt"
    if not classes_file.exists():
        classes_file.write_text("\n".join(classes) + "\n", encoding="utf-8")

    data_yaml_path = dataset_dir / "data.yaml"
    if not data_yaml_path.exists():
        config = {
            "train": "images/train",
            "val": "images/val",
            "names": {idx: name for idx, name in enumerate(classes)},
        }
        header = (
            "# UniSpector-QC — YOLO Dataset Configuration\n"
            "# Ready for Roboflow (YOLOv11 export) or Label Studio (YOLO export)\n\n"
        )
        data_yaml_path.write_text(
            header + yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )

    return data_yaml_path


def count_images(folder: Path) -> int:
    """Count image files already stored in a split directory."""
    if not folder.exists():
        return 0
    return sum(
        1 for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def draw_hud(
    frame: np.ndarray,
    split: str,
    tag: str,
    auto_mode: bool,
    interval: float,
    train_count: int,
    val_count: int,
    show_guide: bool,
    last_saved: str,
    flash_alpha: float,
) -> np.ndarray:
    """Render an industrial framing guide and status HUD onto a display copy."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Optional optical reticle / framing guide (only on preview, never saved)
    if show_guide:
        guide_color = (90, 120, 145)
        cx, cy = w // 2, h // 2
        # Rule-of-thirds grid
        cv2.line(canvas, (w // 3, 44), (w // 3, h - 38), guide_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (2 * w // 3, 44), (2 * w // 3, h - 38), guide_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, h // 3), (w, h // 3), guide_color, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, 2 * h // 3), (w, 2 * h // 3), guide_color, 1, cv2.LINE_AA)
        # Center inspection ROI crosshair
        arm = 24
        cv2.line(canvas, (cx - arm, cy), (cx - 6, cy), (56, 189, 248), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx + 6, cy), (cx + arm, cy), (56, 189, 248), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - arm), (cx, cy - 6), (56, 189, 248), 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy + 6), (cx, cy + arm), (56, 189, 248), 1, cv2.LINE_AA)

    # Top telemetry bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (11, 14, 20), -1)
    cv2.rectangle(overlay, (0, h - 36), (w, h), (11, 14, 20), -1)
    cv2.addWeighted(overlay, 0.84, canvas, 0.16, 0, canvas)

    split_color = (56, 189, 248) if split == "train" else (245, 158, 11)
    auto_text = f"AUTO: ON ({interval:.1f}s)" if auto_mode else "AUTO: OFF"
    auto_color = (16, 185, 129) if auto_mode else (148, 163, 184)

    cv2.putText(
        canvas,
        "UNISPECTOR-QC // DATASET COLLECTOR",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (232, 237, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"SPLIT: {split.upper()}",
        (365, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        split_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"TAG: {tag}",
        (495, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        auto_text,
        (650, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        auto_color,
        1,
        cv2.LINE_AA,
    )

    counts_text = f"TRAIN: {train_count}  |  VAL: {val_count}"
    (tw, _), _ = cv2.getTextSize(counts_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(
        canvas,
        counts_text,
        (max(14, w - tw - 16), 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (110, 231, 183),
        1,
        cv2.LINE_AA,
    )

    # Bottom controls legend
    legend = "[SPACE] Capture   [T] Train/Val   [C] Tag   [A] Auto-Burst   [G] Guide   [Q] Quit"
    cv2.putText(
        canvas,
        legend,
        (14, h - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 194, 212),
        1,
        cv2.LINE_AA,
    )

    if last_saved:
        (lw, _), _ = cv2.getTextSize(last_saved, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        if w - lw - 16 > 620:
            cv2.putText(
                canvas,
                last_saved,
                (w - lw - 16, h - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (110, 231, 183),
                1,
                cv2.LINE_AA,
            )

    # Brief shutter flash confirmation
    if flash_alpha > 0.01:
        white = np.full_like(canvas, 255)
        cv2.addWeighted(white, flash_alpha * 0.45, canvas, 1.0 - flash_alpha * 0.45, 0, canvas)

    return canvas


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UniSpector-QC: Capture webcam images into a YOLO dataset directory."
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="0",
        help="Camera index (e.g. 0) or stream URL (default: 0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset"),
        help="Root YOLO dataset directory (default: dataset).",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val"],
        default="train",
        help="Initial destination split (default: train).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional automatic validation routing ratio (0.0 to 0.5). "
            "When > 0, automatically routes every Nth capture to val/ (default: 0.0)."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Requested webcam capture width (default: 1280).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Requested webcam capture height (default: 720).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between captures when auto-burst mode [A] is enabled (default: 1.0).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="qc",
        help="Filename prefix for saved images (default: qc).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=DEFAULT_CLASSES,
        help=f"Defect class names for data.yaml/tags (default: {' '.join(DEFAULT_CLASSES)}).",
    )
    parser.add_argument(
        "--create-empty-labels",
        action="store_true",
        help="Also create empty .txt label files alongside captured images (useful for negative/good samples).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_dir = args.output.resolve()
    data_yaml = ensure_dataset_structure(dataset_dir, args.classes)

    camera_src: int | str = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(camera_src)
    if not cap.isOpened():
        print(f"[ERROR] Unable to open camera source: {args.camera}", file=sys.stderr)
        print("        Verify webcam connection, permissions, or try --camera 1.", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print("=" * 68)
    print("  UniSpector-QC // Custom Dataset Capture Helper")
    print("=" * 68)
    print(f"  Dataset Directory : {dataset_dir}")
    print(f"  YOLO Config       : {data_yaml}")
    print(f"  Camera Resolution : {actual_w} x {actual_h}")
    print(f"  Classes           : {', '.join(args.classes)}")
    print("-" * 68)
    print("  Controls: [SPACE]=Capture  [T]=Split  [C]=Tag  [A]=Auto  [G]=Guide  [Q]=Quit")
    print("=" * 68)

    tags = list(args.classes) + ["good"]
    tag_idx = 0
    active_split = args.split
    auto_mode = False
    show_guide = True
    last_auto_ts = 0.0
    flash_until = 0.0
    last_saved_msg = ""

    session_captures = {"train": 0, "val": 0}
    total_session = 0
    train_count = count_images(dataset_dir / "images" / "train")
    val_count = count_images(dataset_dir / "images" / "val")

    val_every = int(round(1.0 / args.val_ratio)) if 0.0 < args.val_ratio <= 0.5 else 0
    window_name = "UniSpector-QC — Dataset Capture"

    def save_frame(raw_frame: np.ndarray) -> None:
        nonlocal total_session, train_count, val_count, flash_until, last_saved_msg
        total_session += 1
        target_split = active_split
        if val_every > 0:
            target_split = "val" if (total_session % val_every == 0) else "train"

        tag = tags[tag_idx]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filename = f"{args.prefix}_{tag}_{ts}.jpg"
        img_path = dataset_dir / "images" / target_split / filename
        cv2.imwrite(str(img_path), raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

        if args.create_empty_labels:
            lbl_path = dataset_dir / "labels" / target_split / f"{img_path.stem}.txt"
            lbl_path.write_text("", encoding="utf-8")

        session_captures[target_split] += 1
        if target_split == "train":
            train_count += 1
        else:
            val_count += 1

        flash_until = time.time() + 0.16
        last_saved_msg = f"Saved: {target_split}/{filename}"
        print(f"  [+] {last_saved_msg}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Frame capture interrupted; stopping stream.", file=sys.stderr)
                break

            now = time.time()
            if auto_mode and (now - last_auto_ts) >= max(0.2, args.interval):
                save_frame(frame)
                last_auto_ts = now

            flash_alpha = max(0.0, (flash_until - now) / 0.16)
            display = draw_hud(
                frame=frame,
                split=active_split,
                tag=tags[tag_idx],
                auto_mode=auto_mode,
                interval=args.interval,
                train_count=train_count,
                val_count=val_count,
                show_guide=show_guide,
                last_saved=last_saved_msg,
                flash_alpha=flash_alpha,
            )

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                break
            elif key == 32:  # SPACE
                save_frame(frame)
            elif key in (ord("t"), ord("T")):
                active_split = "val" if active_split == "train" else "train"
                print(f"  [*] Active split switched to: {active_split}")
            elif key in (ord("c"), ord("C")):
                tag_idx = (tag_idx + 1) % len(tags)
                print(f"  [*] Filename tag set to: {tags[tag_idx]}")
            elif key in (ord("a"), ord("A")):
                auto_mode = not auto_mode
                last_auto_ts = now
                print(f"  [*] Auto-burst capture: {'ON' if auto_mode else 'OFF'}")
            elif key in (ord("g"), ord("G")):
                show_guide = not show_guide
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\n" + "=" * 68)
    print("  Capture Session Summary")
    print("=" * 68)
    print(f"  Captured this session : train={session_captures['train']}, val={session_captures['val']}")
    print(f"  Total in dataset      : train={train_count}, val={val_count}")
    print("\n  Next Steps:")
    print(f"    1. Upload images from '{dataset_dir / 'images'}' to Roboflow or Label Studio.")
    print("    2. Annotate defects (scratch, dent, abrasion, damage) and export in YOLO format.")
    print(f"    3. Place exported `.txt` labels in '{dataset_dir / 'labels' / 'train'}' and 'val/'.")
    print("    4. Train YOLOv11: python scripts/train.py --data dataset/data.yaml --epochs 50")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

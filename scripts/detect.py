#!/usr/bin/env python3
"""
UniSpector-QC: Standalone CLI Surface Defect Detection Tool
===========================================================
Supports three inspection sources with OpenCV live preview, bounding boxes,
class labels, confidence scores, live FPS counter, and optional 2D FFT
spectral inspection:

    # 1. Live Webcam Inspection
    python scripts/detect.py --source webcam --conf 0.35

    # 2. Single Image Inspection
    python scripts/detect.py --source image --input path/to/surface.jpg --save

    # 3. Video File Inspection
    python scripts/detect.py --source video --input path/to/conveyor.mp4 --save

Shortcut paths are also accepted directly (e.g. `--source sample.jpg` or `--source clip.mp4`).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.detector import UniSpectorDetector, compute_spectral_analysis, decode_image_b64

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def draw_cli_hud(
    frame: np.ndarray,
    fps: float,
    defect_count: int,
    qc_status: str,
    model_label: str,
    is_demo: bool,
    conf: float,
    show_boxes: bool,
    mode_label: str,
) -> np.ndarray:
    """Render an industrial QC telemetry header bar onto the live OpenCV preview."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    bar_h = 42

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (11, 14, 20), -1)
    cv2.addWeighted(overlay, 0.85, canvas, 0.15, 0, canvas)

    # QC Status pill on top-right
    status_text = "PASS" if qc_status == "PASS" else f"REJECT ({defect_count})"
    status_bg = (16, 185, 129) if qc_status == "PASS" else (68, 68, 239)  # BGR
    (sw, _), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    pill_w = sw + 22
    cv2.rectangle(canvas, (w - pill_w - 10, 7), (w - 10, bar_h - 7), status_bg, -1)
    cv2.putText(
        canvas,
        status_text,
        (w - pill_w + 1, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Left telemetry string
    mode_tag = "DEMO" if is_demo else "CUSTOM"
    left_info = f"UniSpector-QC [{mode_label}]  |  {model_label} ({mode_tag})  |  FPS: {fps:5.1f}  |  Conf: {conf:.2f}"
    cv2.putText(
        canvas,
        left_info,
        (12, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (232, 237, 245),
        1,
        cv2.LINE_AA,
    )

    if not show_boxes:
        cv2.putText(
            canvas,
            "[BOXES HIDDEN]",
            (max(12, w - pill_w - 155), 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (245, 158, 11),
            1,
            cv2.LINE_AA,
        )

    return canvas


def build_spectral_panel(spectral: dict) -> np.ndarray:
    """Create a compact side-by-side OpenCV panel showing ROI + 2D FFT spectrum."""
    roi_img = decode_image_b64(spectral["roi_patch_b64"])
    fft_img = decode_image_b64(spectral["fft_spectrum_b64"])
    size = 240
    roi_sq = cv2.resize(roi_img, (size, size), interpolation=cv2.INTER_AREA)
    fft_sq = cv2.resize(fft_img, (size, size), interpolation=cv2.INTER_AREA)

    panel = np.full((size + 62, size * 2 + 24, 3), (17, 22, 32), dtype=np.uint8)
    panel[34 : 34 + size, 8 : 8 + size] = roi_sq
    panel[34 : 34 + size, 16 + size : 16 + size * 2] = fft_sq

    m = spectral["metrics"]
    title = f"SSPE Spectral Inspector — ROI #{spectral['roi_id']} ({spectral['class_name']} {spectral['confidence']*100:.1f}%)"
    stats = (
        f"HFER: {m['high_freq_energy_ratio']:.3f}  |  Entropy: {m['spectral_entropy']:.3f}  |  "
        f"Peak Freq: {m['peak_spatial_freq']:.2f} fN  |  Anisotropy: {m['anisotropy_index']:.3f}"
    )
    cv2.putText(panel, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (232, 237, 245), 1, cv2.LINE_AA)
    cv2.putText(panel, stats, (10, size + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (147, 197, 253), 1, cv2.LINE_AA)
    return panel


def run_image_mode(
    detector: UniSpectorDetector,
    image_path: Path,
    conf: float,
    iou: float,
    show_boxes: bool,
    save_path: Optional[Path],
    show_window: bool,
    show_spectral: bool,
) -> int:
    if not image_path.exists():
        print(f"[ERROR] Image file not found: {image_path}", file=sys.stderr)
        return 1

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[ERROR] OpenCV could not read image: {image_path}", file=sys.stderr)
        return 1

    annotated, meta = detector.predict_frame(
        frame,
        conf=conf,
        iou=iou,
        show_boxes=show_boxes,
        include_spectral=True,
    )
    status = detector.get_status()
    hud = draw_cli_hud(
        annotated,
        fps=meta["fps"],
        defect_count=meta["defect_count"],
        qc_status=meta["qc_status"],
        model_label=status["active_model"],
        is_demo=status["is_demo_mode"],
        conf=conf,
        show_boxes=show_boxes,
        mode_label="IMAGE",
    )

    print(f"  Image       : {image_path.name} ({meta['original_size']['width']}x{meta['original_size']['height']})")
    print(f"  Inference   : {meta['inference_ms']:.2f} ms ({meta['fps']:.1f} FPS)")
    print(f"  QC Verdict  : {meta['qc_status']} ({meta['defect_count']} detections)")
    for det in meta["detections"]:
        print(
            f"    - #{det['id']} {det['class_name']:<14s} "
            f"conf={det['confidence']*100:5.1f}%  bbox={det['bbox']}"
        )

    if meta["spectral"]:
        m = meta["spectral"]["metrics"]
        print(
            f"  SSPE FFT    : HFER={m['high_freq_energy_ratio']:.3f}, "
            f"Entropy={m['spectral_entropy']:.3f}, "
            f"PeakFreq={m['peak_spatial_freq']:.2f}fN, "
            f"Anisotropy={m['anisotropy_index']:.3f}"
        )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), hud)
        print(f"  Saved Output: {save_path.resolve()}")

    if show_window:
        cv2.imshow("UniSpector-QC — Image Inspection", hud)
        if show_spectral and meta["spectral"]:
            cv2.imshow("UniSpector-QC — SSPE 2D FFT Inspector", build_spectral_panel(meta["spectral"]))
        print("  Press any key in the preview window to exit...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return 0


def run_stream_mode(
    detector: UniSpectorDetector,
    source_obj: int | str,
    mode_label: str,
    conf: float,
    iou: float,
    show_boxes: bool,
    save_path: Optional[Path],
    show_window: bool,
    show_spectral: bool,
) -> int:
    cap = cv2.VideoCapture(source_obj)
    if not cap.isOpened():
        print(f"[ERROR] Failed to open {mode_label.lower()} source: {source_obj}", file=sys.stderr)
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1.0 or src_fps > 240.0:
        src_fps = 30.0

    writer: Optional[cv2.VideoWriter] = None
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, src_fps, (width, height))

    status = detector.get_status()
    window_name = f"UniSpector-QC — {mode_label} Inspection"
    ema_fps = 0.0
    total_frames = 0
    defect_frames = 0
    total_defects = 0
    live_conf = conf
    live_boxes = show_boxes
    prev_ts = time.perf_counter()

    if show_window:
        print("  Live Controls: [B] Toggle Boxes  [+]/[-] Threshold  [S] Snapshot  [Q/ESC] Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            annotated, meta = detector.predict_frame(
                frame,
                conf=live_conf,
                iou=iou,
                show_boxes=live_boxes,
                include_spectral=show_spectral,
            )

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_ts, 1e-5)
            prev_ts = now
            ema_fps = inst_fps if ema_fps == 0.0 else (0.85 * ema_fps + 0.15 * inst_fps)

            total_frames += 1
            if meta["defect_count"] > 0:
                defect_frames += 1
                total_defects += meta["defect_count"]

            hud = draw_cli_hud(
                annotated,
                fps=ema_fps,
                defect_count=meta["defect_count"],
                qc_status=meta["qc_status"],
                model_label=status["active_model"],
                is_demo=status["is_demo_mode"],
                conf=live_conf,
                show_boxes=live_boxes,
                mode_label=mode_label,
            )

            if writer is not None:
                writer.write(hud)

            if show_window:
                cv2.imshow(window_name, hud)
                if show_spectral and meta["spectral"]:
                    cv2.imshow("UniSpector-QC — SSPE 2D FFT Inspector", build_spectral_panel(meta["spectral"]))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("b"), ord("B")):
                    live_boxes = not live_boxes
                elif key in (ord("+"), ord("=")):
                    live_conf = min(0.95, round(live_conf + 0.05, 2))
                elif key in (ord("-"), ord("_")):
                    live_conf = max(0.10, round(live_conf - 0.05, 2))
                elif key in (ord("s"), ord("S")):
                    snap_dir = PROJECT_ROOT / "outputs" / "snapshots"
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_file = snap_dir / f"snapshot_{ts}.jpg"
                    cv2.imwrite(str(snap_file), hud)
                    print(f"  [+] Saved snapshot: {snap_file}")
                    if meta["detections"]:
                        sp = compute_spectral_analysis(
                            frame,
                            meta["detections"][0]["bbox"],
                            class_name=meta["detections"][0]["class_name"],
                            confidence=meta["detections"][0]["confidence"],
                            roi_id=1,
                        )
                        if sp:
                            sp_file = snap_dir / f"snapshot_{ts}_fft.png"
                            cv2.imwrite(str(sp_file), build_spectral_panel(sp))
                            print(f"  [+] Saved FFT panel: {sp_file}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    verdict = "PASS" if total_defects == 0 else "REJECT"
    print("-" * 68)
    print(f"  Stream Summary ({mode_label})")
    print(f"    Frames Processed  : {total_frames}")
    print(f"    Defect Frames     : {defect_frames} ({(defect_frames / max(1, total_frames)) * 100:.1f}%)")
    print(f"    Total Detections  : {total_defects}")
    print(f"    Average FPS       : {ema_fps:.1f}")
    print(f"    Session Verdict   : {verdict}")
    if save_path is not None:
        print(f"    Saved Output      : {save_path.resolve()}")
    print("-" * 68)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UniSpector-QC: Standalone YOLOv11 CLI Detector (Image, Video, Webcam)."
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Inspection source: 'webcam', 'image', 'video', or a direct image/video file path.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input file path when using `--source image` or `--source video`.",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default="0",
        help="Webcam device index or RTSP URL when using `--source webcam` (default: 0).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional weights path. Defaults to weights/best.pt with automatic yolo11n.pt fallback.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold in [0.10, 0.95] (default: 0.35).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold (default: 0.45).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save annotated output image/video to outputs/ (or --output path).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Explicit output file path (implies --save).",
    )
    parser.add_argument(
        "--no-boxes",
        action="store_true",
        help="Run detection without drawing bounding boxes on the output preview.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Run headless without opening an OpenCV preview window.",
    )
    parser.add_argument(
        "--spectral",
        action="store_true",
        help="Open an additional live SSPE 2D FFT spectral inspector window for the primary ROI.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    detector = UniSpectorDetector(weights_path=args.weights, default_conf=args.conf, default_iou=args.iou)
    status = detector.get_status()

    print("=" * 68)
    print("  UniSpector-QC // Standalone CLI Surface Defect Inspector")
    print("=" * 68)
    print(f"  Active Model : {status['active_model']}")
    print(f"  Device       : {status['device']} ({status['device_name']})")
    if status["is_demo_mode"]:
        print(f"  Notice       : {status['demo_badge_text']}")
    print("=" * 68)

    src_lower = args.source.strip().lower()
    show_boxes = not args.no_boxes
    show_window = not args.no_show

    # Resolve explicit vs shortcut source specification
    if src_lower == "webcam" or args.source.isdigit():
        cam_str = args.source if args.source.isdigit() else args.camera
        cam_src: int | str = int(cam_str) if cam_str.isdigit() else cam_str
        out_path = args.output
        if out_path is None and args.save:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = PROJECT_ROOT / "outputs" / f"webcam_{ts}.mp4"
        return run_stream_mode(
            detector=detector,
            source_obj=cam_src,
            mode_label="WEBCAM",
            conf=args.conf,
            iou=args.iou,
            show_boxes=show_boxes,
            save_path=out_path,
            show_window=show_window,
            show_spectral=args.spectral,
        )

    if src_lower == "image":
        if args.input is None:
            print("[ERROR] `--source image` requires `--input <path/to/image>`.", file=sys.stderr)
            return 1
        target_file = args.input
        mode = "image"
    elif src_lower == "video":
        if args.input is None:
            print("[ERROR] `--source video` requires `--input <path/to/video.mp4>`.", file=sys.stderr)
            return 1
        target_file = args.input
        mode = "video"
    else:
        target_file = Path(args.source)
        suffix = target_file.suffix.lower()
        if suffix in IMAGE_EXTS:
            mode = "image"
        elif suffix in VIDEO_EXTS:
            mode = "video"
        else:
            print(
                f"[ERROR] Unrecognized --source '{args.source}'. Use 'webcam', 'image --input <file>', "
                "'video --input <file>', or a valid image/video file path.",
                file=sys.stderr,
            )
            return 1

    out_path = args.output
    if out_path is None and args.save:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ext = ".jpg" if mode == "image" else ".mp4"
        out_path = PROJECT_ROOT / "outputs" / f"{target_file.stem}_inspected_{ts}{ext}"

    if mode == "image":
        return run_image_mode(
            detector=detector,
            image_path=target_file,
            conf=args.conf,
            iou=args.iou,
            show_boxes=show_boxes,
            save_path=out_path,
            show_window=show_window,
            show_spectral=args.spectral,
        )

    if not target_file.exists():
        print(f"[ERROR] Video file not found: {target_file}", file=sys.stderr)
        return 1

    return run_stream_mode(
        detector=detector,
        source_obj=str(target_file),
        mode_label="VIDEO",
        conf=args.conf,
        iou=args.iou,
        show_boxes=show_boxes,
        save_path=out_path,
        show_window=show_window,
        show_spectral=args.spectral,
    )


if __name__ == "__main__":
    raise SystemExit(main())

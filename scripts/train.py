#!/usr/bin/env python3
"""
UniSpector-QC: YOLOv11 Transfer Learning Pipeline
=================================================
Fine-tunes Ultralytics YOLOv11 (`yolo11n.pt` by default for high-FPS industrial QC)
on a custom surface defect dataset, logs core industrial inspection metrics
(mAP50, mAP50-95, Precision, Recall, F1), and exports the best checkpoint directly
to `weights/best.pt` so the web dashboard and CLI automatically switch out of Demo Mode.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import yaml

if not os.environ.get("YOLO_CONFIG_DIR"):
    _default_cfg = (
        Path(os.environ.get("APPDATA", "")) / "Ultralytics"
        if os.name == "nt"
        else Path.home() / ".config" / "Ultralytics"
    )
    try:
        _default_cfg.mkdir(parents=True, exist_ok=True)
        _probe = _default_cfg / "settings.json"
        if _probe.exists():
            with _probe.open("rb"):
                pass
    except OSError:
        _fb = Path(tempfile.gettempdir()) / "unispector_ultralytics"
        _fb.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(_fb)

from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def resolve_device(device_arg: str) -> str:
    """Resolve 'auto' into CUDA device '0' when available, else 'cpu'."""
    if device_arg.lower() != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def validate_dataset(data_yaml_path: Path) -> Tuple[Dict[str, Any], int, int]:
    """Verify data.yaml and check that train/val image folders contain samples."""
    if not data_yaml_path.exists():
        raise FileNotFoundError(
            f"Dataset config not found at '{data_yaml_path}'. "
            "Run `python scripts/capture_dataset.py` or provide --data <path/to/data.yaml>."
        )

    with data_yaml_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    base_path = Path(cfg.get("path", "."))
    if not base_path.is_absolute():
        base_path = (data_yaml_path.parent / base_path).resolve()

    def resolve_split(key: str) -> Path:
        raw = cfg.get(key)
        if not raw:
            raise ValueError(f"Missing '{key}' entry in {data_yaml_path}")
        p = Path(raw)
        return p if p.is_absolute() else (base_path / p).resolve()

    train_dir = resolve_split("train")
    val_dir = resolve_split("val")

    def count_imgs(folder: Path) -> int:
        if not folder.exists():
            return 0
        return sum(
            1 for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )

    train_count = count_imgs(train_dir)
    val_count = count_imgs(val_dir)

    if train_count == 0:
        raise RuntimeError(
            f"No training images found in '{train_dir}'.\n"
            "  1) Capture images: python scripts/capture_dataset.py\n"
            "  2) Label in Roboflow / Label Studio and export YOLO labels\n"
            "  3) Re-run: python scripts/train.py --data dataset/data.yaml"
        )
    if val_count == 0:
        raise RuntimeError(
            f"No validation images found in '{val_dir}'.\n"
            "  Ensure at least a few labeled validation images exist in images/val and labels/val."
        )

    return cfg, train_count, val_count


def extract_metrics(results: Any) -> Dict[str, float]:
    """Safely extract industrial QC metrics from Ultralytics DetMetrics / Results."""
    metrics_dict: Dict[str, Any] = {}
    if results is not None and hasattr(results, "results_dict"):
        metrics_dict = dict(results.results_dict)

    precision = float(metrics_dict.get("metrics/precision(B)", 0.0))
    recall = float(metrics_dict.get("metrics/recall(B)", 0.0))
    map50 = float(metrics_dict.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(metrics_dict.get("metrics/mAP50-95(B)", 0.0))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "mAP50": round(map50, 5),
        "mAP50_95": round(map50_95, 5),
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "f1_score": round(f1, 5),
    }


def parse_args() -> argparse.Namespace:
    default_workers = 2 if os.name == "nt" else 4
    parser = argparse.ArgumentParser(
        description="UniSpector-QC: Transfer learning training pipeline with Ultralytics YOLOv11."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/data.yaml"),
        help="Path to YOLO dataset data.yaml (default: dataset/data.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Pretrained YOLOv11 base weights (default: yolo11n.pt for real-time FPS).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50).")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (-1 for AutoBatch, default: 16).")
    parser.add_argument("--patience", type=int, default=20, help="Early-stopping patience (default: 20).")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate (default: 0.01).")
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Number of backbone layers to freeze for small datasets (default: 0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Training device: 'auto', '0', '0,1', or 'cpu' (default: auto).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"DataLoader worker threads (default: {default_workers}).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/detect",
        help="Ultralytics training runs root directory (default: runs/detect).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="unispector_qc",
        help="Run name inside project directory (default: unispector_qc).",
    )
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path("weights/best.pt"),
        help="Output path where best trained weights will be saved (default: weights/best.pt).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the last checkpoint.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    data_yaml = args.data.resolve()

    try:
        cfg, train_count, val_count = validate_dataset(data_yaml)
    except Exception as exc:
        print(f"\n[DATASET CHECK FAILED] {exc}", file=sys.stderr)
        return 1

    device = resolve_device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device != "cpu" and torch.cuda.is_available() else "CPU"
    names = cfg.get("names", {})

    print("=" * 72)
    print("  UniSpector-QC // YOLOv11 Transfer Learning Pipeline")
    print("=" * 72)
    print(f"  Base Model        : {args.model}")
    print(f"  Dataset Config    : {data_yaml}")
    print(f"  Images Found      : train={train_count}, val={val_count}")
    print(f"  Target Classes    : {names}")
    print(f"  Compute Device    : {device} ({gpu_name})")
    print(f"  Hyperparameters   : epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, lr0={args.lr0}")
    print(f"  Best Weights Out  : {args.weights_out.resolve()}")
    print("=" * 72)

    model = YOLO(args.model)

    train_kwargs: Dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "lr0": args.lr0,
        "device": device,
        "workers": args.workers,
        "project": str(Path(args.project).resolve()),
        "name": args.name,
        "exist_ok": True,
        "pretrained": True,
        "resume": args.resume,
        # Surface-defect-friendly augmentations (orientation & lighting robustness)
        "degrees": 15.0,
        "fliplr": 0.5,
        "flipud": 0.25,
        "hsv_h": 0.015,
        "hsv_s": 0.45,
        "hsv_v": 0.35,
        "mosaic": 0.8,
        "close_mosaic": 10,
        "plots": True,
        "save": True,
    }
    if args.freeze > 0:
        train_kwargs["freeze"] = args.freeze

    train_results = model.train(**train_kwargs)

    # Locate best checkpoint produced by Ultralytics trainer
    save_dir = Path(model.trainer.save_dir) if getattr(model, "trainer", None) else Path(args.project) / args.name
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"
    chosen_src = best_src if best_src.exists() else last_src

    if not chosen_src.exists():
        print(f"[ERROR] Training completed, but no checkpoint was found in {save_dir / 'weights'}", file=sys.stderr)
        return 1

    weights_out = args.weights_out.resolve()
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(chosen_src, weights_out)

    # Extract final validation metrics (run val on best weights for exact reporting)
    metrics = extract_metrics(train_results)
    if metrics["mAP50"] == 0.0 and metrics["precision"] == 0.0:
        val_model = YOLO(str(weights_out))
        val_results = val_model.val(data=str(data_yaml), imgsz=args.imgsz, device=device, verbose=False)
        metrics = extract_metrics(val_results)

    # Persist industrial metrics summary beside weights/best.pt
    summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": args.model,
        "weights_path": str(weights_out),
        "run_dir": str(save_dir.resolve()),
        "dataset": {
            "data_yaml": str(data_yaml),
            "train_images": train_count,
            "val_images": val_count,
            "classes": names,
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "lr0": args.lr0,
            "freeze": args.freeze,
            "device": f"{device} ({gpu_name})",
        },
        "metrics": metrics,
    }
    metrics_file = weights_out.parent / "training_metrics.json"
    metrics_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  TRAINING COMPLETE — INDUSTRIAL QC METRICS SUMMARY")
    print("=" * 72)
    print(f"  mAP@50        : {metrics['mAP50'] * 100:6.2f}%   ({metrics['mAP50']:.4f})")
    print(f"  mAP@50-95     : {metrics['mAP50_95'] * 100:6.2f}%   ({metrics['mAP50_95']:.4f})")
    print(f"  Precision     : {metrics['precision'] * 100:6.2f}%   ({metrics['precision']:.4f})")
    print(f"  Recall        : {metrics['recall'] * 100:6.2f}%   ({metrics['recall']:.4f})")
    print(f"  F1 Score      : {metrics['f1_score'] * 100:6.2f}%   ({metrics['f1_score']:.4f})")
    print("-" * 72)
    print(f"  Saved Weights : {weights_out}")
    print(f"  Metrics JSON  : {metrics_file}")
    print("  Next Step     : python -m uvicorn app.main:app --reload  (auto-loads weights/best.pt)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

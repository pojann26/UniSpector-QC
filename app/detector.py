"""
UniSpector-QC: Core Detection & Spectral Analysis Engine
========================================================
Wraps Ultralytics YOLOv11 for real-time industrial surface defect detection with
automatic Demo Mode fallback (`yolo11n.pt`) when `weights/best.pt` is absent,
and implements a UniSpector-inspired Spectral-Spatial Prompt Enhancement (SSPE)
inspector computing 2D FFT log-magnitude spectra and orientation-invariant
1D radial frequency profiles via concentric ring averaging.
"""

from __future__ import annotations

import base64
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


def _ensure_writable_ultralytics_config() -> None:
    """Fallback YOLO_CONFIG_DIR to system temp when the default user config path is inaccessible."""
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    default_cfg = (
        Path(os.environ.get("APPDATA", "")) / "Ultralytics"
        if os.name == "nt"
        else Path.home() / ".config" / "Ultralytics"
    )
    try:
        default_cfg.mkdir(parents=True, exist_ok=True)
        probe = default_cfg / "settings.json"
        if probe.exists():
            with probe.open("rb"):
                pass
    except OSError:
        fallback_dir = Path(tempfile.gettempdir()) / "unispector_ultralytics"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(fallback_dir)


_ensure_writable_ultralytics_config()
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CUSTOM_WEIGHTS = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_FALLBACK_WEIGHTS = "yolo11n.pt"
DEMO_MODE_MESSAGE = (
    "Demo Mode (Pretrained YOLOv11n) — Place trained best.pt in weights/ for Custom Defect Detection"
)

# High-contrast industrial defect palette (name -> hex)
DEFECT_CLASS_HEX: Dict[str, str] = {
    "scratch": "#F59E0B",
    "dent": "#EF4444",
    "dent_body": "#EF4444",
    "dent_seam": "#F97316",
    "bulging": "#A855F7",
    "leak": "#0EA5E9",
    "rust": "#D97706",
    "abrasion": "#F97316",
    "damage": "#EC4899",
    "can": "#10B981",
    "good": "#10B981",
    "normal": "#10B981",
}

# Classes representing normal/intact objects (drawn for localization, not counted as QC defects)
NON_DEFECT_CLASSES = {"can", "good", "ok", "normal", "intact", "clean", "pass", "no_defect"}

FALLBACK_HEX_PALETTE: List[str] = [
    "#38BDF8",
    "#F59E0B",
    "#EF4444",
    "#10B981",
    "#A855F7",
    "#F97316",
    "#EC4899",
    "#14B8A6",
    "#EAB308",
    "#6366F1",
]


def hex_to_bgr(hex_color: str) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' into OpenCV (B, G, R) tuple."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def get_class_hex(class_name: str, class_id: int) -> str:
    """Return a consistent hex color for a defect or fallback COCO class."""
    key = class_name.strip().lower()
    if key in DEFECT_CLASS_HEX:
        return DEFECT_CLASS_HEX[key]
    return FALLBACK_HEX_PALETTE[int(class_id) % len(FALLBACK_HEX_PALETTE)]


def encode_image_b64(image_bgr: np.ndarray, ext: str = ".jpg", quality: int = 85) -> str:
    """Encode an OpenCV BGR image into a browser-ready base64 data URI."""
    params: List[int] = []
    mime = "image/jpeg"
    if ext.lower() == ".png":
        mime = "image/png"
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
    else:
        ext = ".jpg"
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]

    ok, buf = cv2.imencode(ext, image_bgr, params)
    if not ok:
        raise RuntimeError(f"Failed to encode image with extension {ext}")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def decode_image_b64(data_uri: str) -> np.ndarray:
    """Decode a base64 string or data URI into an OpenCV BGR ndarray."""
    payload = data_uri.split(",", 1)[1] if "," in data_uri else data_uri
    raw = base64.b64decode(payload)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode base64 image payload.")
    return img


def compute_spectral_analysis(
    frame_bgr: np.ndarray,
    bbox: List[float],
    class_name: str = "ROI",
    confidence: float = 0.0,
    roi_id: int = 1,
    fft_size: int = 128,
    num_radial_bins: int = 32,
) -> Optional[Dict[str, Any]]:
    """
    Compute UniSpector-inspired (SSPE) spectral cues for a detected defect ROI:
      1. Crop spatial ROI patch (with small context margin)
      2. Remove DC bias & apply 2D Hann window to suppress border leakage
      3. Compute centered 2D FFT log-magnitude spectrum (rendered with Inferno colormap + rings)
      4. Compute orientation-invariant 1D Radial Frequency Profile via concentric ring averaging
      5. Derive quantitative spectral indicators: HFER, Spectral Entropy, Peak Freq, Anisotropy
    """
    if frame_bgr is None or frame_bgr.size == 0 or len(bbox) != 4:
        return None

    img_h, img_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox]

    # Small 4% context margin around the defect box so surrounding surface texture is captured
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    pad_x = max(2.0, bw * 0.04)
    pad_y = max(2.0, bh * 0.04)

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(img_w, int(math.ceil(x2 + pad_x)))
    cy2 = min(img_h, int(math.ceil(y2 + pad_y)))

    if (cx2 - cx1) < 4 or (cy2 - cy1) < 4:
        return None

    roi_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    roi_h, roi_w = roi_bgr.shape[:2]

    # Spatial ROI preview thumbnail (upscaled cleanly if tiny so defect detail is legible)
    preview_max = 224
    scale = preview_max / max(roi_h, roi_w)
    interp_preview = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    roi_preview = cv2.resize(
        roi_bgr,
        (max(16, int(round(roi_w * scale))), max(16, int(round(roi_h * scale)))),
        interpolation=interp_preview,
    )

    # Convert to grayscale float32 and standardize onto square FFT grid
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    interp_fft = cv2.INTER_AREA if (roi_w > fft_size or roi_h > fft_size) else cv2.INTER_CUBIC
    gray_sq = cv2.resize(gray, (fft_size, fft_size), interpolation=interp_fft)

    # Zero-mean + separable 2D Hann window to suppress rectangular edge artifacts
    gray_zero = gray_sq - float(np.mean(gray_sq))
    hann_1d = np.hanning(fft_size).astype(np.float32)
    window_2d = np.outer(hann_1d, hann_1d)
    windowed = gray_zero * window_2d

    # 2D Fast Fourier Transform (shifted so DC sits at center)
    fft_2d = np.fft.fft2(windowed)
    fft_shift = np.fft.fftshift(fft_2d)
    magnitude = np.abs(fft_shift)
    power = magnitude ** 2
    log_mag = np.log1p(magnitude)

    # Polar coordinate grid centered at DC
    center = fft_size / 2.0
    yy, xx = np.indices((fft_size, fft_size), dtype=np.float32)
    dy = yy - center
    dx = xx - center
    radius = np.sqrt(dx * dx + dy * dy)
    r_max = fft_size / 2.0

    # Concentric ring averaging within Nyquist circle (exact 360-deg orientation invariance)
    valid_circle = radius <= r_max
    ring_indices = np.clip(
        np.floor((radius / r_max) * num_radial_bins).astype(np.int32),
        0,
        num_radial_bins - 1,
    )

    flat_rings = ring_indices[valid_circle]
    flat_log = log_mag[valid_circle]
    flat_pow = power[valid_circle]

    ring_counts = np.bincount(flat_rings, minlength=num_radial_bins).astype(np.float64)
    ring_counts_safe = np.maximum(ring_counts, 1.0)
    radial_log_raw = np.bincount(flat_rings, weights=flat_log, minlength=num_radial_bins) / ring_counts_safe
    radial_power_raw = np.bincount(flat_rings, weights=flat_pow, minlength=num_radial_bins) / ring_counts_safe

    # Normalized 1D radial frequency profile (0.0 .. 1.0) for charting
    r_min_val = float(np.min(radial_log_raw))
    r_max_val = float(np.max(radial_log_raw))
    if (r_max_val - r_min_val) > 1e-8:
        radial_norm = (radial_log_raw - r_min_val) / (r_max_val - r_min_val)
    else:
        radial_norm = np.zeros_like(radial_log_raw)

    freq_axis = [round((i + 0.5) / num_radial_bins, 3) for i in range(num_radial_bins)]

    # Quantitative spectral descriptors (guard flat/near-zero variance patches against FP noise)
    patch_std = float(np.std(gray_sq))
    non_dc_mask = valid_circle & (radius >= 1.5)
    total_ac_power = float(np.sum(power[non_dc_mask]))

    if patch_std < 1e-3 or total_ac_power < 1e-4:
        hfer = 0.0
        entropy = 0.0
        peak_freq = 0.0
        anisotropy = 0.0
        radial_norm = np.zeros_like(radial_log_raw)
        interpretation = (
            "Uniform / near-flat surface patch — negligible spatial frequency variance detected."
        )
    else:
        high_freq_mask = valid_circle & (radius >= 0.45 * r_max)
        hfer = float(np.sum(power[high_freq_mask]) / (total_ac_power + 1e-12))

        # Normalized spectral entropy over non-DC radial power bins
        ac_radial_pow = radial_power_raw[1:]
        ac_sum = float(np.sum(ac_radial_pow))
        if ac_sum > 1e-12:
            p_dist = ac_radial_pow / ac_sum
            p_nz = p_dist[p_dist > 1e-12]
            entropy = float(-np.sum(p_nz * np.log(p_nz)) / math.log(len(ac_radial_pow)))
        else:
            entropy = 0.0

        # Peak non-DC normalized spatial frequency (skip bin 0 & 1 low-freq illumination gradient)
        search_slice = radial_log_raw[2:] if num_radial_bins > 3 else radial_log_raw[1:]
        peak_offset = 2 if num_radial_bins > 3 else 1
        peak_bin = int(np.argmax(search_slice)) + peak_offset
        peak_freq = float(freq_axis[peak_bin])

        # Angular Anisotropy Index (12 orientation sectors folded mod 180 deg in mid-to-high band)
        band_mask = valid_circle & (radius >= 0.15 * r_max) & (radius <= 0.85 * r_max)
        angles = np.mod(np.degrees(np.arctan2(dy[band_mask], dx[band_mask])), 180.0)
        num_sectors = 12
        sector_idx = np.clip((angles / 180.0 * num_sectors).astype(np.int32), 0, num_sectors - 1)
        sector_counts = np.maximum(np.bincount(sector_idx, minlength=num_sectors).astype(np.float64), 1.0)
        sector_means = np.bincount(sector_idx, weights=log_mag[band_mask], minlength=num_sectors) / sector_counts
        mean_sector = float(np.mean(sector_means))
        anisotropy = float(min(1.0, (np.std(sector_means) / (mean_sector + 1e-8)) * 2.5))

        # Human-readable spectral texture interpretation
        if anisotropy >= 0.38 and hfer >= 0.12:
            interpretation = (
                "Directional high-frequency lobe detected — orientation-sensitive linear feature "
                "(characteristic of scratches, cracks, or tooling marks)."
            )
        elif hfer >= 0.15:
            interpretation = (
                "Elevated isotropic high-frequency energy — broadband micro-texture disruption "
                "(characteristic of abrasion, pitting, or surface roughness)."
            )
        elif entropy >= 0.72:
            interpretation = (
                "Dispersed mid-band radial energy with high spectral entropy — irregular local "
                "surface deformation (characteristic of dents or impact damage)."
            )
        else:
            interpretation = (
                "Low-to-mid frequency dominant spectrum — smooth or gently contoured surface "
                "variation within inspected ROI."
            )

    # Render high-contrast 2D FFT Log-Magnitude Spectrum (Inferno colormap + concentric rings)
    p995 = float(np.percentile(log_mag, 99.5))
    p01 = float(np.percentile(log_mag, 1.0))
    denom = max(p995 - p01, 1e-6)
    vis_norm = np.clip((log_mag - p01) / denom, 0.0, 1.0)
    vis_u8 = (vis_norm * 255.0).astype(np.uint8)
    fft_color = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)

    vis_size = 224
    fft_vis = cv2.resize(fft_color, (vis_size, vis_size), interpolation=cv2.INTER_CUBIC)
    overlay = fft_vis.copy()
    vc = vis_size // 2
    ring_color = (226, 232, 240)
    # Concentric ring guides illustrating SSPE radial integration bands
    for frac in (0.25, 0.50, 0.75, 0.98):
        cv2.circle(overlay, (vc, vc), int(round(vc * frac)), ring_color, 1, cv2.LINE_AA)
    cv2.line(overlay, (0, vc), (vis_size, vc), ring_color, 1, cv2.LINE_AA)
    cv2.line(overlay, (vc, 0), (vc, vis_size), ring_color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.24, fft_vis, 0.76, 0, fft_vis)

    return {
        "roi_id": int(roi_id),
        "class_name": class_name,
        "confidence": round(float(confidence), 4),
        "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
        "crop_size": {"width": int(roi_w), "height": int(roi_h)},
        "fft_grid": int(fft_size),
        "roi_patch_b64": encode_image_b64(roi_preview, ext=".png"),
        "fft_spectrum_b64": encode_image_b64(fft_vis, ext=".png"),
        "radial_frequencies": freq_axis,
        "radial_profile": [round(float(v), 4) for v in radial_norm],
        "radial_log_magnitude": [round(float(v), 4) for v in radial_log_raw],
        "metrics": {
            "high_freq_energy_ratio": round(hfer, 4),
            "spectral_entropy": round(entropy, 4),
            "peak_spatial_freq": round(peak_freq, 3),
            "anisotropy_index": round(anisotropy, 4),
        },
        "interpretation": interpretation,
    }


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    """Return True if two (x1, y1, x2, y2) rectangles overlap."""
    return not (a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3])


def draw_detections(
    frame_bgr: np.ndarray,
    detections: List[Dict[str, Any]],
    show_boxes: bool = True,
    selected_roi_id: Optional[int] = None,
) -> np.ndarray:
    """Draw crisp industrial bounding boxes, corner brackets, and non-overlapping class labels."""
    output = frame_bgr.copy()
    if not show_boxes or not detections:
        return output

    h, w = output.shape[:2]
    scale_factor = max(0.55, min(1.0, min(w, h) / 720.0))
    font_scale = 0.52 * scale_factor
    thickness = max(1, int(round(1.5 * scale_factor)))
    box_thickness = max(2, int(round(2.0 * scale_factor)))

    # Draw normal context boxes (e.g., 'can') first in the background, and defect ROIs on top
    draw_order = sorted(
        detections,
        key=lambda d: (1 if d.get("is_defect", True) else 0, d.get("id", 0)),
    )

    # First pass: draw all bounding rectangles & corner brackets
    for det in draw_order:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        bgr = hex_to_bgr(det["color"])
        is_defect = det.get("is_defect", True)
        is_selected = selected_roi_id is not None and det["id"] == selected_roi_id
        rect_thick = (box_thickness if is_defect else max(1, box_thickness - 1)) + (1 if is_selected else 0)

        cv2.rectangle(output, (x1, y1), (x2, y2), bgr, rect_thick, cv2.LINE_AA)

        # Precision metrology corner brackets on defects (or selected ROI)
        if is_defect or is_selected:
            corner_len = max(8, min(18, (x2 - x1) // 5, (y2 - y1) // 5))
            bracket_thick = box_thickness + 1
            cv2.line(output, (x1, y1), (x1 + corner_len, y1), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x1, y1), (x1, y1 + corner_len), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x2, y1), (x2 - corner_len, y1), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x2, y1), (x2, y1 + corner_len), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x1, y2), (x1 + corner_len, y2), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x1, y2), (x1, y2 - corner_len), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x2, y2), (x2 - corner_len, y2), (255, 255, 255), bracket_thick, cv2.LINE_AA)
            cv2.line(output, (x2, y2), (x2, y2 - corner_len), (255, 255, 255), bracket_thick, cv2.LINE_AA)

    # Second pass: place labels with defect priority & automatic collision avoidance
    placed_labels: List[Tuple[int, int, int, int]] = []
    label_order = sorted(
        detections,
        key=lambda d: (0 if d.get("is_defect", True) else 1, d.get("id", 0)),
    )

    for det in label_order:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        bgr = hex_to_bgr(det["color"])
        is_defect = det.get("is_defect", True)

        # Unambiguous label: avoid putting '#2' directly before 'can' (which reads like '2 cans')
        if is_defect:
            label = f"ROI-{det['id']} {det['class_name']} {det['confidence'] * 100:.1f}%"
        else:
            label = f"{det['class_name']} {det['confidence'] * 100:.1f}%"

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad_x, pad_y = 6, 4
        tag_w = tw + pad_x * 2
        tag_h = th + baseline + pad_y * 2

        lx = min(x1, max(0, w - tag_w - 1))
        rx = max(0, min(w - tag_w - 1, x2 - tag_w))

        # Candidate anchor positions: above top-left, inside top-left, above top-right, bottom-left, below bottom-left
        candidates = [
            (lx, y1 - tag_h - 2),
            (lx + 2, y1 + 2),
            (rx, y1 - tag_h - 2),
            (lx, y2 - tag_h - 2),
            (lx, y2 + 2),
        ]

        chosen_rect: Optional[Tuple[int, int, int, int]] = None
        for cx, cy in candidates:
            cx_clamped = max(0, min(w - tag_w - 1, cx))
            cy_clamped = max(0, min(h - tag_h - 1, cy))
            rect = (cx_clamped, cy_clamped, cx_clamped + tag_w, cy_clamped + tag_h)
            if not any(_rects_overlap(rect, existing) for existing in placed_labels):
                chosen_rect = rect
                break

        if chosen_rect is None:
            cx_clamped = max(0, min(w - tag_w - 1, lx))
            cy_clamped = max(0, min(h - tag_h - 1, y1 - tag_h - 2 if y1 - tag_h >= 2 else y1 + 2))
            chosen_rect = (cx_clamped, cy_clamped, cx_clamped + tag_w, cy_clamped + tag_h)

        placed_labels.append(chosen_rect)
        tag_x1, tag_y1, tag_x2, tag_y2 = chosen_rect

        cv2.rectangle(output, (tag_x1, tag_y1), (tag_x2, tag_y2), bgr, -1)
        lum = 0.299 * bgr[2] + 0.587 * bgr[1] + 0.114 * bgr[0]
        text_color = (11, 14, 20) if lum > 145 else (248, 250, 252)
        cv2.putText(
            output,
            label,
            (tag_x1 + pad_x, tag_y2 - baseline - pad_y + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return output


class UniSpectorDetector:
    """Thread-safe YOLOv11 detector with instant Demo Mode fallback and SSPE spectral extractor."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        fallback_weights: str = DEFAULT_FALLBACK_WEIGHTS,
        default_conf: float = 0.35,
        default_iou: float = 0.45,
        imgsz: int = 640,
    ) -> None:
        self._lock = threading.RLock()
        self.custom_weights_path = (
            Path(weights_path)
            if weights_path is not None
            else Path(os.environ.get("UNISPECTOR_WEIGHTS", str(DEFAULT_CUSTOM_WEIGHTS)))
        )
        self.fallback_weights = fallback_weights
        self.default_conf = float(default_conf)
        self.default_iou = float(default_iou)
        self.imgsz = int(imgsz)

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )

        self.model: Optional[YOLO] = None
        self.is_demo_mode: bool = True
        self.active_weights: str = ""
        self.active_model_label: str = ""
        self.class_names: Dict[int, str] = {}
        self.training_metrics: Optional[Dict[str, Any]] = None

        self.load_model()

    def load_model(self) -> Dict[str, Any]:
        """Load weights/best.pt when present, else gracefully fall back to yolo11n.pt."""
        with self._lock:
            custom_path = self.custom_weights_path.resolve()
            if custom_path.exists() and custom_path.is_file() and custom_path.stat().st_size > 0:
                self.model = YOLO(str(custom_path))
                self.is_demo_mode = False
                self.active_weights = str(custom_path)
                self.active_model_label = custom_path.name
                self.training_metrics = self._load_training_metrics(custom_path.parent)
            else:
                self.model = YOLO(self.fallback_weights)
                self.is_demo_mode = True
                self.active_weights = self.fallback_weights
                self.active_model_label = f"{Path(self.fallback_weights).name} (Demo Fallback)"
                self.training_metrics = None

            # Extract class names dictionary
            raw_names = getattr(self.model, "names", {}) or {}
            if isinstance(raw_names, list):
                self.class_names = {idx: str(name) for idx, name in enumerate(raw_names)}
            else:
                self.class_names = {int(k): str(v) for k, v in raw_names.items()}

            # Warmup pass so first real inference avoids JIT/cuDNN startup latency
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            try:
                self.model.predict(
                    source=dummy,
                    conf=self.default_conf,
                    imgsz=320,
                    device=self.device,
                    verbose=False,
                )
            except Exception:
                # Fallback gracefully to CPU if CUDA kernel mismatch ever occurs
                self.device = "cpu"
                self.device_name = "CPU (Fallback)"
                self.model.predict(
                    source=dummy,
                    conf=self.default_conf,
                    imgsz=320,
                    device="cpu",
                    verbose=False,
                )

            return self.get_status()

    @staticmethod
    def _load_training_metrics(weights_dir: Path) -> Optional[Dict[str, Any]]:
        metrics_file = weights_dir / "training_metrics.json"
        if not metrics_file.exists():
            return None
        try:
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            return data.get("metrics")
        except Exception:
            return None

    def get_status(self) -> Dict[str, Any]:
        """Return live model and hardware telemetry for the dashboard header & cards."""
        with self._lock:
            return {
                "active_model": self.active_model_label,
                "active_weights": self.active_weights,
                "custom_weights_target": str(self.custom_weights_path.resolve()),
                "is_demo_mode": self.is_demo_mode,
                "demo_badge_text": DEMO_MODE_MESSAGE if self.is_demo_mode else None,
                "device": self.device,
                "device_name": self.device_name,
                "default_conf": self.default_conf,
                "num_classes": len(self.class_names),
                "classes": [self.class_names[k] for k in sorted(self.class_names.keys())],
                "training_metrics": self.training_metrics,
            }

    def predict_frame(
        self,
        frame_bgr: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        show_boxes: bool = True,
        include_spectral: bool = False,
        roi_index: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Run YOLOv11 inference on a single BGR frame.
        Returns (annotated_frame_bgr, payload_dict).
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Input frame is empty or invalid.")

        conf_val = float(self.default_conf if conf is None else max(0.05, min(0.99, conf)))
        iou_val = float(self.default_iou if iou is None else max(0.10, min(0.95, iou)))
        img_h, img_w = frame_bgr.shape[:2]
        img_area = float(max(1, img_h * img_w))

        with self._lock:
            assert self.model is not None
            t0 = time.perf_counter()
            results = self.model.predict(
                source=frame_bgr,
                conf=conf_val,
                iou=iou_val,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        detections: List[Dict[str, Any]] = []
        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_arr = boxes.xyxy.cpu().numpy()
            conf_arr = boxes.conf.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)

            raw_items: List[Dict[str, Any]] = []
            for idx in range(len(conf_arr)):
                x1, y1, x2, y2 = [float(v) for v in xyxy_arr[idx]]
                cls_id = int(cls_arr[idx])
                cls_name = self.class_names.get(cls_id, f"class_{cls_id}")
                score = float(conf_arr[idx])
                box_area = max(0.0, (x2 - x1) * (y2 - y1))
                is_defect = True if self.is_demo_mode else (cls_name.strip().lower() not in NON_DEFECT_CLASSES)
                raw_items.append(
                    {
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "confidence": round(score, 4),
                        "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                        "area_pct": round((box_area / img_area) * 100.0, 2),
                        "color": get_class_hex(cls_name, cls_id),
                        "is_defect": is_defect,
                    }
                )

            # Prioritize actual defect boxes first (highest confidence), then normal context objects (e.g., 'can')
            raw_items.sort(key=lambda item: (0 if item["is_defect"] else 1, -item["confidence"]))
            for rank, item in enumerate(raw_items, start=1):
                item["id"] = rank
                detections.append(item)

        defect_detections = [d for d in detections if d["is_defect"]]
        defect_count = len(defect_detections)
        qc_status = "PASS" if defect_count == 0 else "REJECT"
        fps = round(1000.0 / max(elapsed_ms, 0.1), 1)

        selected_roi_id: Optional[int] = None
        spectral: Optional[Dict[str, Any]] = None
        if include_spectral and detections:
            safe_idx = max(0, min(int(roi_index), len(detections) - 1))
            target_det = detections[safe_idx]
            selected_roi_id = target_det["id"]
            spectral = compute_spectral_analysis(
                frame_bgr=frame_bgr,
                bbox=target_det["bbox"],
                class_name=target_det["class_name"],
                confidence=target_det["confidence"],
                roi_id=target_det["id"],
            )

        annotated = draw_detections(
            frame_bgr=frame_bgr,
            detections=detections,
            show_boxes=show_boxes,
            selected_roi_id=selected_roi_id,
        )

        payload: Dict[str, Any] = {
            "original_size": {"width": int(img_w), "height": int(img_h)},
            "inference_ms": round(elapsed_ms, 2),
            "fps": fps,
            "conf_threshold": conf_val,
            "show_boxes": bool(show_boxes),
            "defect_count": defect_count,
            "qc_status": qc_status,
            "detections": detections,
            "spectral": spectral,
        }
        return annotated, payload

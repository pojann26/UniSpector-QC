"""
UniSpector-QC: FastAPI Backend & Real-Time WebSocket Inference Server
=====================================================================
Provides:
  - GET  /                    : Industrial QC Dashboard SPA
  - GET  /api/status          : Active model, hardware, and Demo Mode badge state
  - POST /api/model/reload    : Hot-reload weights/best.pt without server restart
  - POST /api/detect/image    : Single-image defect inspection + SSPE 2D FFT spectrum
  - POST /api/spectral/roi    : On-demand 2D FFT & 1D radial profile for any ROI bbox
  - POST /api/detect/video    : Frame-by-frame YOLOv11 video inspection + summary
  - GET  /api/videos/{id}     : Stream / download annotated output video
  - WS   /ws/webcam           : Low-latency real-time webcam inference via WebSocket
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.detector import (
    UniSpectorDetector,
    compute_spectral_analysis,
    decode_image_b64,
    draw_detections,
    encode_image_b64,
)

logger = logging.getLogger("unispector-qc")
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
OUTPUT_VIDEO_DIR = Path(
    os.environ.get("UNISPECTOR_OUTPUT_DIR", str(Path(tempfile.gettempdir()) / "unispector_outputs"))
)
OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

MAX_IMAGE_BYTES = 25 * 1024 * 1024      # 25 MB
MAX_VIDEO_BYTES = 250 * 1024 * 1024     # 250 MB
MAX_CACHED_IMAGES = 6
MAX_STORED_VIDEOS = 8

_detector_instance: Optional[UniSpectorDetector] = None
_detector_init_lock = threading.Lock()

# Thread-safe bounded LRU caches for interactive ROI spectral clicks & generated videos
_image_cache_lock = threading.Lock()
_image_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

_video_registry_lock = threading.Lock()
_video_registry: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def get_detector() -> UniSpectorDetector:
    """Return the singleton UniSpectorDetector, initializing it lazily if needed."""
    global _detector_instance
    if _detector_instance is None:
        with _detector_init_lock:
            if _detector_instance is None:
                logger.info("Initializing UniSpectorDetector...")
                _detector_instance = UniSpectorDetector()
                status = _detector_instance.get_status()
                logger.info(
                    "Model loaded: %s | Demo Mode: %s | Device: %s (%s)",
                    status["active_model"],
                    status["is_demo_mode"],
                    status["device"],
                    status["device_name"],
                )
    return _detector_instance


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await run_in_threadpool(get_detector)
    yield


app = FastAPI(
    title="UniSpector-QC: Real-Time Surface Defect Detection System",
    description="Industrial QC YOLOv11 inference server with UniSpector-inspired 2D FFT radial spectral analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class SpectralROIRequest(BaseModel):
    inspection_id: Optional[str] = Field(default=None, description="Cached image inspection ID")
    image_base64: Optional[str] = Field(default=None, description="Base64 frame (used by webcam snapshots)")
    bbox: List[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    class_name: str = Field(default="ROI")
    confidence: float = Field(default=0.0)
    roi_id: int = Field(default=1)
    show_boxes: bool = Field(default=True)


def _cache_inspection(inspection_id: str, frame_bgr: np.ndarray, detections: List[Dict[str, Any]]) -> None:
    with _image_cache_lock:
        _image_cache[inspection_id] = {
            "frame": frame_bgr,
            "detections": detections,
            "ts": time.time(),
        }
        _image_cache.move_to_end(inspection_id)
        while len(_image_cache) > MAX_CACHED_IMAGES:
            _image_cache.popitem(last=False)


def _get_cached_inspection(inspection_id: str) -> Optional[Dict[str, Any]]:
    with _image_cache_lock:
        entry = _image_cache.get(inspection_id)
        if entry is not None:
            _image_cache.move_to_end(inspection_id)
        return entry


def _register_video(video_id: str, path: Path, mime_type: str, download_name: str) -> None:
    with _video_registry_lock:
        _video_registry[video_id] = {
            "path": path,
            "mime_type": mime_type,
            "download_name": download_name,
        }
        _video_registry.move_to_end(video_id)
        while len(_video_registry) > MAX_STORED_VIDEOS:
            _, evicted = _video_registry.popitem(last=False)
            try:
                evicted_path = Path(evicted["path"])
                if evicted_path.exists():
                    evicted_path.unlink(missing_ok=True)
            except Exception:
                pass


def _open_browser_friendly_writer(
    base_dir: Path,
    job_id: str,
    fps: float,
    width: int,
    height: int,
) -> Tuple[cv2.VideoWriter, Path, str, str]:
    """
    Create an OpenCV VideoWriter choosing the most browser-compatible codec available.
    Returns (writer, output_path, mime_type, codec_name).
    """
    has_ffmpeg = shutil.which("ffmpeg") is not None

    # If ffmpeg is present, write lossless/fast mp4v first and transcode to H.264 yuv420p after.
    if has_ffmpeg:
        raw_path = base_dir / f"{job_id}_raw.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer, raw_path, "video/mp4", "mp4v->h264"

    # Without ffmpeg, probe browser-playable codecs in preference order
    candidates = [
        ("avc1", ".mp4", "video/mp4"),
        ("H264", ".mp4", "video/mp4"),
        ("VP80", ".webm", "video/webm"),
        ("mp4v", ".mp4", "video/mp4"),
    ]
    probe_frame = np.zeros((height, width, 3), dtype=np.uint8)

    for codec, ext, mime in candidates:
        probe_path = base_dir / f"{job_id}_probe{ext}"
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            probe_writer = cv2.VideoWriter(str(probe_path), fourcc, fps, (width, height))
            if probe_writer.isOpened():
                probe_writer.write(probe_frame)
                probe_writer.release()
                if probe_path.exists() and probe_path.stat().st_size > 0:
                    probe_path.unlink(missing_ok=True)
                    final_path = base_dir / f"{job_id}{ext}"
                    writer = cv2.VideoWriter(str(final_path), fourcc, fps, (width, height))
                    if writer.isOpened():
                        return writer, final_path, mime, codec
            else:
                probe_writer.release()
        except Exception:
            pass
        finally:
            probe_path.unlink(missing_ok=True)

    raise RuntimeError("No working OpenCV video codec could be initialized on this system.")


def _transcode_to_h264_if_available(raw_path: Path, final_mp4_path: Path) -> Tuple[Path, str, str]:
    """Transcode an mp4v file to web-standard H.264 (yuv420p + faststart) when ffmpeg exists."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return raw_path, "video/mp4", "mp4v"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(final_mp4_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode == 0 and final_mp4_path.exists() and final_mp4_path.stat().st_size > 0:
        raw_path.unlink(missing_ok=True)
        return final_mp4_path, "video/mp4", "h264"

    logger.warning("ffmpeg transcode failed (rc=%s); keeping raw OpenCV output.", proc.returncode)
    return raw_path, "video/mp4", "mp4v"


@app.get("/", include_in_schema=False)
async def serve_dashboard():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Dashboard frontend not found.")
    return FileResponse(str(index_file), media_type="text/html")


@app.get("/api/health")
@app.get("/api/status")
async def get_status():
    detector = await run_in_threadpool(get_detector)
    return {"ok": True, **detector.get_status()}


@app.post("/api/model/reload")
async def reload_model():
    detector = await run_in_threadpool(get_detector)
    status = await run_in_threadpool(detector.load_model)
    return {"ok": True, "reloaded": True, **status}


@app.post("/api/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    show_boxes: bool = Form(True),
    roi_index: int = Form(0),
):
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 25 MB upload limit.")

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Unsupported or corrupted image file. Please upload JPG, PNG, BMP, or WebP.",
        )

    detector = await run_in_threadpool(get_detector)

    def _run_inference() -> Dict[str, Any]:
        annotated, payload = detector.predict_frame(
            frame_bgr=frame_bgr,
            conf=conf,
            show_boxes=show_boxes,
            include_spectral=True,
            roi_index=roi_index,
        )
        inspection_id = uuid.uuid4().hex[:12]
        _cache_inspection(inspection_id, frame_bgr, payload["detections"])

        return {
            "ok": True,
            "inspection_id": inspection_id,
            "filename": file.filename or "uploaded_image.jpg",
            "annotated_image": encode_image_b64(annotated, ext=".jpg", quality=92),
            "original_image": encode_image_b64(frame_bgr, ext=".jpg", quality=88),
            **payload,
            "model_status": detector.get_status(),
        }

    result = await run_in_threadpool(_run_inference)
    return JSONResponse(content=result)


@app.post("/api/spectral/roi")
async def analyze_roi_spectrum(req: SpectralROIRequest):
    """Compute 2D FFT log-magnitude spectrum & 1D radial frequency profile for any ROI bbox."""

    def _compute() -> Dict[str, Any]:
        frame_bgr: Optional[np.ndarray] = None
        cached_dets: Optional[List[Dict[str, Any]]] = None

        if req.inspection_id:
            entry = _get_cached_inspection(req.inspection_id)
            if entry is not None:
                frame_bgr = entry["frame"]
                cached_dets = entry["detections"]

        if frame_bgr is None and req.image_base64:
            frame_bgr = decode_image_b64(req.image_base64)

        if frame_bgr is None:
            raise HTTPException(
                status_code=404,
                detail="Source frame expired or missing. Please re-run inspection or provide image_base64.",
            )

        spectral = compute_spectral_analysis(
            frame_bgr=frame_bgr,
            bbox=req.bbox,
            class_name=req.class_name,
            confidence=req.confidence,
            roi_id=req.roi_id,
        )
        if spectral is None:
            raise HTTPException(status_code=400, detail="Bounding box is too small for 2D FFT spectral analysis.")

        response: Dict[str, Any] = {"ok": True, "spectral": spectral}
        if cached_dets is not None:
            annotated = draw_detections(
                frame_bgr=frame_bgr,
                detections=cached_dets,
                show_boxes=req.show_boxes,
                selected_roi_id=req.roi_id,
            )
            response["annotated_image"] = encode_image_b64(annotated, ext=".jpg", quality=92)
        return response

    result = await run_in_threadpool(_compute)
    return JSONResponse(content=result)


@app.post("/api/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.35),
    show_boxes: bool = Form(True),
):
    suffix = Path(file.filename or "upload.mp4").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format. Upload an .mp4, .mov, .avi, .mkv, or .webm file.",
        )

    job_id = uuid.uuid4().hex[:12]
    in_path = OUTPUT_VIDEO_DIR / f"{job_id}_in{suffix}"

    total_written = 0
    try:
        with in_path.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 250 MB upload limit.")
                out_fh.write(chunk)
    except HTTPException:
        in_path.unlink(missing_ok=True)
        raise

    detector = await run_in_threadpool(get_detector)

    def _process_video() -> Dict[str, Any]:
        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            in_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Unable to open uploaded video stream.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1.0 or src_fps > 240.0:
            src_fps = 25.0

        if width <= 0 or height <= 0:
            cap.release()
            in_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video has invalid frame dimensions.")

        # Ensure even dimensions for H.264 / yuv420p compatibility
        out_w = width if width % 2 == 0 else width - 1
        out_h = height if height % 2 == 0 else height - 1

        writer, raw_out_path, mime_type, codec_used = _open_browser_friendly_writer(
            OUTPUT_VIDEO_DIR, job_id, src_fps, out_w, out_h
        )

        total_frames = 0
        frames_with_defects = 0
        total_defect_instances = 0
        peak_defects_per_frame = 0
        class_counts: Dict[str, int] = {}
        class_colors: Dict[str, str] = {}
        total_infer_ms = 0.0

        peak_conf = -1.0
        peak_frame_copy: Optional[np.ndarray] = None
        peak_det_info: Optional[Dict[str, Any]] = None

        t_start = time.perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                annotated, meta = detector.predict_frame(
                    frame_bgr=frame,
                    conf=conf,
                    show_boxes=show_boxes,
                    include_spectral=False,
                )

                total_frames += 1
                total_infer_ms += float(meta["inference_ms"])
                n_def = int(meta["defect_count"])
                if n_def > 0:
                    frames_with_defects += 1
                    total_defect_instances += n_def
                    peak_defects_per_frame = max(peak_defects_per_frame, n_def)

                    for det in meta["detections"]:
                        if not det.get("is_defect", True):
                            continue
                        cname = det["class_name"]
                        class_counts[cname] = class_counts.get(cname, 0) + 1
                        class_colors[cname] = det["color"]
                        if det["confidence"] > peak_conf:
                            peak_conf = det["confidence"]
                            peak_frame_copy = frame.copy()
                            peak_det_info = det

                writer.write(annotated)
        finally:
            cap.release()
            writer.release()
            in_path.unlink(missing_ok=True)

        total_elapsed = max(time.perf_counter() - t_start, 1e-4)

        if total_frames == 0:
            raw_out_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Video contained 0 decodable frames.")

        final_path = raw_out_path
        if codec_used == "mp4v->h264":
            final_mp4 = OUTPUT_VIDEO_DIR / f"{job_id}.mp4"
            final_path, mime_type, codec_used = _transcode_to_h264_if_available(raw_out_path, final_mp4)

        stem = Path(file.filename or "video").stem
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)[:48] or "video"
        ext = final_path.suffix
        download_name = f"{safe_stem}_unispector_qc{ext}"
        _register_video(job_id, final_path, mime_type, download_name)

        # Compute peak defect spectral profile across the video
        peak_spectral = None
        if peak_frame_copy is not None and peak_det_info is not None:
            peak_spectral = compute_spectral_analysis(
                frame_bgr=peak_frame_copy,
                bbox=peak_det_info["bbox"],
                class_name=peak_det_info["class_name"],
                confidence=peak_det_info["confidence"],
                roi_id=1,
            )

        sorted_classes = sorted(class_counts.items(), key=lambda kv: kv[1], reverse=True)
        class_breakdown = [
            {"class_name": cname, "count": count, "color": class_colors.get(cname, "#38BDF8")}
            for cname, count in sorted_classes
        ]

        qc_status = "PASS" if total_defect_instances == 0 else "REJECT"
        return {
            "ok": True,
            "video_id": job_id,
            "filename": file.filename or "uploaded_video.mp4",
            "video_url": f"/api/videos/{job_id}",
            "download_url": f"/api/videos/{job_id}?download=1",
            "mime_type": mime_type,
            "codec": codec_used,
            "playable_in_browser": codec_used in {"h264", "avc1", "H264", "VP80"},
            "qc_status": qc_status,
            "summary": {
                "total_frames": total_frames,
                "resolution": {"width": out_w, "height": out_h},
                "source_fps": round(src_fps, 2),
                "duration_sec": round(total_frames / max(src_fps, 1.0), 2),
                "processing_time_sec": round(total_elapsed, 2),
                "processing_fps": round(total_frames / total_elapsed, 1),
                "avg_inference_ms": round(total_infer_ms / max(total_frames, 1), 2),
                "frames_with_defects": frames_with_defects,
                "defect_frame_pct": round((frames_with_defects / max(total_frames, 1)) * 100.0, 1),
                "total_defect_instances": total_defect_instances,
                "peak_defects_per_frame": peak_defects_per_frame,
                "class_breakdown": class_breakdown,
            },
            "peak_spectral": peak_spectral,
            "model_status": detector.get_status(),
        }

    result = await run_in_threadpool(_process_video)
    return JSONResponse(content=result)


@app.get("/api/videos/{video_id}")
async def stream_processed_video(video_id: str, download: int = Query(0)):
    if not re.fullmatch(r"[0-9a-f]{12}", video_id):
        raise HTTPException(status_code=400, detail="Invalid video ID.")

    with _video_registry_lock:
        entry = _video_registry.get(video_id)

    if entry is None:
        raise HTTPException(status_code=404, detail="Processed video not found or expired.")

    file_path = Path(entry["path"])
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Processed video file is no longer on disk.")

    headers = {}
    if download == 1:
        headers["Content-Disposition"] = f'attachment; filename="{entry["download_name"]}"'

    return FileResponse(
        path=str(file_path),
        media_type=entry["mime_type"],
        headers=headers,
    )


@app.websocket("/ws/webcam")
async def websocket_webcam_inference(websocket: WebSocket):
    """Real-time browser webcam inference stream over WebSocket."""
    await websocket.accept()
    detector = await run_in_threadpool(get_detector)
    ema_fps = 0.0
    last_frame_ts = time.perf_counter()

    try:
        while True:
            data = await websocket.receive_json()
            img_b64 = data.get("image")
            if not img_b64:
                await websocket.send_json({"ok": False, "error": "Missing image payload."})
                continue

            conf = float(data.get("conf", detector.default_conf))
            show_boxes = bool(data.get("show_boxes", True))
            include_spectral = bool(data.get("include_spectral", False))
            roi_index = int(data.get("roi_index", 0))

            def _infer_ws() -> Dict[str, Any]:
                frame_bgr = decode_image_b64(img_b64)
                annotated, payload = detector.predict_frame(
                    frame_bgr=frame_bgr,
                    conf=conf,
                    show_boxes=show_boxes,
                    include_spectral=include_spectral,
                    roi_index=roi_index,
                )
                return {
                    "ok": True,
                    "annotated_image": encode_image_b64(annotated, ext=".jpg", quality=78),
                    **payload,
                }

            try:
                result = await run_in_threadpool(_infer_ws)
            except Exception as exc:
                await websocket.send_json({"ok": False, "error": str(exc)})
                continue

            now = time.perf_counter()
            loop_fps = 1.0 / max(now - last_frame_ts, 1e-4)
            last_frame_ts = now
            ema_fps = loop_fps if ema_fps == 0.0 else (0.75 * ema_fps + 0.25 * loop_fps)
            result["stream_fps"] = round(ema_fps, 1)

            await websocket.send_json(result)
    except WebSocketDisconnect:
        logger.info("Webcam WebSocket client disconnected cleanly.")
    except Exception as exc:
        logger.warning("Webcam WebSocket closed with error: %s", exc)
        try:
            await websocket.close()
        except Exception:
            pass

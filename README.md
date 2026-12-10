# UniSpector-QC: Real-Time Surface Defect Detection System

An end-to-end industrial Quality Control (QC) computer vision pipeline and real-time web application built with **Ultralytics YOLOv11**, **FastAPI**, **WebSockets**, and a **2D FFT Radial Spectral Inspector** inspired by the **SSPE (Spectral-Spatial Prompt Enhancement)** concept in *UniSpector (Kim et al., CVPR 2026)*.

---

## Key Capabilities

- **Instant Demo Mode Fallback**: Automatically loads custom trained weights at `weights/best.pt` when available. If absent, seamlessly falls back to pretrained `yolo11n.pt` and surfaces a clear amber status banner so the app can be demonstrated immediately out of the box.
- **3-Mode Industrial QC Web Dashboard (`app/`)**:
  1. **Real-Time Webcam**: Captures browser frames via `getUserMedia`, streams over WebSocket (`/ws/webcam`) to FastAPI for live YOLOv11 inference, and renders annotated frames + smoothed FPS on an HTML5 `<canvas>`.
  2. **Image Inspection**: Drag-and-drop, file browse, or `Ctrl+V` clipboard paste with automated `PASS` / `REJECT` QC verdict, Original vs. Annotated toggle, and clickable defect manifest.
  3. **Video Inspection**: Frame-by-frame `.mp4`/`.mov`/`.avi`/`.webm` YOLOv11 annotation with playable/downloadable output video, per-class defect breakdown, and peak-defect spectral analysis.
- **UniSpector-Inspired Spectral Inspector (SSPE Concept)**:
  - Crops any detected defect ROI patch, applies zero-mean normalization + a separable **2D Hann window**, computes the centered **2D Fast Fourier Transform (FFT)** log-magnitude spectrum (`log(1 + |F|)`), and azimuthally integrates energy via **concentric ring averaging** to extract an orientation-invariant **1D Radial Frequency Profile** alongside **High-Frequency Energy Ratio (HFER)**, **Spectral Entropy**, **Peak Spatial Frequency**, and **Angular Anisotropy Index**.
- **Complete CLI & Training Toolkit (`scripts/`)**:
  - `scripts/capture_dataset.py`: Webcam dataset collector producing a YOLO-formatted dataset ready for Roboflow or Label Studio.
  - `scripts/train.py`: YOLOv11 transfer-learning pipeline logging industrial metrics (`mAP50`, `mAP50-95`, `Precision`, `Recall`, `F1`) and exporting `weights/best.pt`.
  - `scripts/detect.py`: Standalone OpenCV CLI inspector supporting `--source image`, `--source video`, and `--source webcam` with live HUD, FPS counter, and optional `--spectral` FFT panel.

---

## Project Structure

```text
unispector-qc/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, REST endpoints & WebSocket real-time inference
│   ├── detector.py          # YOLOv11 wrapper + 2D FFT radial spectrum extractor
│   └── static/
│       └── index.html       # Dark-mode Industrial QC Dashboard (Tailwind + Chart.js)
├── scripts/
│   ├── capture_dataset.py   # Webcam image collector for building custom dataset
│   ├── train.py             # YOLOv11 transfer learning script
│   └── detect.py            # CLI inference for image, video, and webcam
├── dataset/
│   ├── data.yaml            # YOLO dataset config (classes: scratch, dent, abrasion, damage)
│   ├── classes.txt          # Class list for Label Studio / LabelImg
│   ├── images/{train,val}/
│   └── labels/{train,val}/
├── weights/                 # Place trained best.pt here (auto-detected on startup)
├── requirements.txt
├── Dockerfile               # Ready for Hugging Face Spaces / Render / Railway
└── README.md
```

---

## 1. Quick Start (Instant Demo Mode)

### Prerequisites
- Python 3.10+ (CUDA GPU automatically used when available; CPU supported out of the box)

### Install Dependencies
```bash
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Launch the Web Dashboard
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.
Without `weights/best.pt`, the system starts immediately in **Demo Mode** using pretrained `yolo11n.pt`.

---

## 2. Custom Surface Defect Pipeline

### Step A — Collect Custom Dataset Images
Capture raw frames from your inspection camera directly into `dataset/images/{train,val}`:
```bash
python scripts/capture_dataset.py --camera 0 --output dataset --val-ratio 0.2
```
Interactive preview controls:
- `SPACE`: Capture clean raw image
- `T`: Toggle active split (`train` / `val`)
- `C`: Cycle defect filename tag (`scratch`, `dent`, `abrasion`, `damage`, `good`)
- `A`: Toggle auto-capture burst mode
- `G`: Toggle framing reticle guide (never burned into saved images)
- `Q` / `ESC`: Exit and view session summary

### Step B — Annotate in Roboflow or Label Studio
1. Upload `dataset/images/train` and `dataset/images/val` to **Roboflow** or **Label Studio**.
2. Draw bounding boxes for your defect classes (`scratch`, `dent`, `abrasion`, `damage`).
3. Export annotations in **YOLO / YOLOv11** format and place `.txt` label files into:
   - `dataset/labels/train/`
   - `dataset/labels/val/`
4. Verify class names match `dataset/data.yaml`.

### Step C — Train YOLOv11 via Transfer Learning
```bash
python scripts/train.py --data dataset/data.yaml --model yolo11n.pt --epochs 50 --imgsz 640 --batch 16
```
Useful flags:
- `--freeze 10` — Freeze early backbone layers when training on a small dataset (< 300 images).
- `--device 0` or `--device cpu` — Override automatic CUDA selection.
- `--model yolo11s.pt` — Upgrade to a larger backbone if extra accuracy is preferred over peak FPS.

After training completes:
- Industrial metrics (`mAP50`, `mAP50-95`, `Precision`, `Recall`, `F1 Score`) are printed and saved to `weights/training_metrics.json`.
- Best weights are automatically exported to `weights/best.pt`.
- Click **Reload Weights** in the web dashboard (or restart the server) to automatically switch from Demo Mode to Custom Defect Detection.

---

## 3. Standalone CLI Detection

```bash
# Real-time webcam inspection with live HUD & FPS counter
python scripts/detect.py --source webcam --conf 0.35

# Webcam inspection with live side-by-side 2D FFT spectral inspector window
python scripts/detect.py --source webcam --conf 0.35 --spectral

# Single image inspection (saves annotated output to outputs/)
python scripts/detect.py --source image --input path/to/part.jpg --save

# Video file inspection (headless mode supported via --no-show)
python scripts/detect.py --source video --input path/to/conveyor.mp4 --save
```
Live OpenCV hotkeys during webcam/video preview: `[B]` toggle bounding boxes, `[+]`/`[-]` adjust confidence threshold, `[S]` save snapshot + FFT panel, `[Q]` quit.

---

## 4. API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the Industrial QC Dashboard SPA |
| `/api/status` | `GET` | Returns active weights, Demo Mode state, CUDA/CPU hardware, and class list |
| `/api/model/reload` | `POST` | Re-checks `weights/best.pt` and hot-reloads the model |
| `/api/detect/image` | `POST` | Multipart upload (`file`, `conf`, `show_boxes`, `roi_index`) returning annotated image, detections, QC verdict, and ROI 2D FFT spectrum |
| `/api/spectral/roi` | `POST` | Computes 2D FFT magnitude spectrum & 1D radial profile for any ROI bbox |
| `/api/detect/video` | `POST` | Multipart upload (`file`, `conf`, `show_boxes`) returning annotated video URL, summary counts, and peak-defect spectrum |
| `/api/videos/{id}` | `GET` | Streams or downloads (`?download=1`) processed video output |
| `/ws/webcam` | `WS` | Bi-directional JSON WebSocket for low-latency real-time webcam inference |

---

## 5. Docker & Cloud Deployment

Build and run locally with Docker:
```bash
docker build -t unispector-qc .
docker run -p 7860:7860 unispector-qc
```
Then open **[http://localhost:7860](http://localhost:7860)**.

### Deploy to Hugging Face Spaces / Render / Railway
- **Hugging Face Spaces**: Create a new Space using the **Docker** SDK, push this repository, and the included `Dockerfile` automatically serves on port `7860` with `ffmpeg` H.264 video transcoding and pre-cached `yolo11n.pt`.
- **Render / Railway**: Connect the repository as a Docker Web Service; the container automatically honors the platform-injected `$PORT` environment variable.

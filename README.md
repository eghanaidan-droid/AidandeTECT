# Face Detector

A production-oriented face detection application built with **Streamlit** and a
**custom-trained Ultralytics YOLO** model. Upload a photograph or capture one
with your device camera, tune the detection thresholds, and inspect annotated
results with per-face confidence scores — all processed locally on your machine.

The application is *face detection only*: it reports bounding boxes and
confidence scores. It does not identify people, and it never sends images to an
external service.

---

## Contents

- [Overview](#overview)
- [Features](#features)
- [Technology stack](#technology-stack)
- [Requirements](#requirements)
- [Installation (Windows PowerShell)](#installation-windows-powershell)
- [Installing the model](#installing-the-model)
- [Running the application](#running-the-application)
- [Using the application](#using-the-application)
- [Configuration](#configuration)
- [Testing and code quality](#testing-and-code-quality)
- [CPU and GPU compatibility](#cpu-and-gpu-compatibility)
- [Project structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Privacy and security](#privacy-and-security)
- [FAQ](#faq)

---

## Screens

| | |
| --- | --- |
| ![Home](docs/screenshots/01-home.png) | ![Image detection](docs/screenshots/02-image-detection-model-missing.png) |
| Home — branding, model status, session summary | Image detection before the model is installed |
| ![Preview](docs/screenshots/06-image-detection-preview.png) | ![Settings](docs/screenshots/03-settings-advanced.png) |
| Upload preview with the detection action | Settings with advanced options expanded |

More captures (camera, history) are in `docs/screenshots/`.

## Overview

The application ships as a single unified Python program. There is no separate
frontend, backend or REST API: Streamlit renders the interface, and the same
process performs validation, image processing and YOLO inference.

The trained weights are supplied by you. Place `best.pt` in the `models/` folder
and detection becomes available — no source changes, no reinstall. Until then
the application starts normally, shows a clear model-status notice, and disables
every detection action.

## Features

| Area | What you get |
| --- | --- |
| Home | Product overview, live model status, session summary, entry points |
| Image detection | JPG/JPEG/PNG/WebP upload, preview, confidence slider, advanced IoU + inference size, annotated result, face table, face crops, original/processed comparison, PNG & JPEG download, reset |
| Camera | Still photo capture (Stable), retake, download; separate *Live detection* tab for streaming frames |
| History | Session-only records (time, source, image, faces, mean confidence, inference ms, status), CSV and JSON export, clear with confirmation |
| Settings | Confidence, IoU, box visibility, label visibility, box colour, inference size, device selection, model reload/unload, limits reference |
| Robustness | File size limits, content sniffing, EXIF orientation, decompression-bomb protection, dimension limits, graceful errors, logging |

## Technology stack

- **Python 3.10+**
- **Streamlit** — entire application interface
- **Ultralytics YOLO** — model loading and inference (model runtime)
- **OpenCV** — annotation drawing and image conversions
- **Pillow** — decoding, EXIF orientation, encoding downloads
- **NumPy** — array handling
- **Pytest** — automated tests
- **Ruff** — linting and formatting

## Requirements

| | Minimum | Recommended |
| --- | --- | --- |
| Python | 3.10 | 3.11 – 3.12 |
| RAM | 2 GB | 8 GB |
| Disk | 500 MB app + model + (optional) PyTorch | +2 GB for CPU PyTorch |
| GPU | not required | CUDA 12.x capable GPU for faster inference |

> `requirements.txt` contains only the application dependencies. The model
> runtime (Ultralytics + PyTorch) lives in `requirements-model.txt` so the app
> can be installed and started before the model is available.

## Installation (Windows PowerShell)

```powershell
# 1. Get the project and enter it
cd path\to\face-detector

# 2. Create and activate a virtual environment
python -m venv .venv

.\.venv\Scripts\Activate.ps1

# 3. Install the application
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Install the model runtime (inference only)
python -m pip install -r requirements-model.txt
```

If PowerShell blocks activation with an execution-policy error, run once:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate again.

### macOS / Linux equivalents

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-model.txt
```

### GPU (CUDA) PyTorch

`pip install torch` installs the default wheel for your platform. For a specific
CUDA build, install PyTorch first, then the rest:

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-model.txt
```

## Installing the model

1. Copy your trained Ultralytics detection weights into the project:

   ```powershell
   Copy-Item -Path "C:\path\to\your\best.pt" -Destination ".\models\best.pt"
   ```

2. Start (or restart) the application and open **Settings → Detection model**.
   Press **Reload model**. A full restart works too.

The application validates the file before using it:

- the file exists, is non-empty and under the configured size limit;
- the header looks like an Ultralytics/PyTorch checkpoint;
- `ultralytics.YOLO(...)` can load it;
- the model task is `detect`.

If any check fails, detection stays disabled and the interface explains what to
fix. No weights, datasets or downloads are bundled with this project.

## Running the application

```powershell
python -m streamlit run app/main.py
```

The app opens at <http://localhost:8501>. To use another port:

```powershell
python -m streamlit run app/main.py --server.port 8600
```

Equivalent shortcuts:

```powershell
python -m app                      # same app through the package launcher
make run                           # if make is available
```

## Using the application

1. **Home** — confirms whether the model is installed and links to the
   workspace.
2. **Image detection** — upload a photo, then press **Detect faces**. The
   confidence slider is in the sidebar; IoU and inference size live under
   *Advanced settings*.
3. **Camera → Still capture** — allow camera access, take a photo, press
   **Detect faces**, then **Retake photo** or download the annotated image.
4. **Camera → Live detection** — opt-in streaming mode. Each frame is analysed
   in memory and is *not* added to history.
5. **History** — review this session's runs, export as CSV/JSON, or clear.
6. **Settings** — set defaults, pick CPU/GPU, reload the model.

Terminology used in the interface:

- **Confidence** — the model's score for one detection (0–100%). It is *not*
  model accuracy.
- **IoU threshold** — overlap used to merge duplicate boxes.
- **Inference size** — the square resolution the model sees; larger finds
  smaller faces but is slower.

## Configuration

Optional. Copy `.env.example` to `.env` and edit; every value has a safe default.

| Variable | Default | Purpose |
| --- | --- | --- |
| `FACE_MODEL_PATH` | `models/best.pt` | Weights location |
| `FACE_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0`, `mps` |
| `FACE_DEFAULT_CONFIDENCE` | `0.35` | Initial confidence threshold |
| `FACE_DEFAULT_IOU` | `0.45` | Initial IoU threshold |
| `FACE_DEFAULT_IMGSZ` | `640` | Initial inference size |
| `FACE_MAX_DETECTIONS` | `300` | Upper bound of detections per image |
| `FACE_MAX_UPLOAD_BYTES` | `20971520` | Upload cap (20 MB) |
| `FACE_MAX_IMAGE_PIXELS` | `50000000` | Decompression-bomb guard |
| `FACE_MAX_IMAGE_DIMENSION` | `12000` | Longest side allowed |
| `FACE_MIN_IMAGE_DIMENSION` | `32` | Shortest side allowed |
| `FACE_MODEL_MAX_BYTES` | `536870912` | Model size guard (512 MB) |
| `FACE_HISTORY_LIMIT` | `100` | Records kept per session |
| `FACE_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

Streamlit-level settings (port, upload limit, theme, toolbar) live in
`.streamlit/config.toml`.

## Testing and code quality

```powershell
python -m pip install -r requirements-dev.txt

python -m pytest                      # 193 tests
python -m pytest --cov=app            # with coverage
python -m ruff check .                # lint
python -m ruff format --check .       # formatting
```

Every test run uses **mocked inference output** — no real model is required and
no fabricated detections can reach the interface. See `docs/DELIVERY.md` for the
full verification log (tests, lint, browser checks, coverage). Tests cover model discovery,
invalid/missing model handling, device selection, caching and reload, image
validation (formats, corruption, EXIF, size/dimension limits), result parsing,
bounding-box clamping, threshold validation, history storage, CSV/JSON export,
application startup, navigation and interface copy.

## CPU and GPU compatibility

| Device | Selection | Notes |
| --- | --- | --- |
| CPU | `auto` (no GPU) or `cpu` | Works everywhere. Expect ~60–250 ms per image at 640 px on a modern laptop CPU. |
| NVIDIA GPU (CUDA) | `auto` or `cuda:0` | Detected automatically. Requires a CUDA-enabled PyTorch build. |
| Apple Silicon (MPS) | `auto` or `mps` | Uses Metal. Some operators fall back to CPU. |

Device changes take effect when the model is (re)loaded — use **Settings →
Reload model**. If the requested device is unavailable, the engine falls back to
CPU and records the reason in the log.

## Project structure

```
face-detector/
├── .streamlit/
│   └── config.toml             # Streamlit theme + server settings
├── app/
│   ├── main.py                 # unified entry point
│   ├── __main__.py             # `python -m app` launcher
│   ├── __init__.py
│   ├── components/
│   │   ├── navigation.py       # sidebar, brand, inline navigation
│   │   ├── image_preview.py    # upload surface, comparison, downloads
│   │   └── detection_results.py# metrics, tables, crops, notices
│   ├── core/
│   │   ├── config.py           # paths, limits, .env loading
│   │   ├── logging_config.py   # rotating log file
│   │   ├── errors.py           # user-facing domain errors
│   │   ├── validation.py       # upload + threshold validation
│   │   ├── image_processing.py # annotation, conversion, encoding
│   │   ├── model_loader.py     # discovery, validation, cache, device
│   │   ├── detector.py         # inference engine + result parsing
│   │   └── history.py          # session history + CSV/JSON export
│   ├── ui/
│   │   ├── theme.py            # design tokens + stylesheet
│   │   ├── styles.py           # style entry point alias
│   │   ├── state.py            # session state, settings, navigation
│   │   └── workflow.py         # shared detection run
│   └── views/
│       ├── home.py
│       ├── detection.py
│       ├── camera.py
│       ├── history.py
│       └── settings.py
├── config/                     # reserved for deployment presets
├── docs/
│   └── DELIVERY.md             # test log, verification notes
├── metrics/                    # reserved for benchmark output (empty)
├── models/
│   ├── .gitkeep
│   └── README.md               # how to install best.pt
├── tests/                      # pytest suite (mocked inference only)
├── .env.example
├── .gitignore
├── Makefile
├── pyproject.toml              # packaging, pytest, ruff
├── README.md
├── requirements.txt
├── requirements-dev.txt
└── requirements-model.txt
```

## Troubleshooting

**"Detection model not installed"**
`models/best.pt` is missing. Copy the file there, then **Settings → Reload
model**.

**"This file does not appear to be an Ultralytics weight (.pt)"**
The file is not a valid checkpoint (or is an `onnx`/`engine`/HTML download page).
Use the `.pt` produced by a YOLO training run.

**"The uploaded file is … the limit is 20 MB"**
Downscale the photo or raise `FACE_MAX_UPLOAD_BYTES` (and `maxUploadSize` in
`.streamlit/config.toml`).

**`ModuleNotFoundError: No module named 'ultralytics'`**
Install the model runtime: `python -m pip install -r requirements-model.txt`.

**`ModuleNotFoundError: No module named 'cv2'`** (on a desktop)
`opencv-python-headless` is used by default. On a workstation that needs GUI
support, `python -m pip install opencv-python` instead.

**Port 8501 already in use**
`python -m streamlit run app/main.py --server.port 8600`

**PowerShell: "running scripts is disabled on this system"**
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`

**Detection is slow**
Use a smaller inference size (416/512), close other GPU workloads, or set
`FACE_DEVICE=cpu` to avoid CUDA initialisation overhead on tiny images.

**No faces are found**
Lower the confidence threshold (sidebar or Settings), try a larger inference
size, and use a brighter, less blurred photograph. The application only reports
what the model actually returned.

**Where are the logs?**
`logs/face_detector.log` (rotated at 2 MB, 3 backups). The interface never shows
stack traces.

## Privacy and security

- All processing is local; no image leaves the machine and no external API is
  called.
- Images live in memory for the current browser session only. They are never
  written to disk, and detection history stores metadata, not pixels.
- Exports are generated on demand from session records; nothing is persisted
  server-side.
- Uploads are validated by size, extension, declared MIME type, real file
  signature, dimensions and pixel count before decoding.
- Session state is per browser session, so users never see each other's results.
- Errors surface as short messages; technical detail goes to the log file only.

## FAQ

**Does it recognise who is in the photo?**
No. It detects faces (boxes + confidence). No identity, embedding or matching.

**Can I use a model trained on more than one class?**
Yes. Any YOLO *detect* model works; detections are presented as faces and a
notice appears if the model reports several classes.

**Does it retrain or download models?**
Never. Only the file you place in `models/` is loaded.

**Can I change the confidence per image without changing defaults?**
Yes — the slider in the detection screen's sidebar affects the current
analysis; Settings changes the default for new analyses.

---

Licence: MIT. Face detection only — no identity recognition.

# models/

This folder holds the trained detection weights. **The weights are not part of
the repository** — they are supplied manually.

## Required file

```
models/best.pt
```

`best.pt` must be a detection model exported by Ultralytics YOLO
(e.g. a model trained with `task=detect`, such as `yolov8n.pt`, `yolo11n.pt`).
A single-class `face` model is expected, but any detect model will run: every
detection is presented as a face.

## Installing the model

1. Copy your trained weights into this folder and name the file `best.pt`.
2. In the running application open **Settings → Detection model** and press
   **Reload model** (a full restart also works).

```powershell
Copy-Item -Path "C:\path\to\your\best.pt" -Destination ".\models\best.pt"
```

## Validation performed on load

The application checks that the file:

- exists and is not empty,
- is below the configured size limit (512 MB by default),
- starts with a valid checkpoint header (a ZIP/`PK` or pickle header),
- loads with `ultralytics.YOLO(...)`,
- reports `task == "detect"`.

If any check fails, detection stays disabled and the interface explains what to
fix. No weights, datasets or downloads are bundled with this project.

## Reference layout

```
models/
├── .gitkeep
├── README.md   <- this file
└── best.pt     <- added by you
```

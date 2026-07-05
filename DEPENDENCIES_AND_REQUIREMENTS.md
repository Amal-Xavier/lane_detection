# Lane Detection — Dependencies & Requirements

Analysis of the `lane_detection` project: external packages, standard library usage, internal modules, runtime assets, and environment setup.

---

## Project Structure

```
lane_detection/
├── DEPENDENCIES_AND_REQUIREMENTS.md   (this file)
└── lane_detection/
    ├── lane_detection.py              Main pipeline entry point
    ├── CameraCalibration.py           Camera undistortion via chessboard calibration
    ├── Thresholding.py                Lane marking extraction (color, Sobel, ROI)
    ├── PerspectiveTransformation.py   Bird's-eye view warp / inverse warp
    └── LaneLines.py                     Sliding-window polyfit, Hough fallback, overlay
```

---

## Python Version

| Requirement | Notes |
|-------------|-------|
| **Python 3.7+** | Uses f-strings and modern syntax. Python 3.8–3.11 recommended for broad OpenCV/NumPy compatibility. |

No `pyproject.toml`, `setup.py`, or existing `requirements.txt` was found in the repository.

---

## External Dependencies (pip)

These must be installed via pip (or conda). All other imports come from the Python standard library.

| Package | Import name | Used in | Purpose |
|---------|-------------|---------|---------|
| **opencv-python** | `cv2` | All modules | Video I/O, image processing, calibration, perspective transform, Hough lines, UI windows |
| **numpy** | `numpy` | All modules | Arrays, polynomial fitting, histograms, math operations |

### Suggested `requirements.txt`

```text
numpy>=1.21.0,<2.0.0
opencv-python>=4.5.0,<5.0.0
```

### Install commands

```bash
pip install numpy opencv-python
```

Or from a requirements file:

```bash
pip install -r requirements.txt
```

### Optional alternatives

| Package | When to use |
|---------|-------------|
| **opencv-contrib-python** | Drop-in replacement if contrib modules (e.g. extra trackers) are needed; not required by current code. |
| **opencv-python-headless** | Server/CI only — **not** suitable here because the pipeline uses `cv2.imshow()` and keyboard input. |

---

## Standard Library Dependencies

No installation required.

| Module | Used in | Purpose |
|--------|---------|---------|
| `os` | `lane_detection.py`, `CameraCalibration.py` | Paths, directories, debug frame output |
| `time` | `lane_detection.py` | FPS / performance timing |
| `collections.deque` | `lane_detection.py` | Rolling frame-time window for FPS |
| `glob` | `CameraCalibration.py` | Load calibration images (`*.jpg`) |
| `pickle` | `CameraCalibration.py` | Cache/load calibration matrix |
| `traceback` | `lane_detection.py` | Error reporting |

---

## Internal Module Dependencies

Module dependency graph (local imports):

```
lane_detection.py
├── CameraCalibration
├── Thresholding
├── PerspectiveTransformation
└── LaneLines
```

| Module | Depends on |
|--------|------------|
| `lane_detection.py` | `CameraCalibration`, `Thresholding`, `PerspectiveTransformation`, `LaneLines` |
| `CameraCalibration.py` | — (leaf) |
| `Thresholding.py` | — (leaf) |
| `PerspectiveTransformation.py` | — (leaf) |
| `LaneLines.py` | — (leaf) |

### Import path note

`lane_detection.py` currently imports:

```python
from scripts.lane_detection.CameraCalibration import CameraCalibration
from scripts.lane_detection.Thresholding import Thresholding
from scripts.lane_detection.PerspectiveTransformation import PerspectiveTransformation
from scripts.lane_detection.LaneLines import LaneLines
```

The source files live under `lane_detection/`, not `scripts/lane_detection/`. To run the project you must either:

- Place the package under a `scripts/lane_detection/` layout and run from the parent of `scripts/`, or
- Change imports to relative/local paths (e.g. `from CameraCalibration import CameraCalibration`) and run from `lane_detection/`.

---

## Runtime Data & Asset Requirements

| Asset | Path (as referenced in code) | Required | Description |
|-------|------------------------------|----------|-------------|
| Input video | `test_video/project_video.mp4` | **Yes** (for default `__main__`) | Driving footage for lane detection |
| Calibration images | `camera_cal/*.jpg` | Optional | Chessboard photos for camera calibration |
| Calibration cache | `camera_cal/calibration_cache.pkl` | Optional | Pickled `camera_matrix` and `dist_coeffs`; loaded if present |
| Debug output dir | `debug_frames/` | Auto-created | Saved every 30 frames when pipeline runs |

### Camera calibration parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `calibration_dir` | `'camera_cal'` | Folder with chessboard `.jpg` images |
| `nx` | `9` | Inner corners along width |
| `ny` | `6` | Inner corners along height |

If calibration is missing or fails, the pipeline continues without undistortion (with a warning).

---

## System Requirements

| Requirement | Details |
|-------------|---------|
| **OS** | Windows, Linux, or macOS with a display (GUI) |
| **Display** | Required for `cv2.imshow()` and key controls (`q`, `d`, `s`) |
| **OpenCV video codecs** | Depends on OS; MP4 support usually needs bundled FFmpeg (included with many `opencv-python` wheels) |

---

## OpenCV Features Used (by module)

| Module | OpenCV capabilities |
|--------|---------------------|
| **CameraCalibration** | `imread`, `cvtColor`, `findChessboardCorners`, `cornerSubPix`, `calibrateCamera`, `projectPoints`, `undistort`, `getOptimalNewCameraMatrix` |
| **Thresholding** | Color spaces (HSV, HLS, RGB, GRAY), `inRange`, Sobel, Canny, morphology, CLAHE, adaptive threshold, `fillPoly`, bilateral filter |
| **PerspectiveTransformation** | `getPerspectiveTransform`, `warpPerspective`, histogram equalization, `hconcat` |
| **LaneLines** | Sliding-window visualization, `HoughLinesP`, `fillPoly`, `putText` |
| **lane_detection.py** | `VideoCapture`, `imshow`, `imwrite`, `addWeighted`, `resize`, window management |

---

## Pipeline Configuration (from code)

| Setting | Default | Location |
|---------|---------|----------|
| `debug_mode` | `False` | `LaneDetectionPipeline.__init__` |
| `smoothing_window` | `8` | `LaneLines` instance in pipeline |
| `frame_skip` | `1` | Process every frame |
| ROI / perspective points | Derived from frame width/height | `Thresholding`, `PerspectiveTransformation` |

---

## Quick Start Checklist

1. Install Python 3.7+.
2. Run: `pip install numpy opencv-python`
3. Fix or align import paths (`scripts.lane_detection` vs local `lane_detection/`).
4. Provide `test_video/project_video.mp4` (or pass another path to `LaneDetectionPipeline`).
5. Optionally add chessboard images under `camera_cal/` for undistortion.
6. Run: `python lane_detection/lane_detection.py` (from the correct working directory for your import layout).

---

## Summary

| Category | Count | Items |
|----------|-------|-------|
| **Required pip packages** | 2 | `numpy`, `opencv-python` |
| **Standard library modules** | 6 | `os`, `time`, `collections`, `glob`, `pickle`, `traceback` |
| **Local Python modules** | 4 | `CameraCalibration`, `Thresholding`, `PerspectiveTransformation`, `LaneLines` |
| **External data files** | 1+ | Video file; optional calibration images/cache |

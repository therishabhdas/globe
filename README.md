# 3D Earth Globe (Webcam + Hand Tracking)

Real-time, webcam-controlled 3D Earth globe built with Python, OpenCV, NumPy, and the MediaPipe Hand Landmarker Tasks API.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Ensure `assets/earth.jpg` is present (already included in the repository).
3. On first run, the MediaPipe Hand Landmarker model (`hand_landmarker.task`) is automatically downloaded to `models/hand_landmarker.task` if missing.

## Run

```bash
python -m src.app
```

### Controls
- **Pinch with both hands** (thumb tip + index tip): Show the 3D Earth globe at the midpoint between both pinches, scaled by the distance between them.
- **Release either pinch**: Hide the globe.
- **`R`**: Reset the globe state.
- **`Q` or `Esc`**: Quit.

## Tests

```bash
pytest
```

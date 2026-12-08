<div align="center">

# SafeDrive — Real-Time Drowsiness Detection

### Computer vision for driver fatigue awareness

A Python-based computer vision prototype that monitors facial landmarks from a webcam, detects sustained eye closure and yawning patterns, and provides visual and audible alerts.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![dlib](https://img.shields.io/badge/dlib-Facial_Landmarks-2563EB?style=flat-square)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Status-Research_Prototype-6366F1?style=flat-square)

</div>

## Overview

Driver fatigue can reduce attention and reaction time. SafeDrive explores a camera-based approach to identifying visible cues associated with drowsiness, without requiring wearable sensors.

The application uses dlib's pre-trained 68-point facial landmark predictor, geometric measurements of the eyes and mouth, and a frame-based alert policy. OpenCV captures and processes video, Streamlit provides the interface, and Pygame plays an audible warning.

SafeDrive is an educational prototype, not a validated driver-monitoring or vehicle safety system.

## Key features

- **Live webcam processing:** Captures video through OpenCV and converts frames to grayscale for face detection.
- **Facial landmark extraction:** Uses dlib to identify eye and mouth landmarks.
- **Eye closure detection:** Calculates the average Eye Aspect Ratio (EAR) across both eyes.
- **Yawning detection:** Calculates a Mouth Aspect Ratio (MAR) from selected mouth landmarks.
- **Temporal filtering:** Requires repeated threshold violations before issuing an alert.
- **Audio and visual warnings:** Displays Streamlit warnings and plays an MP3 alert through Pygame.
- **Alert cooldown:** Limits repeated audio alerts using a shared cooldown timer.
- **Landmark visualization:** Overlays eye and mouth landmark points on the live video feed.

## System architecture

```mermaid
flowchart TD
    A[Local webcam] --> B[OpenCV frame capture]
    B --> C[Grayscale conversion]
    C --> D[dlib frontal face detector]
    D --> E[68-point landmark predictor]
    E --> F[Eye Aspect Ratio]
    E --> G[Mouth Aspect Ratio]
    F --> H[Threshold checks and frame counters]
    G --> H
    H --> I{Sustained signal and cooldown elapsed?}
    I -->|Yes| J[Visual warning and audio alert]
    I -->|No| K[Continue monitoring]
    E --> L[Landmark overlay]
    L --> M[Streamlit video display]
```

## Detection approach

### Eye Aspect Ratio (EAR)

EAR compares vertical eye opening with horizontal eye width. The application computes this measurement for both eyes and takes their average.

For six ordered eye landmarks, the calculation is:

```math
EAR = \frac{\lVert p_2-p_6\rVert + \lVert p_3-p_5\rVert}{2\lVert p_1-p_4\rVert}
```

Sustained low EAR is treated as a possible eye-closure signal.

### Mouth Aspect Ratio (MAR)

The mouth measurement uses two vertical distances divided by twice the horizontal distance. With zero-based indices within the extracted mouth landmark array, the implementation is:

```math
MAR = \frac{\lVert m_2-m_{10}\rVert + \lVert m_4-m_8\rVert}{2\lVert m_0-m_6\rVert}
```

Sustained high MAR is treated as a possible yawning signal.

### Alert policy

| Parameter | Current default | Purpose |
| --- | --- | --- |
| EAR threshold | 0.25 | Increment eye-closure counter below this value |
| MAR threshold | 0.8 | Increment mouth-opening counter above this value |
| Consecutive count | 15 | Minimum number of qualifying face observations before alerting |
| Alert cooldown | 5 seconds | Minimum interval enforced between alerts |

Counters reset when their corresponding measurement no longer violates the threshold for a detected face. Both alert types share a cooldown timer.

The counter is frame-based for a single detected face, rather than an elapsed-time measurement. The current implementation does not maintain separate counters for multiple faces or reset counters when no face is detected.

These values are prototype defaults, not clinically or experimentally validated fatigue thresholds.

## Technology stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| Video capture and processing | OpenCV |
| Face detection and landmark prediction | dlib |
| Numerical geometry | NumPy |
| Interactive interface | Streamlit |
| Audio playback | Pygame |

The application combines a pre-trained landmark model with deterministic geometric rules; it does not train a custom drowsiness classification model.

## Getting started

### Prerequisites

- A local Python environment with a compatible version of dlib.
- A webcam and an available audio output device.
- The landmark predictor file and alert MP3 in the project root (both are included in the current repository).
- Native C++ build tools and CMake may be needed if dlib cannot be installed from a compatible wheel.

### 1. Clone the repository

```bash
git clone https://github.com/FnuRuchika/SafeDriveDrowsinessDetection.git
cd SafeDriveDrowsinessDetection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install streamlit opencv-python numpy pygame dlib
```

The repository currently does not provide a pinned requirements file. Dependency installation, particularly dlib, can vary by operating system and Python version.

If the predictor file is missing, the application references the [original dlib landmark model download](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2). Extract the archive into the project root.

### 4. Launch SafeDrive

```bash
python -m streamlit run app.py
```

Open the local address printed by Streamlit, typically `http://localhost:8501`.

Select **Start Detection** and grant local camera access if prompted. Demonstrate eye closure and mouth opening only while seated safely and not operating a vehicle.

The camera and audio are accessed by the machine running the Python process; this is not a browser-based remote webcam implementation.

## Project structure

```text
SafeDriveDrowsinessDetection/
├── app.py
├── alert.mp3
├── shape_predictor_68_face_landmarks.dat
├── cascades/
│   ├── haarcascade_eye.xml
│   ├── haarcascade_frontalface_default.xml
│   └── haarcascade_smile.xml
└── test_cascade.py
```

- `app.py` — Streamlit application, webcam loop, facial landmark extraction, ratio calculations and alert logic.
- `alert.mp3` — audio warning asset.
- `shape_predictor_68_face_landmarks.dat` — pre-trained dlib landmark predictor.
- `cascades/` — OpenCV cascade assets retained in the repository; the main detection application uses dlib instead.
- `test_cascade.py` — basic check that an OpenCV face cascade loads successfully.

Run the cascade smoke check with:

```bash
python test_cascade.py
```

This check does not validate the main drowsiness detection pipeline.

## Engineering considerations and limitations

- Detection quality can vary with lighting, camera placement, glasses, occlusion, head pose and individual facial geometry.
- Blinking, speaking or ordinary mouth opening can produce false alerts; actual fatigue may occur without the monitored cues.
- Fixed thresholds and frame counts are not personalized and may behave differently across camera frame rates.
- The current loop shares counters across detected faces and lacks a dedicated face-loss policy and stop control.
- Camera and audio initialization depend on local hardware; compatibility has not been established across all platforms.
- The application does not intentionally save webcam recordings or transmit video to an external service in the current code.
- No measured accuracy, latency, false-positive rate or real-world safety validation is reported in this repository.
- This prototype is not a substitute for rest, safe driving practices or certified driver-assistance systems.

## Future improvements

- Introduce time-based detection, face-loss handling and configurable calibration.
- Track a single designated face or maintain independent per-face state.
- Add robust camera/audio error handling and a clean start/stop lifecycle.
- Add unit tests for EAR, MAR, threshold boundaries and cooldown behavior, plus offline video evaluation.
- Benchmark processing speed, false alerts and missed detections on appropriate labeled test data.
- Add a pinned dependency file and document model and audio asset licensing before redistribution.
- Explore an accessible browser or mobile camera interface.

---

SafeDrive demonstrates applied computer vision, facial landmark geometry, real-time video processing and event-driven alert logic.

[GitHub profile](https://github.com/FnuRuchika)

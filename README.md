<div align="center">

<img src="assets/generated/doom_logo.png" alt="Doctor Doom AR Crest" width="210" />

# 🟢 DOCTOR DOOM AR — Real-Time Sorcerer Hands

### *"Hell answers to me... for I am DOOM."*

[![Python](https://img.shields.io/badge/Python-3.12-0B2A0A?style=for-the-badge&logo=python&logoColor=7CFF3C&labelColor=061006)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.1-0B2A0A?style=for-the-badge&logo=opencv&logoColor=7CFF3C&labelColor=061006)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe_Tasks-VIDEO_Mode-0B2A0A?style=for-the-badge&logo=google&logoColor=7CFF3C&labelColor=061006)](https://developers.google.com/mediapipe)
[![Performance](https://img.shields.io/badge/CPU_Only-~30_FPS_720p-39FF14?style=for-the-badge&labelColor=061006)](config.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-7CFF3C?style=for-the-badge&labelColor=061006)](LICENSE)
[![Author](https://img.shields.io/badge/Created_by-Kareem_Muhammed-7CFF3C?style=for-the-badge&logo=github&logoColor=7CFF3C&labelColor=061006)](https://github.com/kareem-muhammed)

<br />

<img src="assets/generated/preview_showcase.jpg" alt="Doctor Doom AR Live VFX Showcase" width="100%" />

</div>

---

A **fullscreen, CPU-only, real-time augmented reality experience** inspired by Doctor Doom & Doctor Strange mystic spell-casting. Built with Python, OpenCV, MediaPipe Tasks (`HandLandmarker`), NumPy, Pillow, and `sounddevice` — zero GPU, zero cloud APIs, zero UI clutter.

## ⚡ Core Capabilities

- **Dual Mystic Palm Mandalas** — Two procedural, 2× supersampled neon-green (`#7CFF3C`) spell circles anchored to your palm centers (landmark `9`). They counter-rotate continuously, expand smoothly as you open your hands, and collapse into a thin glowing ring on a closed fist.
- **Pyramid → Spread DOOM Crest Summoning** — Bring your index fingertips and thumbs together into an upright triangle to charge an emerald energy prism, then spread both hands wide to unleash the armored **DOOM** crest with an expanding shockwave, particle burst, and crackling lightning arcs from palm to crest.
- **Green-Card Perspective Portal** — Hold any physical neon-green card in frame and a looping Doom video warps cleanly into the quad in real time (`cv2.getPerspectiveTransform` + `cv2.warpPerspective`) with temporal corner stabilization and multi-layer blurred neon edge glow. Playback freezes automatically when the card leaves frame and fades back in on return.
- **High-Contrast Cinematic Captions** — Animated write-on captions (*"hell answers to me"* → *"for i am"* → **`DOOM`**) with dark drop-shadow backing and emerald bloom so text stays razor-sharp against any room lighting.
- **Real-Time Audio Engine** — Built-in procedural dark D1/A1 synth drone (`doom_ambient.wav`), pyramid charge hum (`doom_charge.wav`), and trailer bass-drop impact (`doom_impact.wav`), or drop in your own custom `assets/audio/doom_theme.mp3`.

<div align="center">
<table>
  <tr>
    <td align="center"><b>Procedural Sorcerer Mandala (1024²)</b></td>
    <td align="center"><b>Procedural DOOM Crest (1024²)</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/generated/sorcerer_mandala.png" width="280" alt="Sorcerer Mandala" /></td>
    <td align="center"><img src="assets/generated/doom_logo.png" width="280" alt="DOOM Crest" /></td>
  </tr>
</table>
</div>

---

## 🧠 Real-Time Pipeline

```mermaid
flowchart LR
    CAM["Webcam 1280x720 (Mirrored)"] --> MP["MediaPipe HandLandmarker (VIDEO)"]
    CAM --> HSV["HSV Green-Card Quad Detector"]
    MP --> HS["EMA Hand Slots + Openness"]
    MP --> PG["Pyramid -> Spread State Machine"]
    HSV --> PT["Stabilized Portal + Video Loop"]
    HS --> VFX["Additive Emission + Dual Bloom + Sparks"]
    PG --> VFX
    PG --> AUD["sounddevice Audio Mixer"]
    PT --> VFX
    VFX --> OUT["Borderless Fullscreen (~30 FPS CPU)"]
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.12** (recommended; tested on `3.12.10`)
- A standard laptop/USB webcam

### Installation

```bash
git clone https://github.com/kareem-muhammed/Doctor-Doom-AR.git
cd Doctor-Doom-AR

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Launch

```bash
python main.py
```

---

## 🖐️ Gestures & Controls

| Gesture / Key | Effect |
| :--- | :--- |
| **Open Palm (1 or 2 hands)** | Expands full glowing sorcerer mandala; left & right spin in opposite directions |
| **Closed Fist** | Collapses mandala smoothly into a thin glowing mystic ring |
| **Pyramid → Spread Hands** | Touch index tips + thumbs into a triangle to charge emerald energy, then spread hands wide to unleash the **DOOM** crest |
| **Hold Neon-Green Card** | Opens a perspective-warped Doctor Doom video portal inside the card |
| `ESC` | Graceful shutdown |
| `R` | Restart the timed caption sequence (great for filming retakes) |
| `D` | Manually trigger the **DOOM** crest reveal |
| `M` | Mute / unmute real-time audio |

---

## 🎬 Custom Video & Soundtrack

Because of copyright restrictions, official movie clips and commercial tracks are **not** bundled. You can drop in your own files with zero code edits:

- **Portal Video**: Save any 16:9 clip (5–15 s, H.264 MP4, dark background recommended) as:
  ```text
  assets/doom/doom_loop.mp4
  ```
  Until provided, the app runs a seamlessly looping, clearly labelled placeholder ([doom_placeholder.mp4](assets/doom/doom_placeholder.mp4)). See [assets/doom/SOURCE.txt](assets/doom/SOURCE.txt).

- **Theme Music**: Save any `.mp3`, `.wav`, `.ogg`, or `.flac` track as:
  ```text
  assets/audio/doom_theme.mp3
  ```
  The audio engine automatically mixes your track with the procedural charge hum and impact bass drop. See [assets/audio/README.txt](assets/audio/README.txt).

---

## 🟩 Preparing the Green Card

- Use **matte** neon / chroma-key green card stock (A5–A4 size works best; a phone displaying full-screen `#00FF00` also works, though matte paper avoids specular glare).
- Hold it by **one edge** so all **four corners** remain clearly visible in frame.
- Use even front lighting and keep large saturated green clothing/objects out of the background.

---

## 🎛️ Tuning (`config.py`)

Every visual and tracking parameter lives cleanly in [config.py](config.py):

| Knob | Default | Effect |
| :--- | :---: | :--- |
| `HAND_SMOOTHING` | `0.75` | EMA retention (`0.0–0.95`). Higher = silkier floaty motion; lower = snappier response. Relaxes automatically during fast motion. |
| `GLOW_STRENGTH` | `1.0` | Global bloom intensity (`0.0` crisp lines → `1.0` cinematic → `1.8+` heavy neon). |
| `CARD_HSV_LOWER` / `UPPER` | `(35, 80, 60)` / `(90, 255, 255)` | OpenCV HSV thresholds for card segmentation. Lower `S`/`V` minimums in dim lighting; raise `S` min (`~120`) to ignore pale green walls. |
| `OPENNESS_CLOSED` / `OPEN` | `0.55` / `0.98` | Calibrates fist collapse vs. full palm expansion. |
| `INFERENCE_SCALE` | `1.0` | Set to `0.5` for extra FPS headroom on lower-power CPUs. |

<details>
<summary><b>Troubleshooting Guide</b></summary>

| Symptom | Fix |
| :--- | :--- |
| **Cannot open webcam** | Close Zoom/Teams/Camera app; check OS camera privacy permissions; try `CAMERA_INDEX = 1` in `config.py`. |
| **Low FPS** | Set `INFERENCE_SCALE = 0.5`, lower `GLOW_STRENGTH`, or switch to High Performance power mode. Check `logs/doom_ar.log` for per-stage timings. |
| **Portal flickers** | Use matte card stock, improve front lighting, lower HSV `S`/`V` minimums, or increase `CARD_LOST_GRACE_SEC`. |
| **Green border fringe on portal** | Increase `PORTAL_EXPAND` (e.g., `1.05`). |

</details>

---

## 📁 Project Structure

```text
Doctor_Doom_AR/
├── main.py                  # Webcam loop, fullscreen window, pipeline orchestration
├── config.py                # Centralized tunable knobs & palette
├── hand_tracking.py         # MediaPipe Tasks VIDEO tracker, EMA slots, Pyramid gesture
├── mandala_generator.py     # 2x supersampled RGBA mandala, ring & DOOM crest generator
├── portal_detector.py       # HSV quad segmentation & cyclic corner stabilization
├── video_manager.py         # Seamless looping portal video & placeholder builder
├── visual_effects.py        # Color grade, bloom, sparks, captions, DOOM crest VFX
├── audio_manager.py         # sounddevice real-time mixer & procedural synth SFX
├── tests/
│   ├── test_synthetic.py    # 47 offline unit & render tests
│   └── data/                # Photorealistic test reference images
└── assets/
    ├── models/              # MediaPipe hand_landmarker.task (Apache-2.0)
    ├── fonts/               # Great Vibes script font (SIL OFL 1.1)
    ├── generated/           # Cached 1024x1024 PNG textures & showcase render
    ├── doom/                # Placeholder loop + SOURCE.txt instructions
    └── audio/               # Procedural WAVs + README.txt for custom themes
```

---

## 🧪 Verification

Run the offline unit & rendering test suite (no webcam required):

```bash
python tests/test_synthetic.py
```

Covers quadrilateral corner ordering, perspective/occluded card detection, temporal EMA smoothing, angle wrap interpolation, pyramid-to-spread gesture state machine, video freeze/looping, audio synthesis, and full-pipeline render timing (`47/47` passing, ~`12.9 ms` median render time, ~`29–30 FPS` live webcam on CPU).

---

<div align="center">

Created by **[Kareem Muhammed](https://github.com/kareem-muhammed)** • Licensed under [MIT](LICENSE)

</div>

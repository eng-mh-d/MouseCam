# Hand Gesture Virtual Mouse

Control your Mac with hand gestures captured from an **iPhone Continuity Camera**. The app tracks one hand in real time with MediaPipe, maps your index fingertip to the screen cursor, and recognizes pinch, scroll, and fist gestures for mouse actions.

## Requirements

- macOS 13+ (Ventura or later recommended for Continuity Camera)
- Python 3.10+ (3.11+ recommended on Apple Silicon)
- iPhone with Continuity Camera enabled (or any webcam)
- Apple Silicon or Intel Mac

## Installation

```bash
cd hand-gesture-mouse
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## macOS Permissions

The app needs several system permissions. Grant them before first use.

### 1. Camera Access

**System Settings → Privacy & Security → Camera**

Enable access for the app that runs Python:

- **Terminal** (if you run from Terminal.app), or
- **Cursor** / **VS Code** (if you run from the IDE integrated terminal), or
- **iTerm** (if applicable)

Continuity Camera also requires your iPhone to be nearby, unlocked, and connected to the same Apple ID Wi‑Fi/Bluetooth ecosystem.

### 2. Accessibility Access (required for mouse control)

**System Settings → Privacy & Security → Accessibility**

Add and enable the same host app (Terminal, Cursor, etc.). Mouse control uses macOS Quartz APIs via ctypes and requires Accessibility access to post input events.

Without this permission, the preview may work but the mouse will not move.

### 3. Screen Recording (usually not required)

This project does **not** capture your desktop pixels—it only reads the camera feed. Screen Recording permission is typically **not** needed.

If mouse events still fail after granting Accessibility, verify no third-party security tool is blocking synthetic input.

## Find Your Continuity Camera

```bash
python main.py --list-cameras
```

Example output:

```
  Index 0: available   # Often FaceTime HD (built-in)
  Index 1: available   # Often iPhone Continuity Camera
```

Run with the correct index:

```bash
python main.py --camera 1
```

In **Photo Booth** or **QuickTime → New Movie Recording**, you can confirm which device name maps to each index.

## Usage

```bash
python main.py
```

### CLI options

| Flag | Description | Default |
|------|-------------|---------|
| `--list-cameras` | List camera indices | — |
| `--camera N` | Camera device index | `0` |
| `--sensitivity FLOAT` | Cursor sensitivity | `1.0` |
| `--click-threshold FLOAT` | Pinch distance for click | `0.045` |
| `--smoothing FLOAT` | Smoothing factor (0–1) | `0.35` |
| `--scroll-speed INT` | Scroll units per frame | `3` |
| `--width / --height` | Capture resolution | `1280x720` |
| `--no-mirror` | Disable mirrored preview | mirrored on |

Example with custom settings:

```bash
python main.py --camera 1 --sensitivity 1.3 --smoothing 0.25 --scroll-speed 5
```

Press **`q`** in the preview window to quit.

## Gestures

| Gesture | How to perform |
|---------|----------------|
| **Move cursor** | Point with index finger; fingertip (landmark 8) drives the pointer |
| **Left click** | Quick pinch: thumb tip + index tip together, then release |
| **Right click** | Pinch thumb tip + middle fingertip |
| **Double click** | Hold thumb + index pinched for more than 1 second |
| **Scroll up** | Raise index and middle fingers; move hand upward |
| **Scroll down** | Raise index and middle fingers; move hand downward |
| **Drag and drop** | Close hand into a fist and hold; open hand to release |

## Project Structure

```
hand-gesture-mouse/
├── main.py              # Application loop, HUD, CLI
├── hand_tracker.py      # OpenCV capture + MediaPipe Hands
├── gesture_detector.py  # Gesture state machine
├── mouse_controller.py  # Screen mapping, smoothing, PyAutoGUI
├── config.py            # Tunable settings
└── requirements.txt
```

## Performance Tips (Apple Silicon)

- Use `model_complexity=0` (default) for lowest latency.
- 1280×720 capture is a good balance; lower resolution if FPS drops.
- Ensure good lighting and keep your hand inside the frame margins.
- Reduce `--smoothing` slightly if the cursor feels sluggish; increase it if jittery.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Black camera preview | Check Camera permission; try another `--camera` index |
| Cursor does not move | Grant **Accessibility** to Terminal/Cursor |
| Gestures feel inverted | Try `--no-mirror` or adjust `invert_x` in `config.py` |
| Clicks too sensitive | Increase `--click-threshold` (e.g. `0.06`) |
| Continuity Camera missing | Unlock iPhone, enable Continuity Camera in Settings |

## License

MIT — use and modify freely.

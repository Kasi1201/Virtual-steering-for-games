# Virtual Steering for Games

A real-time computer-vision controller that maps hand movement to keyboard input for hands-free game interaction.

## What it demonstrates

- MediaPipe hand-landmark tracking
- Gesture-to-input mapping for steering, acceleration, braking, and reset
- OpenCV camera preview with an on-screen control state
- A practical bridge between vision models and desktop automation

## How it works

1. Captures frames from a webcam.
2. Detects the user's hand and extracts landmarks.
3. Computes a normalized horizontal steering position.
4. Converts movement and gestures into keyboard events.
5. Shows the current control state in a live overlay.

## Run locally

Requires Python 3.9+ and a webcam.

```bash
pip install -r requirements.txt
python virtual_steering.py
```

Windows users can also run:

```bat
install_requirements.bat
run_virtual_steering.bat
```

Press `q` to close the camera window. Tune the gesture thresholds in `virtual_steering.py` for different games or camera positions.

## Technology

Python, OpenCV, MediaPipe, NumPy, PyAutoGUI

## Engineering value

This project shows applied computer vision, real-time event processing, calibration thinking, and human-computer interaction in a compact prototype.

## Limitations and next steps

The prototype depends on camera lighting and hand visibility. A production version could add a calibration screen, configurable key bindings, smoothing filters, safety timeouts, and a game-independent input adapter.


## System design

The application follows a real-time loop:

```text
Webcam frame → Hand landmarks → Gesture interpretation → Control state → Keyboard event → On-screen feedback
```

The design emphasizes low-latency feedback, visible state, and easy threshold tuning. It is intentionally small enough to understand while still demonstrating an applied computer-vision pipeline.

## Engineering challenges

- Camera lighting and hand pose change the quality of landmark detection.
- Raw movement can feel noisy without smoothing or calibration.
- Input automation needs safe exit behavior.
- Gesture mappings must be discoverable and configurable.

## Next improvements

Calibration mode, configurable key bindings, smoothing filters, confidence thresholds, safety timeouts, and a game-independent input adapter would make this prototype more robust.


## Interface direction

The UI direction combines responsive product design with glassmorphism surfaces, layered gradients, soft depth, and purposeful motion. 3D-inspired cards, hover elevation, clear visual hierarchy, and state-aware color help users understand the product without overwhelming the workflow. Any motion should remain responsive, keyboard-friendly, readable on small screens, and respectful of reduced-motion preferences.

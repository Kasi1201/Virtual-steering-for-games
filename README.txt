VIRTUAL STEERING WHEEL V2 — WINDOWS QUICK START
================================================

WHAT CHANGED IN V2
------------------
1. Brake/reverse no longer uses two hands close together.
2. Show exactly ONE hand with all FIVE fingers open to hold the S key.
3. Two hands are reserved for steering and automatic acceleration.
4. Mirrored-camera steering direction has been corrected.
5. Steering now uses separate start/release thresholds to reduce flickering.
6. The camera overlay displays exactly which keys are being sent.
7. Press I at any time if your camera still sends left and right in reverse.


CONTROLS
--------
TWO HANDS:
- Rotate left  -> A
- Rotate right -> D
- Both visible -> W, when automatic acceleration is enabled

ONE HAND:
- Clearly show all five fingers -> S (brake/reverse)
- Keep the palm facing the camera and separate the fingers

PROGRAM KEYS:
- C = calibrate two-hand centre
- I = invert left/right direction
- P = pause/resume keyboard output
- M = turn automatic W acceleration on/off
- Q = quit


INSTALLATION
------------
1. Install Python 3.11 and tick "Add Python to PATH".
2. Double-click install_requirements.bat.
3. Double-click run_virtual_steering.bat.
4. The first run downloads hand_landmarker.task.


RECOMMENDED TEST
----------------
Before opening a game:
1. Hold two hands level and press C.
2. Turn left. The overlay should say LEFT and "Sending keys: W+A".
3. Turn right. It should say RIGHT and "Sending keys: W+D".
4. Remove one hand and open all five fingers on the remaining hand.
5. It should say BRAKE / REVERSE and "Sending keys: S".

If left and right are reversed, click the camera window and press I once.


GAME SETTINGS
-------------
Set the game controls to:
- Accelerate: W
- Brake/reverse: S
- Left: A
- Right: D

For games using arrow keys, edit the settings near the top of
virtual_steering.py:

LEFT_KEY = "left"
RIGHT_KEY = "right"
ACCELERATE_KEY = "up"
BRAKE_KEY = "down"


FIVE-FINGER DETECTION TIPS
--------------------------
- Use only one hand.
- Face your palm toward the camera.
- Spread all five fingers clearly.
- Keep the complete hand inside the camera frame.
- Use good lighting and avoid a bright window behind you.
- Hold the gesture briefly; it is confirmed for several frames to avoid
  accidental braking.


STEERING TUNING
---------------
If steering is not sensitive enough, reduce:
STEERING_ENTER_DEGREES = 9.0

to approximately 6.0 or 7.0.

If it turns accidentally near the centre, increase it to 11.0 or 13.0.

If movement feels slow, increase:
ANGLE_SMOOTHING = 0.38

to approximately 0.45.


TROUBLESHOOTING
---------------
Camera does not open:
- Close Camera, Zoom, Meet, OBS and other webcam applications.
- Change CAMERA_INDEX from 0 to 1 if you use another camera.

Game ignores the keys:
- Verify physical W/A/S/D controls work in the game.
- Keep the game window focused.
- Run the steering program as Administrator if the game is also running as
  Administrator.
- Some games using raw controller input may not accept pynput keyboard events.

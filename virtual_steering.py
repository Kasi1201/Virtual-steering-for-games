"""
Virtual Steering Wheel using a laptop camera — Version 2.

Controls:
- Hold TWO hands like an imaginary steering wheel.
- Rotate the wheel left/right to send A/D.
- Show ONE open hand with all five fingers to send S (brake/reverse).
- C -> calibrate current two-hand position as centre.
- I -> invert steering direction if a particular camera behaves differently.
- P -> pause/resume game-key output.
- M -> toggle automatic acceleration.
- Q -> quit.

The script sends keyboard input globally, so it can control a game even when
the game window is focused.
"""

from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import mediapipe as mp
import numpy as np
from pynput.keyboard import Controller, Key


# ---------------------------------------------------------------------------
# SETTINGS: change these to match your game
# ---------------------------------------------------------------------------

CAMERA_INDEX = 0

# Common PC racing-game controls.
LEFT_KEY = "a"
RIGHT_KEY = "d"
ACCELERATE_KEY = "w"
BRAKE_KEY = "s"

# Hold W automatically while two hands are detected.
AUTO_ACCELERATE = True

# The preview is mirrored. Correcting the angle makes the movement shown as
# LEFT in the camera send the LEFT key. Press I while running to reverse it.
MIRROR_STEERING_CORRECTION = False

# Steering tuning. ENTER controls when a turn starts; RELEASE controls when it
# returns to centre. This hysteresis prevents left/right flickering.
STEERING_ENTER_DEGREES = 9.0
STEERING_RELEASE_DEGREES = 5.0

# 0.0 = frozen and 1.0 = no smoothing. A slightly faster value makes turns
# more responsive while retaining stability.
ANGLE_SMOOTHING = 0.38

# Number of consecutive frames an open palm must be detected before S is held.
OPEN_PALM_HOLD_FRAMES = 3

CAMERA_WIDTH = 960
CAMERA_HEIGHT = 540

MODEL_FILE = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)

# Palm points used to estimate the centre of each hand.
PALM_LANDMARK_IDS = (0, 5, 9, 13, 17)

# MediaPipe hand skeleton connections.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# Finger landmark groups: MCP, PIP, DIP, TIP.
FINGER_CHAINS = (
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


# ---------------------------------------------------------------------------
# GENERAL HELPERS
# ---------------------------------------------------------------------------

def download_model_if_needed() -> None:
    """Download Google's official MediaPipe hand-landmarker model once."""
    if MODEL_FILE.exists() and MODEL_FILE.stat().st_size > 1_000_000:
        return

    print("Downloading MediaPipe hand model...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)
    except Exception as exc:
        raise RuntimeError(
            "Could not download hand_landmarker.task. Check your internet "
            "connection and run the program again."
        ) from exc
    print(f"Model saved to: {MODEL_FILE}")


def resolve_key(value: str):
    """Convert a setting such as 'a' or 'left' into a pynput key."""
    named_keys = {
        "left": Key.left,
        "right": Key.right,
        "up": Key.up,
        "down": Key.down,
        "space": Key.space,
    }
    value = value.lower().strip()
    if value in named_keys:
        return named_keys[value]
    if len(value) == 1:
        return value
    raise ValueError(f"Unsupported key setting: {value!r}")


class GameKeyboard:
    """Hold and release only the keys currently required by the game."""

    def __init__(self, controlled_keys: Iterable):
        self.controller = Controller()
        self.controlled_keys = set(controlled_keys)
        self.held_keys: set = set()

    def apply(self, desired_keys: set) -> None:
        desired_keys = desired_keys & self.controlled_keys

        for key in self.held_keys - desired_keys:
            self.controller.release(key)

        for key in desired_keys - self.held_keys:
            self.controller.press(key)

        self.held_keys = set(desired_keys)

    def release_all(self) -> None:
        for key in list(self.held_keys):
            try:
                self.controller.release(key)
            except Exception:
                pass
        self.held_keys.clear()


def palm_centre(hand_landmarks, frame_width: int, frame_height: int) -> tuple[int, int]:
    """Return the average pixel position of stable palm landmarks."""
    points = [
        (
            int(hand_landmarks[index].x * frame_width),
            int(hand_landmarks[index].y * frame_height),
        )
        for index in PALM_LANDMARK_IDS
    ]
    x = int(sum(point[0] for point in points) / len(points))
    y = int(sum(point[1] for point in points) / len(points))
    return x, y


def point3d(landmark) -> np.ndarray:
    """Convert one MediaPipe landmark into an x/y/z vector."""
    return np.array([landmark.x, landmark.y, landmark.z], dtype=float)


def distance3d(first, second) -> float:
    return float(np.linalg.norm(point3d(first) - point3d(second)))


def joint_angle(first, middle, last) -> float:
    """Return the angle at 'middle' in degrees."""
    vector_a = point3d(first) - point3d(middle)
    vector_b = point3d(last) - point3d(middle)
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    if denominator < 1e-8:
        return 0.0
    cosine = float(np.dot(vector_a, vector_b) / denominator)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


# ---------------------------------------------------------------------------
# OPEN-PALM / FIVE-FINGER DETECTION
# ---------------------------------------------------------------------------

def count_extended_fingers(hand_landmarks: Sequence) -> int:
    """
    Count extended fingers using 3-D joint angles and relative distances.

    This avoids relying only on left/right x positions, so it works for either
    hand and remains usable when the camera preview is mirrored.
    """
    wrist = hand_landmarks[0]
    palm_centre_vector = np.mean(
        [point3d(hand_landmarks[index]) for index in PALM_LANDMARK_IDS],
        axis=0,
    )

    count = 0

    # Thumb: it should be straight and its tip should extend away from the palm.
    thumb_mcp_angle = joint_angle(
        hand_landmarks[1], hand_landmarks[2], hand_landmarks[3]
    )
    thumb_ip_angle = joint_angle(
        hand_landmarks[2], hand_landmarks[3], hand_landmarks[4]
    )
    thumb_tip_distance = float(
        np.linalg.norm(point3d(hand_landmarks[4]) - palm_centre_vector)
    )
    thumb_ip_distance = float(
        np.linalg.norm(point3d(hand_landmarks[3]) - palm_centre_vector)
    )
    thumb_extended = (
        thumb_mcp_angle > 135.0
        and thumb_ip_angle > 145.0
        and thumb_tip_distance > thumb_ip_distance * 1.08
    )
    if thumb_extended:
        count += 1

    # Index, middle, ring and little fingers.
    for mcp_index, pip_index, dip_index, tip_index in FINGER_CHAINS:
        pip_angle = joint_angle(
            hand_landmarks[mcp_index],
            hand_landmarks[pip_index],
            hand_landmarks[dip_index],
        )
        dip_angle = joint_angle(
            hand_landmarks[pip_index],
            hand_landmarks[dip_index],
            hand_landmarks[tip_index],
        )
        tip_to_wrist = distance3d(hand_landmarks[tip_index], wrist)
        pip_to_wrist = distance3d(hand_landmarks[pip_index], wrist)

        extended = (
            pip_angle > 145.0
            and dip_angle > 145.0
            and tip_to_wrist > pip_to_wrist * 1.10
        )
        if extended:
            count += 1

    return count


def is_open_palm(hand_landmarks: Sequence) -> bool:
    """True only when all five fingers appear extended."""
    return count_extended_fingers(hand_landmarks) == 5


# ---------------------------------------------------------------------------
# STEERING LOGIC
# ---------------------------------------------------------------------------

def update_steering_state(angle_degrees: float, previous_state: str) -> str:
    """Use hysteresis so steering is stable near the centre."""
    if previous_state == "LEFT":
        if angle_degrees > -STEERING_RELEASE_DEGREES:
            return "CENTRE"
        return "LEFT"

    if previous_state == "RIGHT":
        if angle_degrees < STEERING_RELEASE_DEGREES:
            return "CENTRE"
        return "RIGHT"

    if angle_degrees <= -STEERING_ENTER_DEGREES:
        return "LEFT"
    if angle_degrees >= STEERING_ENTER_DEGREES:
        return "RIGHT"
    return "CENTRE"


def draw_hand(frame: np.ndarray, hand_landmarks) -> None:
    """Draw a lightweight hand skeleton without extra MediaPipe utilities."""
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in hand_landmarks
    ]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (190, 220, 255), 2)

    for point in points:
        cv2.circle(frame, point, 3, (255, 255, 255), -1)


def put_text(
    frame: np.ndarray,
    text: str,
    position: tuple[int, int],
    scale: float = 0.7,
    thickness: int = 2,
) -> None:
    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def key_labels(desired_keys: set, key_mapping: dict) -> str:
    labels = [label for key, label in key_mapping.items() if key in desired_keys]
    return "+".join(labels) if labels else "NONE"


# ---------------------------------------------------------------------------
# MAIN CAMERA LOOP
# ---------------------------------------------------------------------------

def main() -> None:
    download_model_if_needed()

    left_key = resolve_key(LEFT_KEY)
    right_key = resolve_key(RIGHT_KEY)
    accelerate_key = resolve_key(ACCELERATE_KEY)
    brake_key = resolve_key(BRAKE_KEY)

    game_keyboard = GameKeyboard(
        {left_key, right_key, accelerate_key, brake_key}
    )
    key_mapping = {
        left_key: LEFT_KEY.upper(),
        right_key: RIGHT_KEY.upper(),
        accelerate_key: ACCELERATE_KEY.upper(),
        brake_key: BRAKE_KEY.upper(),
    }

    base_options = mp.tasks.BaseOptions(model_asset_path=str(MODEL_FILE))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )

    camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not camera.isOpened():
        raise RuntimeError(
            "Camera could not be opened. Close other camera apps or change "
            "CAMERA_INDEX from 0 to 1."
        )

    neutral_angle = 0.0
    smoothed_angle = 0.0
    steering_direction = "CENTRE"
    output_enabled = True
    auto_accelerate = AUTO_ACCELERATE
    steering_inverted = False
    open_palm_frames = 0
    last_timestamp_ms = 0

    print("Virtual steering V2 started.")
    print("ONE open palm = S | TWO hands = steering")
    print("C calibrate | I invert | P pause | M acceleration | Q quit")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Camera frame could not be read.")
                    break

                # Detect on the mirrored image so the preview feels natural.
                frame = cv2.flip(frame, 1)
                frame_height, frame_width = frame.shape[:2]

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb_frame = np.ascontiguousarray(rgb_frame)
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = time.monotonic_ns() // 1_000_000
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                hand_count = len(result.hand_landmarks)
                desired_keys: set = set()
                state = "SHOW TWO HANDS TO STEER"
                finger_count_text = "-"

                for hand in result.hand_landmarks:
                    draw_hand(frame, hand)

                # ONE HAND: open all five fingers to brake/reverse with S.
                if hand_count == 1:
                    steering_direction = "CENTRE"
                    smoothed_angle *= 0.65

                    fingers = count_extended_fingers(result.hand_landmarks[0])
                    finger_count_text = str(fingers)

                    if fingers == 5:
                        open_palm_frames += 1
                    else:
                        open_palm_frames = 0

                    if open_palm_frames >= OPEN_PALM_HOLD_FRAMES:
                        state = "BRAKE / REVERSE"
                        if output_enabled:
                            desired_keys.add(brake_key)
                    else:
                        state = f"OPEN PALM: {fingers}/5 FINGERS"

                # TWO HANDS: steering and optional automatic acceleration.
                elif hand_count >= 2:
                    open_palm_frames = 0
                    hands = result.hand_landmarks[:2]
                    centres = [
                        palm_centre(hand, frame_width, frame_height)
                        for hand in hands
                    ]
                    centres.sort(key=lambda point: point[0])
                    screen_left_hand, screen_right_hand = centres

                    delta_x = screen_right_hand[0] - screen_left_hand[0]
                    delta_y = screen_right_hand[1] - screen_left_hand[1]
                    raw_angle = math.degrees(math.atan2(delta_y, delta_x))
                    calibrated_angle = raw_angle - neutral_angle

                    correction = -1.0 if MIRROR_STEERING_CORRECTION else 1.0
                    if steering_inverted:
                        correction *= -1.0
                    corrected_angle = calibrated_angle * correction

                    smoothed_angle = (
                        (1.0 - ANGLE_SMOOTHING) * smoothed_angle
                        + ANGLE_SMOOTHING * corrected_angle
                    )
                    steering_direction = update_steering_state(
                        smoothed_angle, steering_direction
                    )
                    state = steering_direction

                    hand_distance = math.hypot(delta_x, delta_y)
                    centre_x = (
                        screen_left_hand[0] + screen_right_hand[0]
                    ) // 2
                    centre_y = (
                        screen_left_hand[1] + screen_right_hand[1]
                    ) // 2
                    radius = max(45, int(hand_distance / 2))

                    cv2.circle(
                        frame, (centre_x, centre_y), radius, (80, 180, 255), 3
                    )
                    cv2.line(
                        frame,
                        screen_left_hand,
                        screen_right_hand,
                        (80, 180, 255),
                        6,
                    )
                    cv2.circle(frame, screen_left_hand, 10, (255, 255, 255), -1)
                    cv2.circle(frame, screen_right_hand, 10, (255, 255, 255), -1)

                    if output_enabled:
                        if steering_direction == "LEFT":
                            desired_keys.add(left_key)
                        elif steering_direction == "RIGHT":
                            desired_keys.add(right_key)

                        if auto_accelerate:
                            desired_keys.add(accelerate_key)

                # NO HANDS: immediately release the game controls.
                else:
                    open_palm_frames = 0
                    steering_direction = "CENTRE"
                    smoothed_angle *= 0.65

                if output_enabled:
                    game_keyboard.apply(desired_keys)
                else:
                    game_keyboard.release_all()

                sent_keys = key_labels(desired_keys, key_mapping)

                # Dashboard overlay.
                cv2.rectangle(frame, (0, 0), (frame_width, 146), (20, 20, 20), -1)
                put_text(frame, "VIRTUAL STEERING V2", (18, 30), 0.82, 2)
                put_text(
                    frame,
                    f"Action: {state}   Angle: {smoothed_angle:+.1f} deg",
                    (18, 62),
                    0.68,
                    2,
                )
                put_text(
                    frame,
                    f"Sending keys: {sent_keys}   Detected hands: {hand_count}",
                    (18, 94),
                    0.62,
                    2,
                )
                put_text(
                    frame,
                    (
                        f"Output: {'ON' if output_enabled else 'PAUSED'}   "
                        f"Auto W: {'ON' if auto_accelerate else 'OFF'}   "
                        f"Single-hand fingers: {finger_count_text}"
                    ),
                    (18, 125),
                    0.54,
                    1,
                )
                put_text(
                    frame,
                    "C calibrate | I invert | P pause | M acceleration | Q quit",
                    (18, frame_height - 18),
                    0.52,
                    1,
                )

                cv2.imshow("Virtual Steering Wheel V2", frame)
                pressed = cv2.waitKey(1) & 0xFF

                if pressed == ord("q"):
                    break
                if pressed == ord("p"):
                    output_enabled = not output_enabled
                    game_keyboard.release_all()
                elif pressed == ord("m"):
                    auto_accelerate = not auto_accelerate
                    game_keyboard.release_all()
                elif pressed == ord("i"):
                    steering_inverted = not steering_inverted
                    steering_direction = "CENTRE"
                    smoothed_angle = 0.0
                    game_keyboard.release_all()
                    print(
                        "Steering direction: "
                        + ("INVERTED" if steering_inverted else "NORMAL")
                    )
                elif pressed == ord("c") and hand_count >= 2:
                    hands = result.hand_landmarks[:2]
                    centres = [
                        palm_centre(hand, frame_width, frame_height)
                        for hand in hands
                    ]
                    centres.sort(key=lambda point: point[0])
                    screen_left_hand, screen_right_hand = centres
                    neutral_angle = math.degrees(
                        math.atan2(
                            screen_right_hand[1] - screen_left_hand[1],
                            screen_right_hand[0] - screen_left_hand[0],
                        )
                    )
                    smoothed_angle = 0.0
                    steering_direction = "CENTRE"
                    game_keyboard.release_all()
                    print(f"Calibrated centre at {neutral_angle:+.1f} degrees.")

    finally:
        game_keyboard.release_all()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"\nERROR: {error}")
        input("Press Enter to close...")

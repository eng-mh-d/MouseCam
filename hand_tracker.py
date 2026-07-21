"""
Hand tracking module using OpenCV for capture and MediaPipe Hands for landmarks.

Optimized for macOS / Apple Silicon by using the AVFoundation backend and a
lightweight MediaPipe model configuration.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import AppConfig


# MediaPipe hand landmark indices used across the project.
LANDMARK_WRIST = 0
LANDMARK_THUMB_TIP = 4
LANDMARK_INDEX_TIP = 8
LANDMARK_MIDDLE_TIP = 12
LANDMARK_RING_TIP = 16
LANDMARK_PINKY_TIP = 20

LANDMARK_INDEX_PIP = 6
LANDMARK_MIDDLE_PIP = 10
LANDMARK_RING_PIP = 14
LANDMARK_PINKY_PIP = 18

LANDMARK_INDEX_MCP = 5
LANDMARK_MIDDLE_MCP = 9


@dataclass
class HandLandmarks:
    """Normalized and pixel-space landmarks for one detected hand."""

    # List of 21 MediaPipe landmarks in normalized image coordinates.
    landmarks: list
    # Bounding box in pixel coordinates: (x_min, y_min, x_max, y_max).
    bbox: tuple[int, int, int, int]
    # Whether MediaPipe classified this as a left or right hand.
    handedness: str
    # Frame dimensions at detection time.
    frame_width: int
    frame_height: int

    def normalized_point(self, index: int) -> tuple[float, float, float]:
        lm = self.landmarks[index]
        return lm.x, lm.y, lm.z

    def pixel_point(self, index: int) -> tuple[int, int]:
        x, y, _ = self.normalized_point(index)
        return int(x * self.frame_width), int(y * self.frame_height)


@dataclass
class TrackingResult:
    """Output of a single tracking frame."""

    success: bool
    frame: np.ndarray
    hand: Optional[HandLandmarks]
    fps: float
    error: Optional[str] = None


class HandTracker:
    """
    Captures video from a camera and runs MediaPipe Hands on each frame.

  On macOS, pass a Continuity Camera index discovered via list_cameras().
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=config.max_num_hands,
            model_complexity=config.model_complexity,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._drawer = mp.solutions.drawing_utils
        self._styles = mp.solutions.drawing_styles
        self._fps_times: list[float] = []
        self._last_fps: float = 0.0

    @staticmethod
    def list_cameras(max_devices: int = 6) -> list[tuple[int, bool]]:
        """
        Probe camera indices using the AVFoundation backend on macOS.

        Returns a list of (index, opened_ok) tuples.
        """
        results: list[tuple[int, bool]] = []
        for index in range(max_devices):
            cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
            ok = cap.isOpened()
            if ok:
                cap.release()
            results.append((index, ok))
        return results

    def open_camera(self) -> None:
        """Open the configured camera with Apple-friendly settings."""
        self._cap = cv2.VideoCapture(self.config.camera_index, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {self.config.camera_index}. "
                "Run with --list-cameras to find your iPhone Continuity Camera."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
        self._cap.set(cv2.CAP_PROP_FPS, 30)
        # Reduce internal buffer to lower capture latency.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.config.frame_width = actual_w
        self.config.frame_height = actual_h

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._hands.close()

    def _update_fps(self) -> float:
        now = time.perf_counter()
        self._fps_times.append(now)
        # Keep a rolling 1-second window.
        self._fps_times = [t for t in self._fps_times if now - t <= 1.0]
        self._last_fps = len(self._fps_times)
        return self._last_fps

    def _annotate(
        self,
        frame: np.ndarray,
        hand_landmarks_mp,
        handedness_label: str,
    ) -> np.ndarray:
        if not self.config.show_landmarks or hand_landmarks_mp is None:
            return frame

        self._drawer.draw_landmarks(
            frame,
            hand_landmarks_mp,
            mp.solutions.hands.HAND_CONNECTIONS,
            self._styles.get_default_hand_landmarks_style(),
            self._styles.get_default_hand_connections_style(),
        )

        # Highlight key landmarks used for mouse/gestures.
        h, w = frame.shape[:2]
        for idx in (
            LANDMARK_THUMB_TIP,
            LANDMARK_INDEX_TIP,
            LANDMARK_MIDDLE_TIP,
        ):
            lm = hand_landmarks_mp.landmark[idx]
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 8, self.config.color_landmark, -1)
            cv2.putText(
                frame,
                str(idx),
                (cx + 6, cy - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                self.config.color_landmark,
                1,
                cv2.LINE_AA,
            )

        return frame

    def read(self) -> TrackingResult:
        """
        Grab one frame, run hand tracking, and return an annotated result.

        The returned frame is in BGR format suitable for cv2.imshow.
        """
        if self._cap is None:
            return TrackingResult(
                success=False,
                frame=np.zeros((480, 640, 3), dtype=np.uint8),
                hand=None,
                fps=0.0,
                error="Camera is not open.",
            )

        ok, frame = self._cap.read()
        fps = self._update_fps()

        if not ok or frame is None:
            return TrackingResult(
                success=False,
                frame=np.zeros((self.config.frame_height, self.config.frame_width, 3), dtype=np.uint8),
                hand=None,
                fps=fps,
                error="Failed to read frame from camera.",
            )

        if self.config.mirror_preview:
            frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)
        rgb.flags.writeable = True

        hand_data: Optional[HandLandmarks] = None
        if results.multi_hand_landmarks and results.multi_handedness:
            mp_landmarks = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label
            h, w = frame.shape[:2]

            xs = [lm.x for lm in mp_landmarks.landmark]
            ys = [lm.y for lm in mp_landmarks.landmark]
            x_min, x_max = int(min(xs) * w), int(max(xs) * w)
            y_min, y_max = int(min(ys) * h), int(max(ys) * h)

            hand_data = HandLandmarks(
                landmarks=mp_landmarks.landmark,
                bbox=(x_min, y_min, x_max, y_max),
                handedness=handedness,
                frame_width=w,
                frame_height=h,
            )
            frame = self._annotate(frame, mp_landmarks, handedness)

        return TrackingResult(
            success=True,
            frame=frame,
            hand=hand_data,
            fps=fps,
        )

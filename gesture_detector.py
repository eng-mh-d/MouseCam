"""
Gesture recognition from MediaPipe hand landmarks.

Gestures:
  - Move Cursor: default; index fingertip drives the pointer.
  - Left Click: quick thumb+index pinch.
  - Right Click: thumb+middle pinch.
  - Double Click: thumb+index held together for >1 second.
  - Scroll Up/Down: raised index+middle fingers with vertical hand motion.
  - Drag and Drop: closed fist held; release when the hand opens.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from config import AppConfig
from hand_tracker import (
    HandLandmarks,
    LANDMARK_INDEX_MCP,
    LANDMARK_INDEX_PIP,
    LANDMARK_INDEX_TIP,
    LANDMARK_MIDDLE_MCP,
    LANDMARK_MIDDLE_PIP,
    LANDMARK_MIDDLE_TIP,
    LANDMARK_PINKY_TIP,
    LANDMARK_RING_TIP,
    LANDMARK_THUMB_TIP,
    LANDMARK_WRIST,
)


class GestureType(Enum):
    NONE = auto()
    MOVE = auto()
    LEFT_CLICK = auto()
    RIGHT_CLICK = auto()
    DOUBLE_CLICK = auto()
    SCROLL_UP = auto()
    SCROLL_DOWN = auto()
    DRAG = auto()


@dataclass
class GestureResult:
    """Gesture classification and side-effect flags for one frame."""

    gesture: GestureType
    label: str
    should_left_click: bool = False
    should_right_click: bool = False
    should_double_click: bool = False
    scroll_amount: int = 0
    drag_active: bool = False
    drag_start: bool = False
    drag_end: bool = False
    move_cursor: bool = True


class GestureDetector:
    """Stateful gesture classifier with debouncing and hold timers."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._pinch_start_time: Optional[float] = None
        self._double_click_fired = False
        self._last_click_time = 0.0
        self._dragging = False
        self._prev_scroll_y: Optional[float] = None
        self._last_gesture = GestureType.NONE
        self._right_pinch_active = False

    def reset(self) -> None:
        self._pinch_start_time = None
        self._double_click_fired = False
        self._last_click_time = 0.0
        self._dragging = False
        self._prev_scroll_y = None
        self._last_gesture = GestureType.NONE
        self._right_pinch_active = False

    @staticmethod
    def _distance(lm: HandLandmarks, a: int, b: int) -> float:
        ax, ay, az = lm.normalized_point(a)
        bx, by, bz = lm.normalized_point(b)
        return math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)

    def _finger_extended(self, lm: HandLandmarks, tip: int, pip: int, mcp: int) -> bool:
        """
        A finger is considered raised when its tip is notably above (smaller y)
        both the PIP and MCP joints in image coordinates.
        """
        tip_y = lm.normalized_point(tip)[1]
        pip_y = lm.normalized_point(pip)[1]
        mcp_y = lm.normalized_point(mcp)[1]
        threshold = self.config.finger_extended_threshold
        return tip_y < pip_y - threshold and tip_y < mcp_y - threshold

    def _is_fist(self, lm: HandLandmarks) -> bool:
        """
        Detect a fist by checking whether fingertips are close to their PIP joints.
        Thumb uses distance to index MCP as a proxy.
        """
        threshold = self.config.fist_curvature_threshold
        fingers = (
            (LANDMARK_INDEX_TIP, LANDMARK_INDEX_PIP),
            (LANDMARK_MIDDLE_TIP, LANDMARK_MIDDLE_PIP),
            (LANDMARK_RING_TIP, LANDMARK_RING_PIP),
            (LANDMARK_PINKY_TIP, LANDMARK_PINKY_PIP),
        )
        curled = 0
        for tip, pip in fingers:
            if self._distance(lm, tip, pip) < threshold * 3.0:
                curled += 1

        thumb_to_index_mcp = self._distance(lm, LANDMARK_THUMB_TIP, LANDMARK_INDEX_MCP)
        thumb_curled = thumb_to_index_mcp < threshold * 4.0
        return curled >= 3 and thumb_curled

    def _is_scroll_pose(self, lm: HandLandmarks) -> bool:
        index_up = self._finger_extended(
            lm, LANDMARK_INDEX_TIP, LANDMARK_INDEX_PIP, LANDMARK_INDEX_MCP
        )
        middle_up = self._finger_extended(
            lm, LANDMARK_MIDDLE_TIP, LANDMARK_MIDDLE_PIP, LANDMARK_MIDDLE_MCP
        )
        return index_up and middle_up

    def _in_click_cooldown(self) -> bool:
        return (time.perf_counter() - self._last_click_time) < self.config.click_cooldown_seconds

    def detect(self, hand: Optional[HandLandmarks]) -> GestureResult:
        if hand is None:
            self.reset()
            return GestureResult(
                gesture=GestureType.NONE,
                label="No Hand",
                move_cursor=False,
            )

        now = time.perf_counter()
        thumb_index_dist = self._distance(hand, LANDMARK_THUMB_TIP, LANDMARK_INDEX_TIP)
        thumb_middle_dist = self._distance(hand, LANDMARK_THUMB_TIP, LANDMARK_MIDDLE_TIP)
        index_middle_pinching = self._distance(hand, LANDMARK_INDEX_TIP, LANDMARK_MIDDLE_TIP)

        pinch_index = thumb_index_dist < self.config.click_threshold
        right_pinch = (
            thumb_middle_dist < self.config.right_click_threshold
            and thumb_middle_dist < thumb_index_dist
        )
        fist = self._is_fist(hand)
        scroll_pose = self._is_scroll_pose(hand)

        result = GestureResult(
            gesture=GestureType.MOVE,
            label="Move Cursor",
            move_cursor=True,
        )

        # --- Drag has highest priority ---
        if fist:
            if not self._dragging:
                self._dragging = True
                result.gesture = GestureType.DRAG
                result.label = "Drag (Hold Fist)"
                result.drag_active = True
                result.drag_start = True
                result.move_cursor = True
                self._prev_scroll_y = None
                self._pinch_start_time = None
                self._double_click_fired = False
                self._last_gesture = GestureType.DRAG
                return result

            result.gesture = GestureType.DRAG
            result.label = "Dragging"
            result.drag_active = True
            result.move_cursor = True
            self._last_gesture = GestureType.DRAG
            return result

        if self._dragging:
            self._dragging = False
            result.gesture = GestureType.MOVE
            result.label = "Drop"
            result.drag_end = True
            result.move_cursor = True
            self._last_gesture = GestureType.MOVE
            return result

        # --- Long thumb+index hold => double click ---
        if pinch_index and not right_pinch:
            if self._pinch_start_time is None:
                self._pinch_start_time = now

            held = now - self._pinch_start_time
            if held >= self.config.double_click_hold_seconds and not self._double_click_fired:
                if not self._in_click_cooldown():
                    result.gesture = GestureType.DOUBLE_CLICK
                    result.label = "Double Click"
                    result.should_double_click = True
                    result.move_cursor = False
                    self._double_click_fired = True
                    self._last_click_time = now
                else:
                    result.label = "Double Click (Cooldown)"
                self._last_gesture = GestureType.DOUBLE_CLICK
                return result

            result.gesture = GestureType.MOVE
            result.label = f"Pinch Hold {held:.1f}s"
            result.move_cursor = True
            self._last_gesture = GestureType.MOVE
            return result

        # Pinch released: short hold => left click
        if self._pinch_start_time is not None and not self._double_click_fired:
            held = now - self._pinch_start_time
            if held < self.config.double_click_hold_seconds and not self._in_click_cooldown():
                result.gesture = GestureType.LEFT_CLICK
                result.label = "Left Click"
                result.should_left_click = True
                result.move_cursor = False
                self._last_click_time = now
            self._pinch_start_time = None
            self._double_click_fired = False
            self._last_gesture = result.gesture
            return result

        self._pinch_start_time = None
        self._double_click_fired = False

        # --- Right click: thumb + middle (middle closer than index) ---
        if right_pinch:
            if not self._right_pinch_active and not self._in_click_cooldown():
                result.gesture = GestureType.RIGHT_CLICK
                result.label = "Right Click"
                result.should_right_click = True
                result.move_cursor = False
                self._last_click_time = now
            elif self._right_pinch_active:
                result.label = "Right Click (Held)"
            else:
                result.label = "Right Click (Cooldown)"
            self._right_pinch_active = True
            self._prev_scroll_y = None
            self._last_gesture = GestureType.RIGHT_CLICK
            return result

        self._right_pinch_active = False

        # --- Scroll: two raised fingers + vertical motion ---
        if scroll_pose and not pinch_index and index_middle_pinching > self.config.click_threshold * 1.5:
            wrist_y = hand.normalized_point(LANDMARK_WRIST)[1]
            if self._prev_scroll_y is None:
                self._prev_scroll_y = wrist_y
                result.label = "Scroll Ready"
                result.move_cursor = True
                return result

            delta_y = wrist_y - self._prev_scroll_y
            self._prev_scroll_y = wrist_y

            if abs(delta_y) >= self.config.scroll_motion_threshold:
                if delta_y < 0:
                    result.gesture = GestureType.SCROLL_UP
                    result.label = "Scroll Up"
                    result.scroll_amount = self.config.scroll_speed
                else:
                    result.gesture = GestureType.SCROLL_DOWN
                    result.label = "Scroll Down"
                    result.scroll_amount = -self.config.scroll_speed
                result.move_cursor = True
                self._last_gesture = result.gesture
                return result

            result.label = "Scroll Ready"
            result.move_cursor = True
            return result

        self._prev_scroll_y = None
        result.gesture = GestureType.MOVE
        result.label = "Move Cursor"
        result.move_cursor = True
        self._last_gesture = GestureType.MOVE
        return result

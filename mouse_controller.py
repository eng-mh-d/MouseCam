"""
Mouse control with screen mapping, smoothing, and macOS Quartz event posting.

Uses CoreGraphics via ctypes (no PyAutoGUI / PyObjC) for low-latency input on
Apple Silicon. Requires Accessibility permission for the host terminal/IDE.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import time
from dataclasses import dataclass
from typing import Optional

from config import AppConfig
from hand_tracker import HandLandmarks, LANDMARK_INDEX_TIP


# --- CoreGraphics ctypes bindings -------------------------------------------------

class CGPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class CGSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_double), ("height", ctypes.c_double)]


CG_DIRECT_DISPLAY = 0
CG_EVENT_MOUSE_MOVED = 5
CG_EVENT_LEFT_MOUSE_DOWN = 1
CG_EVENT_LEFT_MOUSE_UP = 2
CG_EVENT_RIGHT_MOUSE_DOWN = 3
CG_EVENT_RIGHT_MOUSE_UP = 4
CG_EVENT_SCROLL_WHEEL = 22
CG_HID_EVENT_TAP = 0
CG_MOUSE_BUTTON_LEFT = 0
CG_MOUSE_BUTTON_RIGHT = 1
CG_SCROLL_EVENT_UNIT_LINE = 0


def _load_core_graphics():
    path = ctypes.util.find_library("CoreGraphics")
    if not path:
        raise RuntimeError("CoreGraphics framework not found.")
    cg = ctypes.CDLL(path)

    cg.CGMainDisplayID.restype = ctypes.c_uint32
    cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
    cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
    cg.CGDisplayPixelsWide.restype = ctypes.c_size_t
    cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t

    cg.CGEventCreateMouseEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        CGPoint,
        ctypes.c_uint32,
    ]
    cg.CGEventCreateMouseEvent.restype = ctypes.c_void_p

    cg.CGEventCreateScrollWheelEvent.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    cg.CGEventCreateScrollWheelEvent.restype = ctypes.c_void_p

    cg.CGEventPost.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    cg.CGEventPost.restype = None

    cg.CFRelease.argtypes = [ctypes.c_void_p]
    cg.CFRelease.restype = None

    return cg


_CG = _load_core_graphics()


def _screen_size() -> tuple[int, int]:
    display_id = _CG.CGMainDisplayID()
    return int(_CG.CGDisplayPixelsWide(display_id)), int(_CG.CGDisplayPixelsHigh(display_id))


def _post_mouse_event(event_type: int, x: float, y: float, button: int = CG_MOUSE_BUTTON_LEFT) -> None:
    point = CGPoint(x, y)
    event = _CG.CGEventCreateMouseEvent(None, event_type, point, button)
    if event:
        _CG.CGEventPost(CG_HID_EVENT_TAP, event)
        _CG.CFRelease(event)


def _post_scroll(lines: int) -> None:
    event = _CG.CGEventCreateScrollWheelEvent(
        None,
        CG_SCROLL_EVENT_UNIT_LINE,
        1,
        ctypes.c_int32(lines),
        0,
    )
    if event:
        _CG.CGEventPost(CG_HID_EVENT_TAP, event)
        _CG.CFRelease(event)


@dataclass
class CursorState:
    """Published cursor state for HUD display."""

    screen_x: int
    screen_y: int
    mapped_x: float
    mapped_y: float


class OneEuroFilter:
    """
    1€ filter for low-latency smoothing of 2D pointer coordinates.

    Reference: Casiez et al., "1€ Filter: A Simple Speed-based Low-pass Filter
    for Noisy Input in Interactive Systems" (CHI 2012).
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.007) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._x_filter = _OneEuroAxis(min_cutoff, beta)
        self._y_filter = _OneEuroAxis(min_cutoff, beta)

    def reset(self) -> None:
        self._x_filter.reset()
        self._y_filter.reset()

    def __call__(self, x: float, y: float, timestamp: Optional[float] = None) -> tuple[float, float]:
        t = timestamp if timestamp is not None else time.perf_counter()
        return self._x_filter(x, t), self._y_filter(y, t)


class _OneEuroAxis:
    def __init__(self, min_cutoff: float, beta: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self._last_value: Optional[float] = None
        self._last_derivative: float = 0.0
        self._last_time: Optional[float] = None

    def reset(self) -> None:
        self._last_value = None
        self._last_derivative = 0.0
        self._last_time = None

    def __call__(self, value: float, timestamp: float) -> float:
        if self._last_time is None or self._last_value is None:
            self._last_value = value
            self._last_time = timestamp
            return value

        dt = max(timestamp - self._last_time, 1e-5)
        derivative = (value - self._last_value) / dt
        ed_derivative = self._exponential_smoothing(self._last_derivative, derivative, self._alpha(dt, 1.0))
        cutoff = self.min_cutoff + self.beta * abs(ed_derivative)
        smoothed = self._exponential_smoothing(self._last_value, value, self._alpha(dt, cutoff))

        self._last_value = smoothed
        self._last_derivative = ed_derivative
        self._last_time = timestamp
        return smoothed

    @staticmethod
    def _alpha(dt: float, cutoff: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    @staticmethod
    def _exponential_smoothing(previous: float, value: float, alpha: float) -> float:
        return alpha * value + (1.0 - alpha) * previous


class MouseController:
    """
    Maps normalized hand coordinates to screen space and drives the system cursor.

    Smoothing pipeline:
      1. Map fingertip into a margin-adjusted screen rectangle.
      2. Apply cursor sensitivity scaling around screen center.
      3. One Euro Filter to reduce jitter while preserving quick movements.
      4. Additional EMA blend controlled by config.smoothing_factor.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.screen_width, self.screen_height = _screen_size()
        self._filter = OneEuroFilter(
            min_cutoff=config.smoothing_min_cutoff,
            beta=config.smoothing_beta,
        )
        self._ema_x: Optional[float] = None
        self._ema_y: Optional[float] = None
        self._dragging = False
        self._last_state = CursorState(0, 0, 0.0, 0.0)
        self._last_x = 0.0
        self._last_y = 0.0

    def reset_smoothing(self) -> None:
        self._filter.reset()
        self._ema_x = None
        self._ema_y = None

    @property
    def cursor_state(self) -> CursorState:
        return self._last_state

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    def _map_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        margin = self.config.frame_margin
        active_min = margin
        active_max = 1.0 - margin
        x = (norm_x - active_min) / max(active_max - active_min, 1e-6)
        y = (norm_y - active_min) / max(active_max - active_min, 1e-6)
        x = min(max(x, 0.0), 1.0)
        y = min(max(y, 0.0), 1.0)

        if self.config.invert_x:
            x = 1.0 - x

        screen_x = x * self.screen_width
        screen_y = y * self.screen_height

        if self.config.cursor_sensitivity != 1.0:
            cx = self.screen_width / 2.0
            cy = self.screen_height / 2.0
            screen_x = cx + (screen_x - cx) * self.config.cursor_sensitivity
            screen_y = cy + (screen_y - cy) * self.config.cursor_sensitivity

        screen_x = min(max(screen_x, 0.0), self.screen_width - 1)
        screen_y = min(max(screen_y, 0.0), self.screen_height - 1)
        return screen_x, screen_y

    def _smooth(self, x: float, y: float) -> tuple[int, int]:
        fx, fy = self._filter(x, y)
        alpha = self.config.smoothing_factor

        if self._ema_x is None or self._ema_y is None:
            self._ema_x, self._ema_y = fx, fy
        else:
            self._ema_x = alpha * fx + (1.0 - alpha) * self._ema_x
            self._ema_y = alpha * fy + (1.0 - alpha) * self._ema_y

        return int(round(self._ema_x)), int(round(self._ema_y))

    def _move_to(self, x: float, y: float) -> None:
        self._last_x, self._last_y = x, y
        _post_mouse_event(CG_EVENT_MOUSE_MOVED, x, y)

    def move_from_hand(self, hand: HandLandmarks) -> CursorState:
        """Move the cursor using the index fingertip (landmark 8)."""
        nx, ny, _ = hand.normalized_point(LANDMARK_INDEX_TIP)
        mapped_x, mapped_y = self._map_to_screen(nx, ny)
        sx, sy = self._smooth(mapped_x, mapped_y)

        if not self._dragging:
            self._move_to(float(sx), float(sy))

        self._last_state = CursorState(screen_x=sx, screen_y=sy, mapped_x=mapped_x, mapped_y=mapped_y)
        return self._last_state

    def left_click(self) -> None:
        _post_mouse_event(CG_EVENT_LEFT_MOUSE_DOWN, self._last_x, self._last_y)
        _post_mouse_event(CG_EVENT_LEFT_MOUSE_UP, self._last_x, self._last_y)

    def right_click(self) -> None:
        _post_mouse_event(CG_EVENT_RIGHT_MOUSE_DOWN, self._last_x, self._last_y, CG_MOUSE_BUTTON_RIGHT)
        _post_mouse_event(CG_EVENT_RIGHT_MOUSE_UP, self._last_x, self._last_y, CG_MOUSE_BUTTON_RIGHT)

    def double_click(self) -> None:
        self.left_click()
        time.sleep(0.05)
        self.left_click()

    def scroll(self, amount: int) -> None:
        if amount != 0:
            _post_scroll(amount)

    def start_drag(self) -> None:
        if not self._dragging:
            _post_mouse_event(CG_EVENT_LEFT_MOUSE_DOWN, self._last_x, self._last_y)
            self._dragging = True

    def end_drag(self) -> None:
        if self._dragging:
            _post_mouse_event(CG_EVENT_LEFT_MOUSE_UP, self._last_x, self._last_y)
            self._dragging = False

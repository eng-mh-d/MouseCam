"""
Application configuration for the Hand Gesture Virtual Mouse.

All tunable parameters live here so behavior can be adjusted without
touching tracking, gesture, or mouse-control logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AppConfig:
    """Central configuration object passed through the application."""

    # -------------------------------------------------------------------------
    # Camera
    # -------------------------------------------------------------------------
    # Camera device index. Use --list-cameras in main.py to find Continuity Camera.
    camera_index: int = 0
    # Capture width/height. 1280x720 balances latency and tracking quality on Apple Silicon.
    frame_width: int = 1280
    frame_height: int = 720
    # Mirror the preview horizontally so hand movement feels natural.
    mirror_preview: bool = True

    # -------------------------------------------------------------------------
    # MediaPipe Hands
    # -------------------------------------------------------------------------
    # 0 = fastest (best for real-time on Apple Silicon), 1 = balanced, 2 = most accurate.
    model_complexity: int = 0
    # Minimum confidence to accept a hand detection / tracking update.
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.6
    # Track a single hand only.
    max_num_hands: int = 1

    # -------------------------------------------------------------------------
    # Cursor mapping & smoothing
    # -------------------------------------------------------------------------
    # Multiplier applied after mapping the fingertip to screen space (>1 = more sensitive).
    cursor_sensitivity: float = 1.0
    # EMA alpha for cursor smoothing (0 = frozen, 1 = no smoothing). Lower = smoother.
    smoothing_factor: float = 0.35
    # One Euro Filter: lower beta = smoother, higher = more responsive to fast motion.
    smoothing_beta: float = 0.007
    # Minimum cutoff frequency for the One Euro Filter (reduces jitter at low speed).
    smoothing_min_cutoff: float = 1.0
    # Invert horizontal axis after mirroring (useful if movement feels reversed).
    invert_x: bool = False
    # Padding inside the frame used as the active mapping region (0.0–0.45).
    frame_margin: float = 0.08

    # -------------------------------------------------------------------------
    # Gesture thresholds (normalized landmark distances, roughly 0.0–1.0)
    # -------------------------------------------------------------------------
    # Distance between thumb tip (4) and index tip (8) to register a pinch.
    click_threshold: float = 0.045
    # Distance between thumb tip (4) and middle tip (12) for right-click pinch.
    right_click_threshold: float = 0.05
    # Seconds thumb+index must stay pinched to trigger a double-click.
    double_click_hold_seconds: float = 1.0
    # Cooldown after a click gesture to avoid repeated triggers.
    click_cooldown_seconds: float = 0.25
    # How curled fingertips must be (relative to PIP) to count as a fist.
    fist_curvature_threshold: float = 0.03
    # How extended index/middle must be to enter scroll mode.
    finger_extended_threshold: float = 0.02
    # Minimum normalized vertical hand movement per frame to scroll.
    scroll_motion_threshold: float = 0.002
    # Scroll amount per qualifying frame (PyAutoGUI scroll units; positive = up).
    scroll_speed: int = 3

    # -------------------------------------------------------------------------
    # Display
    # -------------------------------------------------------------------------
    window_name: str = "Hand Gesture Mouse"
    show_landmarks: bool = True
    show_debug_overlay: bool = True
    # BGR colors for overlay text/lines.
    color_gesture: tuple[int, int, int] = field(default_factory=lambda: (0, 255, 128))
    color_landmark: tuple[int, int, int] = field(default_factory=lambda: (255, 200, 0))
    color_connection: tuple[int, int, int] = field(default_factory=lambda: (80, 80, 255))
    color_hud: tuple[int, int, int] = field(default_factory=lambda: (240, 240, 240))

    # -------------------------------------------------------------------------
    # Runtime
    # -------------------------------------------------------------------------
    # Target processing FPS cap (0 = unlimited).
    target_fps: int = 60
    # Exit when 'q' is pressed in the preview window.
    quit_key: str = "q"


# Default singleton used by the app; main.py may override fields from CLI args.
DEFAULT_CONFIG = AppConfig()

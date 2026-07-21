"""
Hand Gesture Virtual Mouse — main application entry point.

Captures video (including iPhone Continuity Camera), tracks one hand with
MediaPipe, recognizes gestures, and controls the macOS mouse cursor.

Usage:
    python main.py
    python main.py --list-cameras
    python main.py --camera 1 --sensitivity 1.2
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2

from config import AppConfig, DEFAULT_CONFIG
from gesture_detector import GestureDetector, GestureType
from hand_tracker import HandTracker
from mouse_controller import MouseController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Control macOS mouse with hand gestures via Continuity Camera.",
    )
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="List available camera indices and exit.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CONFIG.camera_index,
        help="Camera index (Continuity Camera is often 1 or 2).",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=DEFAULT_CONFIG.cursor_sensitivity,
        help="Cursor sensitivity multiplier.",
    )
    parser.add_argument(
        "--click-threshold",
        type=float,
        default=DEFAULT_CONFIG.click_threshold,
        help="Thumb-index pinch distance threshold for clicks.",
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=DEFAULT_CONFIG.smoothing_factor,
        help="EMA smoothing factor (0-1, higher = more responsive).",
    )
    parser.add_argument(
        "--scroll-speed",
        type=int,
        default=DEFAULT_CONFIG.scroll_speed,
        help="Scroll amount per frame when scrolling.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_CONFIG.frame_width,
        help="Requested camera capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_CONFIG.frame_height,
        help="Requested camera capture height.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal mirroring of the preview.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    config = AppConfig()
    config.camera_index = args.camera
    config.cursor_sensitivity = args.sensitivity
    config.click_threshold = args.click_threshold
    config.smoothing_factor = args.smoothing
    config.scroll_speed = args.scroll_speed
    config.frame_width = args.width
    config.frame_height = args.height
    config.mirror_preview = not args.no_mirror
    return config


def draw_hud(
    frame,
    config: AppConfig,
    gesture_label: str,
    fps: float,
    cursor_x: int,
    cursor_y: int,
    screen_w: int,
    screen_h: int,
) -> None:
    """Draw FPS, gesture name, and mouse coordinates on the preview."""
    if not config.show_debug_overlay:
        return

    lines = [
        f"Gesture: {gesture_label}",
        f"FPS: {fps:.1f}",
        f"Mouse: ({cursor_x}, {cursor_y}) / Screen: {screen_w}x{screen_h}",
        "Press 'q' to quit",
    ]

    y = 28
    for line in lines:
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            line,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            config.color_hud,
            1,
            cv2.LINE_AA,
        )
        y += 28

    # Gesture banner at bottom.
    banner_y = frame.shape[0] - 20
    cv2.putText(
        frame,
        gesture_label,
        (12, banner_y),
        cv2.FONT_HERSHEY_DUPLEX,
        0.9,
        config.color_gesture,
        2,
        cv2.LINE_AA,
    )


def list_cameras() -> None:
    print("Probing cameras (AVFoundation backend)...")
    for index, ok in HandTracker.list_cameras():
        status = "available" if ok else "unavailable"
        print(f"  Index {index}: {status}")
    print(
        "\nTip: iPhone Continuity Camera usually appears as an extra index "
        "after built-in cameras. Select it with: python main.py --camera <index>"
    )


def run_app(config: AppConfig) -> int:
    tracker = HandTracker(config)
    gestures = GestureDetector(config)
    mouse = MouseController(config)

    try:
        tracker.open_camera()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print("Hand Gesture Mouse started.")
    print(f"Screen: {mouse.screen_width}x{mouse.screen_height}")
    print(f"Camera index: {config.camera_index} ({config.frame_width}x{config.frame_height})")
    print("Press 'q' in the preview window to quit.\n")

    frame_interval = 1.0 / config.target_fps if config.target_fps > 0 else 0.0
    last_gesture_label = "Waiting for hand..."

    try:
        while True:
            loop_start = time.perf_counter()
            result = tracker.read()

            if not result.success:
                if result.error:
                    print(f"Capture error: {result.error}", file=sys.stderr)
                continue

            gesture = gestures.detect(result.hand)
            last_gesture_label = gesture.label

            if result.hand is not None:
                if gesture.drag_start:
                    mouse.start_drag()
                if gesture.move_cursor:
                    state = mouse.move_from_hand(result.hand)
                else:
                    state = mouse.cursor_state

                if gesture.should_left_click:
                    mouse.left_click()
                if gesture.should_right_click:
                    mouse.right_click()
                if gesture.should_double_click:
                    mouse.double_click()
                if gesture.scroll_amount:
                    mouse.scroll(gesture.scroll_amount)
                if gesture.drag_end:
                    mouse.end_drag()
            else:
                state = mouse.cursor_state
                if mouse.is_dragging:
                    mouse.end_drag()

            draw_hud(
                result.frame,
                config,
                last_gesture_label,
                result.fps,
                state.screen_x,
                state.screen_y,
                mouse.screen_width,
                mouse.screen_height,
            )

            cv2.imshow(config.window_name, result.frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(config.quit_key):
                break

            if frame_interval > 0:
                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if mouse.is_dragging:
            mouse.end_drag()
        tracker.close()
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    args = parse_args()
    if args.list_cameras:
        list_cameras()
        return 0

    config = build_config(args)
    return run_app(config)


if __name__ == "__main__":
    raise SystemExit(main())

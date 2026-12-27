import math
import cv2
import numpy as np


def _draw_badge(
    frame: np.ndarray,
    text: str,
    center_x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float = 0.54,
) -> None:
    """يرسم شارة نصية بخلفية داكنة داخل حدود الإطار لتفادي القص أو التداخل."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    x = max(12, min(w - tw - 12, center_x - tw // 2))
    y = max(th + 12, min(h - 52, y))

    pad_x, pad_y = 6, 4
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (x - pad_x, y - th - pad_y),
        (x + tw + pad_x, y + pad_y),
        (14, 16, 22),
        -1,
    )
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def draw_hud_marker(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    state: str,
    t_sec: float,
    lock_progress: float = 0.0,
    show_clone_label: bool = False,
    start_sec: float = 13.5,
) -> None:
    """يرسم علامة HUD متحركة بدون bounding box بدءاً من الثانية المحددة."""
    if t_sec < start_sec:
        return

    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) // 2
    head_y = max(28, y1 - 24)
    normalized_state = (state or "UNKNOWN").upper()

    if normalized_state == "UNKNOWN":
        pulse = 4 + int(1.5 * math.sin(t_sec * 5.0))
        cv2.circle(frame, (cx, head_y), pulse, (215, 220, 228), -1, cv2.LINE_AA)

    elif normalized_state == "CANDIDATE":
        radius = 18
        angle = (t_sec * 150.0) % 360.0
        yellow = (0, 220, 255)
        cv2.ellipse(
            frame, (cx, head_y), (radius, radius), 0, angle, angle + 75, yellow, 2, cv2.LINE_AA
        )
        cv2.ellipse(
            frame,
            (cx, head_y),
            (radius, radius),
            0,
            angle + 180,
            angle + 255,
            yellow,
            2,
            cv2.LINE_AA,
        )

    elif normalized_state == "CLONE":
        cyan = (255, 230, 0)
        bob = int(4 * math.sin(t_sec * 6.0))
        tip = (cx, max(26, y1 - 8 + bob))
        pts = np.array(
            [
                tip,
                (cx - 8, max(12, y1 - 22 + bob)),
                (cx + 8, max(12, y1 - 22 + bob)),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [pts], cyan)
        if show_clone_label:
            _draw_badge(frame, "CLONE", cx, y1 - 32 + bob, cyan, scale=0.48)

    elif normalized_state == "DETECTED":
        red = (40, 40, 255)
        glow = (95, 95, 255)
        progress = min(max(lock_progress, 0.0), 1.0)
        radius = int(34 - 18 * progress)
        cv2.circle(frame, (cx, head_y), radius + 5, glow, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, head_y), radius, red, 2, cv2.LINE_AA)
        if progress >= 1.0:
            _draw_badge(frame, "TARGET LOCKED", cx, head_y - radius - 14, red, scale=0.56)


def draw_status_bar(
    frame: np.ndarray,
    subject: dict | None,
    state: str,
    sim: float,
    track_id: int,
    hsv_status: str,
    t_sec: float,
    start_sec: float = 13.5,
) -> None:
    """يرسم شريط بيانات نظيف في أسفل الإطار بدءاً من الثانية المحددة."""
    if t_sec < start_sec:
        return

    h, w = frame.shape[:2]
    bar_h = 34
    y_top = max(0, h - bar_h)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, y_top), (w, h), (14, 16, 20), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    name = subject["full_name"] if subject and subject.get("full_name") else "Albert Wesker"
    age = subject["age"] if subject and subject.get("age") is not None else 67
    coat = subject["appearance_desc"] if subject and subject.get("appearance_desc") else "Black Coat"
    eyes = subject["distinctive_marks"] if subject and subject.get("distinctive_marks") else "Red Eyes"

    text = (
        f"SUBJ-001 | {name} | Age: {age} | {coat} | {eyes} | "
        f"STATE: {state} | sim={sim:.2f} | ID:{track_id} | HSV: {hsv_status}"
    )
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (tw, _), _ = cv2.getTextSize(text, font, scale, thickness)
    if tw > w - 24:
        scale = max(0.38, scale * (w - 24) / max(tw, 1))

    cv2.putText(
        frame,
        text,
        (16, h - 10),
        font,
        scale,
        (235, 240, 245),
        thickness,
        cv2.LINE_AA,
    )
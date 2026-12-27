"""RedEyes - cinematic scan.

CenterFace      : face positions (pip install deface --no-deps)
Red eye-pair    : decides who the real target is (once locked, stays locked)
YOLO26n + OSNet : appearance score of the target (saved to cv_events.json)
SQLite          : subject data

Input may be 4K: every frame is processed and saved at 1920x1080 (H.264, high quality).
Needs: pip install imageio-ffmpeg
"""
import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import supervision as sv
from PIL import Image, ImageDraw, ImageFont
from reid import ReIDModel
from ultralytics import YOLO

from database import get_subject_by_id, load_all_references

VIDEO_PATH = "outputs/FULL.mp4"
OUTPUT_PATH = "outputs/redeyes_scan_1080p.mp4"
EVENTS_JSON = Path("outputs/cv_events.json")
FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

CV_START_SEC = 16.0   # where the scan shot starts
CV_END_SEC = 26.45    # your montage fades to black here, so stop just before it
ONLY_SCAN = True      # save the scan shot alone, to drop back into the montage
SLOW = 2             # slow motion factor once the red eyes lock
HOLD_SEC = 3.0       # still frame at the end, the push-in keeps moving
ZOOM_MAX = 1.16      # very slow push-in from the lock to the last frame
BAR = 96             # cinema bars, on every shot
MIN_FACE = 85
CLONE_AFTER = 14      # frames before a face is logged as a clone
LOCK_AFTER = 6
VERIFY_MIN = 36      # shortest eye check (frames)
VERIFY_HITS = 18     # frames that must really show red eyes during the check
VERIFY_PATIENCE = 48 # give up after this many frames without red eyes

CARD_X, CARD_Y, CARD_W, CARD_H, EYE_H = 1384, 262, 440, 516, 116
STEEL = (200, 185, 150)                           # BGR
ICE, ACCENT = (250, 246, 240), (74, 62, 255)      # BGR: the only two interface colours


# ---------------------------------------------------------------- detection
def load_face_net():
    spec = importlib.util.find_spec("deface")
    if spec is None:
        raise RuntimeError("Run: .venv\\Scripts\\python.exe -m pip install deface --no-deps")
    return cv2.dnn.readNetFromONNX(str(Path(spec.origin).parent / "centerface.onnx"))


def find_faces(net, frame, threshold=0.45, W=1280, H=736):
    net.setInput(cv2.dnn.blobFromImage(frame, 1.0, (W, H), (0, 0, 0), swapRB=True))
    heat, scale, offset, _ = net.forward(["537", "538", "539", "540"])
    sx, sy = frame.shape[1] / W, frame.shape[0] / H
    boxes, scores = [], []
    for y, x in zip(*np.where(heat[0, 0] > threshold)):
        h, w = np.exp(scale[0, :2, y, x]) * 4
        cx = (x + offset[0, 1, y, x] + 0.5) * 4 * sx
        cy = (y + offset[0, 0, y, x] + 0.5) * 4 * sy
        boxes.append([int(cx - w * sx / 2), int(cy - h * sy / 2), int(w * sx), int(h * sy)])
        scores.append(float(heat[0, 0, y, x]))
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.3)
    return [boxes[i] for i in np.array(keep, dtype=int).flatten()]


def find_red_eyes(frame, top=0.2):
    """Two small saturated red spots, level with each other, on a dark lens."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = (cv2.inRange(hsv, (0, 170, 90), (8, 255, 255))
            | cv2.inRange(hsv, (172, 170, 90), (180, 255, 255)))
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    blobs = [(centers[i], stats[i]) for i in range(1, count)
             if 6 <= stats[i, 4] <= 900 and stats[i, 2] <= 50 and stats[i, 3] <= 35]
    best = None
    for a in range(len(blobs)):
        for b in range(a + 1, len(blobs)):
            (p, s), (q, t) = blobs[a], blobs[b]
            dx, dy = abs(p[0] - q[0]), abs(p[1] - q[1])
            if not (max(30, 0.9 * (s[2] + t[2])) <= dx <= 170 and dy <= 0.15 * dx
                    and 0.35 <= s[4] / t[4] <= 2.8):
                continue
            mx, my = (p + q) / 2
            if my < frame.shape[0] * top:
                continue
            x0, x1 = int(max(min(p[0], q[0]) - dx * 0.25, 0)), int(max(p[0], q[0]) + dx * 0.25)
            y0, y1 = int(max(my - dx * 0.22, 0)), int(my + dx * 0.22)
            if np.median(hsv[y0:y1, x0:x1, 2]) > 95:
                continue
            if best is None or dx > best[2]:
                best = (float(mx), float(my), float(dx))
    return best


def eyes_in_face(frame, box):
    """Look for the red pair only inside one face."""
    cx, cy, w, h = box
    x0, y0 = max(int(cx - w * 0.6), 0), max(int(cy - h * 0.5), 0)
    region = frame[y0:int(cy + h * 0.2), x0:int(cx + w * 0.6)]
    if region.size == 0:
        return None
    found = find_red_eyes(region, top=0.0)
    return None if found is None else (found[0] + x0, found[1] + y0, found[2])


def contains(box, point):
    cx, cy, w, h = box
    return abs(point[0] - cx) < w / 2 and abs(point[1] - cy) < h / 2


def to_box(face):
    x, y, w, h = face
    return np.array([x + w / 2, y + h / 2, w, h], np.float32)


class FaceTracker:
    """Nearest-centre tracker with smoothing for the clone markers."""

    def __init__(self):
        self.tracks, self.next_id = {}, 1

    def update(self, faces):
        free = dict(self.tracks)
        current = {}
        for face in sorted(faces, key=lambda f: -f[3]):
            new = to_box(face)
            best = min(free, key=lambda i: np.linalg.norm(free[i]["box"][:2] - new[:2]), default=None)
            if best is not None and np.linalg.norm(free[best]["box"][:2] - new[:2]) < max(new[2], 60):
                track = free.pop(best)
                track["box"] += 0.55 * (new - track["box"])
                track["age"] += 1
                current[best] = track
            else:
                current[self.next_id] = {"box": new, "age": 0}
                self.next_id += 1
        self.tracks = current
        return current


class TargetLock:
    """Red eyes start the lock. After that the face itself is followed,
    so a glint on the glasses cannot drop the target."""

    def __init__(self):
        self.locked, self.box, self.rel = False, None, None
        self.seen, self.streak, self.gap, self.age = None, 0, 0, 0
        self.vel = np.zeros(2, np.float32)
        self.confirmed, self.hits, self.dry, self.lost, self.since = False, 0, 0, 0, 0

    def reset(self):
        self.__init__()

    def eyes(self):
        cx, cy, w, h = self.box
        rx, ry, rd = self.rel
        return float(cx + rx * w), float(cy + ry * h), float(rd * w)

    def _remember_eyes(self, eyes, box):
        cx, cy, w, h = box
        rel = np.array([(eyes[0] - cx) / w, (eyes[1] - cy) / h, eyes[2] / w])
        self.rel = rel if self.rel is None else 0.6 * self.rel + 0.4 * rel

    def update(self, eyes, faces):
        boxes = [to_box(f) for f in faces]
        if not self.locked:
            if eyes is None:
                self.gap += 1
                if self.gap > 8:
                    self.seen, self.streak = None, 0
                return False
            near = self.seen is not None and np.hypot(eyes[0] - self.seen[0], eyes[1] - self.seen[1]) < 90
            self.streak = self.streak + 1 if near else 1
            self.seen, self.gap = eyes, 0
            owner = next((b for b in boxes if contains(b, eyes)), None)
            if self.streak >= LOCK_AFTER and owner is not None:
                self.locked, self.box = True, owner
                self._remember_eyes(eyes, owner)
            return self.locked

        self.age += 1
        if self.confirmed:
            self.since += 1
        guess = self.box[:2] + self.vel
        same = [b for b in boxes
                if np.linalg.norm(b[:2] - guess) < 0.7 * self.box[2] and 0.7 < b[3] / self.box[3] < 1.4]
        with_eyes = [b for b in same if eyes is not None and contains(b, eyes)]
        if same:
            new = min(with_eyes or same, key=lambda b: np.linalg.norm(b[:2] - guess))
            old = self.box[:2].copy()
            self.box = self.box + 0.7 * (new - self.box)
            self.vel = 0.5 * self.vel + 0.5 * (self.box[:2] - old)
            if eyes is not None and contains(new, eyes):
                self._remember_eyes(eyes, new)
        else:  # face missed for a moment: keep gliding
            self.box[:2] = guess
            self.vel *= 0.8
        self.lost = 0 if same else self.lost + 1
        if not self.confirmed:  # the eye check: red has to keep showing up
            seen = eyes is not None and contains(self.box, eyes)
            self.hits += seen
            self.dry = 0 if seen else self.dry + 1
            if self.dry > VERIFY_PATIENCE or self.lost > 12:
                self.reset()
                return False
            self.confirmed = self.age >= VERIFY_MIN and self.hits >= VERIFY_HITS
        return True


# ---------------------------------------------------------------- drawing
_fonts = {}


def font(weight, size):
    if (weight, size) not in _fonts:
        path = FONT_DIR / f"Barlow-{weight}.ttf"
        if not path.exists():
            raise FileNotFoundError(f"Missing font: {path}")
        _fonts[weight, size] = ImageFont.truetype(str(path), size)
    return _fonts[weight, size]


def type_layer(img, x, y, w, h, paint):
    """Draw smooth text on one region of a BGR frame. paint() uses local coordinates."""
    roi = img[y:y + h, x:x + w]
    base = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    paint(ImageDraw.Draw(layer))
    merged = Image.alpha_composite(base, layer).convert("RGB")
    img[y:y + h, x:x + w] = cv2.cvtColor(np.array(merged), cv2.COLOR_RGB2BGR)


def spaced(draw, xy, value, fnt, fill, gap, anchor="l"):
    width = sum(fnt.getlength(c) for c in value) + gap * (len(value) - 1)
    x, y = xy
    x -= {"l": 0, "m": width / 2, "r": width}[anchor]
    for c in value:
        draw.text((x, y), c, font=fnt, fill=fill, anchor="ls")
        x += fnt.getlength(c) + gap


def ease(v):
    v = float(np.clip(v, 0, 1))
    return 1 - (1 - v) ** 3


def brackets(img, cx, cy, w, h, color, thick=1, corner=0.2):
    x1, x2 = int(cx - w / 2), int(cx + w / 2)
    y1, y2 = int(cy - h / 2), int(cy + h / 2)
    c = max(7, int(w * corner))
    for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (x, y), (x + dx * c, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * c), color, thick, cv2.LINE_AA)


def grade(frame, t, spot=None, spot_strength=0.0):
    """Cool film grade, vignette, and a spotlight on the target after the lock."""
    h, w = frame.shape[:2]
    amount = min(t, 1.0)
    tint = 1.0 + (np.array([1.06, 1.0, 0.94], np.float32) - 1.0) * amount
    out = frame.astype(np.float32) * tint
    yy, xx = np.ogrid[:h, :w]
    vignette = 1.0 - 0.35 * np.clip((((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2) * 2.4, 0, 1)
    shade = 1.0 + (vignette - 1.0) * amount
    if spot is not None:
        d = np.sqrt((xx - spot[0]) ** 2 + ((yy - spot[1]) * 0.85) ** 2)
        light = np.clip((d - spot[2] * 0.9) / (spot[2] * 1.3), 0, 1)
        shade = shade * (1.0 - 0.55 * spot_strength * light)
    return np.clip(out * shade[..., None], 0, 255).astype(np.uint8)


class Scanner:
    """Checks the front faces one at a time and gives each a verdict."""

    STEP = 12       # frames spent on each face
    FRONT = 150     # smaller faces belong to the back rows

    def __init__(self, reserved=()):
        self.checked, self.current, self.age = {}, None, 0
        self.reserved = set(reserved)   # the face whose eyes will turn red

    def draw(self, img, tracks, skip):
        visible = {i: t for i, t in tracks.items() if t["box"][3] >= self.FRONT
                   and i not in self.reserved and 90 < t["box"][0] < img.shape[1] - 90 and not (skip is not None and contains(skip, t["box"][:2]))}
        if self.current in visible:
            self.age += 1
            if self.age >= self.STEP:
                self.checked[self.current] = 0
                self.current = None
        else:
            self.current = None
        if self.current is None:
            waiting = [i for i in visible if i not in self.checked]
            if waiting:  # nearest to the middle first
                self.current = min(waiting, key=lambda i: abs(visible[i]["box"][0] - img.shape[1] / 2))
                self.age = 0

        for tid, track in visible.items():
            cx, cy, w, h = track["box"]
            if tid in self.checked:
                self.checked[tid] += 1
                flash = 1 - ease(self.checked[tid] / 24)
                if flash > 0.02:
                    faded = img.copy()
                    brackets(faded, cx, cy, w * 1.14, h * 1.08, STEEL, 2, 0.14)
                    cv2.addWeighted(faded, flash, img, 1 - flash, 0, img)
                self.label(img, cx, cy + h * 0.66, "CLONE", 120 + int(135 * flash))
            elif tid == self.current:
                p = ease(self.age / 8)
                grow = 1.42 - 0.28 * p
                glow = np.zeros_like(img)
                brackets(glow, cx, cy, w * grow, h * grow * 0.95, (255, 225, 190), 7, 0.18)
                cv2.add(img, cv2.GaussianBlur(glow, (0, 0), 7), img)
                brackets(img, cx, cy, w * grow, h * grow * 0.95, (250, 246, 240), 2, 0.18)
                y = cy - h / 2 + h * (0.5 - 0.5 * np.cos(np.pi * self.age / self.STEP))
                x0, x1 = max(int(cx - w * 0.55), 0), min(int(cx + w * 0.55), img.shape[1])
                y0, y1 = max(int(y) - 22, 0), min(int(y) + 3, img.shape[0])
                ramp = np.linspace(0, 1, max(y1 - y0, 1), dtype=np.float32)[:, None, None] ** 2
                fade = np.sin(np.linspace(0, np.pi, max(x1 - x0, 1), dtype=np.float32))[None, :, None]
                band = img[y0:y1, x0:x1]
                img[y0:y1, x0:x1] = np.clip(band + ramp * fade * np.array([150, 130, 110], np.float32),
                                            0, 255).astype(np.uint8)

    @staticmethod
    def label(img, cx, y, text, alpha):
        x, y = int(cx - 70), int(y)
        if 0 <= x <= img.shape[1] - 140 and BAR <= y <= img.shape[0] - BAR - 36:
            def tag(d):
                d.line((52, 3, 88, 3), fill=(226, 232, 240, alpha), width=2)
                d.text((71, 32), " ".join(text), font=font("SemiBold", 21), fill=(0, 0, 0, alpha), anchor="ms")
                d.text((70, 31), " ".join(text), font=font("SemiBold", 21), fill=(232, 238, 246, alpha), anchor="ms")
            type_layer(img, x, y, 140, 36, tag)


_x = np.arange(256) / 255.0
_curve = np.clip(_x + 0.55 * _x * (1 - _x) * (_x - 0.42), 0, 1)            # gentle S-curve
_LUT = np.dstack([np.clip(_curve + tint * (1 - _x) ** 2 + warm * _x ** 2, 0, 1) * 255
                  for tint, warm in ((0.030, -0.020), (0.012, 0.0), (-0.012, 0.018))]).astype(np.uint8)
_GRAIN = [cv2.GaussianBlur(np.random.default_rng(i).normal(0, 4.2, (1080, 1920)).astype(np.float32), (0, 0), 0.7)
          for i in range(6)]


def film_look(img, index):
    """Teal shadows, warm highlights, soft bloom around the lights and fine grain."""
    out = cv2.LUT(img, _LUT)
    small = cv2.resize(out, (480, 270), interpolation=cv2.INTER_AREA)
    bright = cv2.subtract(small, (150, 150, 150, 0))
    bloom = cv2.resize(cv2.GaussianBlur(bright, (0, 0), 9), (1920, 1080))
    out = cv2.addWeighted(out, 1.0, bloom, 0.85, 0)
    return np.clip(out + _GRAIN[index % len(_GRAIN)][..., None], 0, 255).astype(np.uint8)


def draw_target(img, box, age, since):
    """White while checking, exactly like the clone frame. Red once confirmed."""
    cx, cy, w, h = box
    mix = ease(since / 10) if since >= 0 else 0.0
    line = tuple(int(a + (b - a) * mix) for a, b in zip(ICE, ACCENT))
    halo = tuple(int(a + (b - a) * mix) for a, b in zip((255, 225, 190), ACCENT))
    grow = 1.42 - 0.26 * ease(age / 10)
    if 0 <= since < 14:  # one small "click" at the match
        grow += 0.10 * np.sin(np.pi * since / 14)
    glow = np.zeros_like(img)
    brackets(glow, cx, cy, w * grow, h * grow * 0.95, halo, 8, 0.18)
    cv2.add(img, cv2.GaussianBlur(glow, (0, 0), 8), img)
    brackets(img, cx, cy, w * grow, h * grow * 0.95, line, 2, 0.18)


def eye_crop(clean, eyes):
    """Crop with exactly the card's aspect ratio, so the eyes are never stretched."""
    ex, ey, dx = eyes
    half_w = dx * 1.05
    half_h = half_w * EYE_H / (CARD_W - 60)
    size = (max(int(half_w * 2), 2), max(int(half_h * 2), 2))
    crop = cv2.getRectSubPix(clean, size, (float(ex), float(ey)))
    return cv2.resize(crop, (CARD_W - 60, EYE_H), interpolation=cv2.INTER_LANCZOS4)


def draw_card(img, box, strip, rows, name, age, since):
    """A slim glass panel: title, eyes, name, four facts. since < 0 while checking."""
    show = ease(age / 14)
    x, y, w, pad = CARD_X + int(36 * (1 - show)), CARD_Y, CARD_W, 30
    grow = ease(since / 18) if since >= 0 else 0.0
    closed = 82 + EYE_H + 30
    h = closed + int((CARD_H - closed) * grow)
    before = img[y:y + h, x:x + w].copy()

    start = (int(box[0] + box[2] * 0.68), y + 82 + EYE_H // 2)
    if start[0] < x - 20:  # hairline from the face to the panel
        cv2.line(img, start, (x, start[1]), (190, 180, 168), 1, cv2.LINE_AA)
        cv2.circle(img, start, 3, ICE, -1, cv2.LINE_AA)

    glass = cv2.GaussianBlur(before, (0, 0), 18)
    img[y:y + h, x:x + w] = cv2.addWeighted(glass, 0.25, np.full_like(glass, (34, 25, 16)), 0.75, 0)
    img[y + 70:y + 70 + EYE_H, x + pad:x + w - pad] = cv2.resize(
        cv2.LUT(strip, _LUT), (w - 2 * pad, EYE_H), interpolation=cv2.INTER_AREA)

    def paint(d):
        ice = (236, 242, 250)
        title, colour = ("SUBJECT FILE", (255, 70, 80)) if since >= 0 else ("VERIFYING", ice)
        spaced(d, (pad, 45), title, font("SemiBold", 21), (*colour, 255), 5)
        d.rounded_rectangle((0, 0, w - 1, h - 1), 14, outline=(180, 205, 225, 70), width=1)
        if since < 0:
            return

        def alpha(delay):
            return int(255 * ease((since - delay) / 12))

        base = 70 + EYE_H
        d.text((pad, base + 62), name, font=font("SemiBold", 46), fill=(*ice, alpha(3)), anchor="ls")
        for i, (label, value) in enumerate(rows):
            top = base + 86 + i * 56
            if top + 56 > h:
                break
            a = alpha(8 + i * 5)
            key = label == "Marks"  # the detail that gave him away
            d.line((pad, top, w - pad, top), fill=(180, 205, 225, a // 6), width=1)
            spaced(d, (pad, top + 36), label.upper(), font("Medium", 20), (150, 172, 192, a), 3)
            fnt = font("SemiBold" if key else "Medium", 31)
            while value and fnt.getlength(value) > w - 2 * pad - 150:
                value = value[:-1]
            d.text((w - pad, top + 37), value, font=fnt, anchor="rs",
                   fill=(255, 82, 90, a) if key else (*ice, a))

    type_layer(img, x, y, w, h, paint)
    mask = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), 28, fill=255)
    a = np.asarray(mask.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255 * show
    img[y:y + h, x:x + w] = (img[y:y + h, x:x + w] * a + before * (1 - a)).astype(np.uint8)


def cinema_bars(img):
    img[:BAR] = 0
    img[-BAR:] = 0


def draw_titles(img, t, status, age, checked):
    """Only two things live in the bars: the project name and the status."""
    h, w = img.shape[:2]
    fade = int(255 * ease(t * 2))

    def top(d):
        spaced(d, (64, BAR // 2 + 11), "REDEYES", font("SemiBold", 34), (236, 234, 230, fade), 6)
        spaced(d, (w - 64, BAR // 2 + 10), f"FACES CHECKED  {checked:02d}", font("Medium", 26),
               (160, 168, 180, fade), 4, "r")

    def bottom(d):
        text, rgb = {"scan": ("SCANNING", (170, 176, 186)), "check": ("CHECKING EYES", (236, 242, 250)),
                     "found": ("SUBJECT IDENTIFIED", (255, 70, 80))}[status]
        a = fade if status == "scan" else int(255 * ease(age / 10))
        spaced(d, (w / 2, BAR // 2 + 13), text, font("SemiBold", 38), (*rgb, a), 10, "m")

    type_layer(img, 0, 0, w, BAR, top)
    type_layer(img, 0, h - BAR, w, BAR, bottom)


class VideoOut:
    """H.264 through ffmpeg: far sharper than OpenCV's mp4v."""

    def __init__(self, path, width, height, fps):
        self.process = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE)
        self.count, self.fps = 0, fps

    def write(self, frame):
        self.process.stdin.write(frame.tobytes())
        self.count += 1
        print(f"\rFrame {self.count:4d} done  ({self.count / self.fps:5.1f}s of video)", end="", flush=True)

    def release(self):
        print("\nFinishing the video file...", flush=True)
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError("ffmpeg failed, see the message above")


def push_in(frame, box, amount):
    """Sub-pixel zoom towards the target. Returns the frame and the moved box."""
    h, w = frame.shape[:2]
    scale = 1 + (ZOOM_MAX - 1) * amount
    cx, cy = w / 2, h * 0.42
    m = np.float32([[scale, 0, cx * (1 - scale)], [0, scale, cy * (1 - scale)]])
    moved = np.array([scale * box[0] + m[0, 2], scale * box[1] + m[1, 2],
                      scale * box[2], scale * box[3]], np.float32)
    return cv2.warpAffine(frame, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), moved


def to_1080(frame):
    if frame.shape[1] == 1920 and frame.shape[0] == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)


def read_frames(cap, is_slow):
    """Frames of the video at 1080p. Once is_slow() is true, in-between frames are added."""
    previous = None
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        frame = to_1080(frame)
        if previous is not None and is_slow():
            for k in range(1, SLOW):
                yield cv2.addWeighted(previous, 1 - k / SLOW, frame, k / SLOW, 0)
        previous = frame.copy()
        yield frame


# ---------------------------------------------------------------- first pass
def find_target_tracks(face_net):
    """Watch the scan shot once and note which face ends up with red eyes, so
    that face is never stamped CLONE before its eyes light up (offline only)."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    tracker, hits, index = FaceTracker(), Counter(), 0
    print("First pass: looking for the red eyes...", flush=True)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = index / fps
        index += 1
        if now < CV_START_SEC:
            continue
        if cap.get(cv2.CAP_PROP_POS_FRAMES) > CV_END_SEC * fps:
            break
        frame = to_1080(frame)
        tracks = tracker.update(find_faces(face_net, frame))
        eyes = find_red_eyes(frame)
        if eyes is not None:
            hits.update(tid for tid, tr in tracks.items() if contains(tr["box"], eyes))
    cap.release()
    return {tid for tid, count in hits.items() if count >= LOCK_AFTER}


# ---------------------------------------------------------------- main loop
def main():
    refs = load_all_references()
    if not refs:
        raise RuntimeError("No reference embeddings in DB. Run enroll_subject.py first.")
    ref_matrix = np.vstack([r["embedding"] for r in refs])
    person_id = refs[0]["person_id"]
    subject = get_subject_by_id(person_id) or {}
    name = str(subject.get("full_name") or person_id)
    rows = [(label, str(value or "-")) for label, value in (
        ("Age", subject.get("age")), ("Outfit", subject.get("appearance_desc")),
        ("Marks", subject.get("distinctive_marks")), ("Subject ID", person_id))]
    font("Regular", 21)  # fail early if the fonts are missing

    face_net = load_face_net()
    detector = YOLO("yolo26n.pt")
    reid = ReIDModel.from_pretrained("osnet_x1_0_msmt17_combineall")

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    out = VideoOut(OUTPUT_PATH, 1920, 1080, fps)

    events = {"cv_start_s": CV_START_SEC, "clones_logged": [], "eye_check_started_s": None,
              "target_detected_s": None, "appearance_score": None}
    tracker, lock, clones = FaceTracker(), TargetLock(), set()
    strip, card_age, last = None, -1, None
    scanner = Scanner(find_target_tracks(face_net))
    grain_index = [0]
    total = 0.0
    frame_idx = 0

    def render(clean, tracks, t):
        sure = lock.locked and lock.confirmed
        spot = (lock.box[0], lock.box[1], lock.box[3]) if lock.locked else None
        strength = 0.4 * ease(lock.age / 20) + (0.6 * ease(lock.since / 14) if sure else 0)
        frame = grade(clean, t * 2, spot, strength)
        fade = 1.0 - ease((lock.since - 6) / 16) if sure else 1.0
        if fade > 0:  # the scan marks fade out once the target is confirmed
            marked = frame.copy()
            scanner.draw(marked, tracks, lock.box if lock.locked else None)
            frame = cv2.addWeighted(marked, fade, frame, 1 - fade, 0)
        box = None
        if lock.locked:
            box = lock.box
            draw_target(frame, box, lock.age, lock.since if sure else -1)
            progress = min(lock.age / zoom_frames, 1.0)
            if progress > 0:  # one continuous move from the live shot into the last frame
                frame, box = push_in(frame, box, float(progress * progress * (3 - 2 * progress)))
        grain_index[0] += 1
        frame = film_look(frame, grain_index[0])
        if box is not None and card_age >= 0:  # the card sits on top of the film look, kept crisp
            draw_card(frame, box, strip, rows, name, card_age, lock.since if sure else -1)
        intro = ease(t / 0.9)
        if intro < 1:
            frame = cv2.convertScaleAbs(frame, alpha=intro)
        cinema_bars(frame)
        status = "found" if sure else "check" if lock.locked else "scan"
        draw_titles(frame, t, status, lock.since if sure else lock.age, len(scanner.checked))
        return frame

    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    zoom_frames = 1
    for clean in read_frames(cap, lambda: lock.locked):
        now = frame_idx / fps
        frame_idx += 1
        if now < CV_START_SEC:
            if not ONLY_SCAN:
                cinema_bars(clean)
                out.write(clean)
            continue
        if cap.get(cv2.CAP_PROP_POS_FRAMES) > CV_END_SEC * fps:
            break

        eyes = eyes_in_face(clean, lock.box) if lock.locked else find_red_eyes(clean)
        faces = find_faces(face_net, clean)
        tracks = tracker.update(faces)
        was_locked = lock.locked
        locked = lock.update(eyes, faces)
        if locked and not was_locked:  # plan one push-in up to the very last frame
            left = total - cap.get(cv2.CAP_PROP_POS_FRAMES)
            zoom_frames = max(left * SLOW + HOLD_SEC * fps, 1)

        for tid, tr in tracks.items():
            is_target = locked and contains(lock.box, tr["box"][:2])
            if tr["age"] >= CLONE_AFTER and tr["box"][3] >= MIN_FACE and tid not in clones and not is_target and tid not in scanner.reserved:
                clones.add(tid)
                events["clones_logged"].append({"id": tid, "t": round(now, 3)})

        if locked:
            if events["eye_check_started_s"] is None:
                events["eye_check_started_s"] = round(now, 3)
            if lock.confirmed and events["target_detected_s"] is None:
                events["target_detected_s"] = round(now, 3)
            if strip is None or (eyes is not None and contains(lock.box, eyes)):
                strip = eye_crop(clean, eyes if eyes and contains(lock.box, eyes) else lock.eyes())
            if card_age >= 0:
                card_age += 1
            elif lock.age >= 8 and lock.box[0] + lock.box[2] * 0.7 < CARD_X:
                card_age = 0
            if lock.age % 6 == 0:
                result = detector.predict(clean, classes=[0], conf=0.35, device=0, verbose=False)[0]
                ex, ey, _ = lock.eyes()
                bodies = [b for b in result.boxes.xyxy.cpu().numpy()
                          if b[0] < ex < b[2] and b[1] < ey < b[1] + 0.5 * (b[3] - b[1])]
                if bodies:
                    body = max(bodies, key=lambda b: b[3] - b[1])
                    emb = reid.extract_embeddings(sv.Detections(xyxy=np.array([body], np.float32)), clean)[0]
                    score = float(np.max(ref_matrix @ (emb / max(np.linalg.norm(emb), 1e-12))))
                    events["appearance_score"] = round(score, 3)

        if not locked:  # a failed check clears the card
            strip, card_age = None, -1
            events["eye_check_started_s"] = None
        last = (clean, tracks, now - CV_START_SEC)
        out.write(render(*last))

    # slow push-in on the last frame, with fine grain so it never looks stuck
    if last is not None and lock.locked and lock.confirmed:
        clean, tracks, t = last
        for i in range(int(HOLD_SEC * fps)):
            lock.age += 1
            lock.since += 1
            card_age += 1
            frame = render(clean, tracks, t + (i + 1) / fps)
            out.write(frame)

    cap.release()
    out.release()
    EVENTS_JSON.write_text(json.dumps(events, indent=2), encoding="utf-8")
    print(f"Saved: {OUTPUT_PATH}")
    print(f"Face tracks marked as clone: {len(clones)}")
    print(f"Target DETECTED at: {events['target_detected_s']}s")


if __name__ == "__main__":
    main()
"""Trim ease-in/ease-out frames from BEZIER shots, merge all 5 at high quality,
and print the exact recalculated timeline for audio syncing.

Run:
  .venv\\Scripts\\python.exe src\\merge_shots.py
"""
import shutil
import subprocess
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_VIDEO = OUT_DIR / "redeyes_full_raw_1080p.mp4"

# (label, filename, trim_start_frames, trim_end_frames)
# Only trim 12 frames (0.5s @ 24fps) off start/end of BEZIER shots so motion stays steady.
SHOT_PLAN = [
    ("exterior", "shot_exterior_final.mp4", 0, 0),
    ("lobby", "shot_lobby_final.mp4", 12, 12),
    ("high_sweep", "shot_high_sweep_final.mp4", 12, 12),
    ("side_profile", "shot_side_profile_final.mp4", 12, 12),
    ("scan", "shot_scan_final.mp4", 0, 0),
]


def inspect_clip(path: Path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, frames, width, height


def merge_with_ffmpeg(plan_items, output_path: Path):
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False

    cmd = [ffmpeg_bin, "-y"]
    filter_parts = []
    concat_inputs = []

    for i, item in enumerate(plan_items):
        cmd.extend(["-i", str(item["path"])])
        start_f = item["start_f"]
        end_f = item["end_f"]  # exclusive
        filter_parts.append(
            f"[{i}:v]trim=start_frame={start_f}:end_frame={end_f},setpts=PTS-STARTPTS[v{i}]"
        )
        concat_inputs.append(f"[v{i}]")

    filter_complex = ";".join(filter_parts) + f";{''.join(concat_inputs)}concat=n={len(plan_items)}:v=1:a=0[outv]"

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-c:v", "libx264",
        "-crf", "16",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        print("[merge] Used ffmpeg (libx264 CRF 16, exact frame trim, high quality).")
        return True

    print("[merge] ffmpeg failed, falling back to OpenCV:", res.stderr.strip()[:300])
    return False


def merge_with_opencv(plan_items, output_path: Path, fps: float, size):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video: {output_path}")

    try:
        for item in plan_items:
            cap = cv2.VideoCapture(str(item["path"]))
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if item["start_f"] <= frame_idx < item["end_f"]:
                    if (frame.shape[1], frame.shape[0]) != size:
                        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    writer.write(frame)
                frame_idx += 1
                if frame_idx >= item["end_f"]:
                    break
            cap.release()
    finally:
        writer.release()
    print("[merge] Used OpenCV fallback (mp4v).")


def main():
    plan_items = []
    current_t = 0.0
    base_fps = None
    base_size = None

    print("=== New Trimmed Shot Timeline ===")
    for label, filename, trim_s, trim_e in SHOT_PLAN:
        path = OUT_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing clip: {path}")

        fps, total_frames, w, h = inspect_clip(path)
        if base_fps is None:
            base_fps = fps
            base_size = (w, h)

        start_f = trim_s
        end_f = total_frames - trim_e
        kept_frames = end_f - start_f
        if kept_frames <= 0:
            raise ValueError(f"Invalid trim for {label}: {total_frames} frames, trim=({trim_s}, {trim_e})")

        duration = kept_frames / fps
        start_t = current_t
        end_t = current_t + duration
        current_t = end_t

        plan_items.append({
            "label": label,
            "path": path,
            "start_f": start_f,
            "end_f": end_f,
            "kept_frames": kept_frames,
            "start_t": start_t,
            "end_t": end_t,
        })

        trim_note = f"trimmed -{trim_s}/-{trim_e}" if (trim_s or trim_e) else "full (LINEAR)"
        print(
            f"- {label:12s} | {kept_frames:3d} frames ({trim_note:16s}) | "
            f"{w}x{h} @ {fps:.2f}fps | {start_t:05.2f}s -> {end_t:05.2f}s"
        )

    print(f"\nNew total duration: {current_t:.2f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not merge_with_ffmpeg(plan_items, OUTPUT_VIDEO):
        merge_with_opencv(plan_items, OUTPUT_VIDEO, base_fps, base_size)

    print(f"[saved] {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
"""Frame-accurate SFX sync ONLY for redeyes_scan_1080p.mp4.

Fixes quiet levels & dead gaps by:
  1. Normalizing both SFX cleanly before mixing.
  2. Seamlessly looping Small sci fi glitch.wav across the ENTIRE active scan
     window (frame 0 -> frame 203, zero dead silence), cutting sharply on lock.
  3. Triggering Sci Fi interface zoom.wav on every real counter check frame
     plus a stronger final hit at SUBJECT IDENTIFIED (frame 203).

Outputs:
    outputs/scan_sfx_only.wav              (48 kHz, 24-bit Stereo WAV)
    outputs/redeyes_scan_with_sfx.mp4 (auto preview if ffmpeg is installed)

Usage:
    .venv\\Scripts\\python.exe src\\sync_scan_sfx.py
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

VIDEO_PATH = Path("outputs/redeyes_scan_1080p.mp4")
AUDIO_DIR = Path("assets/audio")
OUT_WAV = Path("outputs/scan_sfx_only.wav")
OUT_PREVIEW = Path("outputs/redeyes_scan_with_sfx.mp4")

SR = 48000
FPS = 24.0          # Exact FPS of redeyes_scan_1080p.mp4
TOTAL_FRAMES = 404  # 16.833 seconds

# Exact frames from redeyes_scan_1080p.mp4 where FACES CHECKED updates
CLONE_DONE_FRAMES = [12, 24, 66, 83, 100, 136, 148, 172]

# Exact frame where status switches to "SUBJECT IDENTIFIED" (red lock + card)
LOCK_FRAME = 203

# Target peak levels (dB) — audible, crisp, balanced
GLITCH_BED_PEAK_DB = -12.0   # Continuous glitch bed during scanning (0 -> f203)
ZOOM_CLONE_PEAK_DB = -6.0    # Crisp zoom pop on each clone check
ZOOM_LOCK_PEAK_DB = -2.5     # Strong final lock-on hit at SUBJECT IDENTIFIED


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def to_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=1).astype(np.float32)
    if x.shape[1] == 1:
        return np.repeat(x, 2, axis=1).astype(np.float32)
    return x[:, :2].astype(np.float32)


def resample_stereo(stereo: np.ndarray, src_sr: int, dst_sr: int = SR) -> np.ndarray:
    if src_sr == dst_sr:
        return stereo.astype(np.float32)
    n_out = int(round(len(stereo) * dst_sr / src_sr))
    t_in = np.linspace(0.0, 1.0, len(stereo), endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    left = np.interp(t_out, t_in, stereo[:, 0])
    right = np.interp(t_out, t_in, stereo[:, 1])
    return np.stack([left, right], axis=1).astype(np.float32)


def load_wav_trimmed(path: Path, thresh_ratio: float = 0.04, pad_ms: float = 6.0) -> np.ndarray:
    """Load WAV (supports WAVE_FORMAT_EXTENSIBLE) and strip leading/trailing silence."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    stereo = resample_stereo(to_stereo(data), sr, SR)
    mono = np.max(np.abs(stereo), axis=1)
    peak = float(np.max(mono))
    if peak < 1e-6:
        return stereo
    nz = np.where(mono > peak * thresh_ratio)[0]
    if len(nz) > 0:
        pad = int(SR * pad_ms / 1000.0)
        start = max(0, int(nz[0]) - pad)
        end = min(len(stereo), int(nz[-1]) + int(SR * 0.03))
        stereo = stereo[start:end]
    return stereo.astype(np.float32)


def normalize_peak_db(stereo: np.ndarray, target_db: float) -> np.ndarray:
    peak = float(np.max(np.abs(stereo)))
    if peak < 1e-6:
        return stereo.astype(np.float32)
    return (stereo * (db_to_lin(target_db) / peak)).astype(np.float32)


def loop_crossfade(clip: np.ndarray, target_len: int, xfade_sec: float = 0.08) -> np.ndarray:
    """Seamlessly repeat clip with short crossfade until target_len is filled."""
    if len(clip) >= target_len:
        return clip[:target_len].copy()
    xfade = min(int(round(xfade_sec * SR)), len(clip) // 4)
    out = clip.copy()
    while len(out) < target_len:
        if xfade > 0:
            fo = np.linspace(1.0, 0.0, xfade, dtype=np.float32)[:, None]
            fi = np.linspace(0.0, 1.0, xfade, dtype=np.float32)[:, None]
            overlap = out[-xfade:] * fo + clip[:xfade] * fi
            out = np.concatenate([out[:-xfade], overlap, clip[xfade:]], axis=0)
        else:
            out = np.concatenate([out, clip], axis=0)
    return out[:target_len].copy()


def place_frame(mix: np.ndarray, clip: np.ndarray, frame: float):
    start_idx = int(round((frame / FPS) * SR))
    if start_idx >= len(mix) or start_idx < 0:
        return
    end_idx = min(len(mix), start_idx + len(clip))
    mix[start_idx:end_idx] += clip[: end_idx - start_idx]


def find_audio(keyword: str) -> Path:
    matches = [p for p in sorted(AUDIO_DIR.iterdir()) if p.is_file() and keyword.lower() in p.name.lower()]
    if not matches:
        raise FileNotFoundError(f"Could not find audio matching '{keyword}' inside {AUDIO_DIR}")
    return matches[0]


def main():
    glitch_path = find_audio("glitch")
    zoom_path = find_audio("zoom")

    glitch_raw = load_wav_trimmed(glitch_path)
    zoom_raw = load_wav_trimmed(zoom_path)

    print(f"Loaded GLITCH: {glitch_path.name} (active {len(glitch_raw)/SR:.3f}s)")
    print(f"Loaded ZOOM  : {zoom_path.name} (active {len(zoom_raw)/SR:.3f}s)")

    total_sec = TOTAL_FRAMES / FPS
    total_len = int(round(total_sec * SR))
    mix = np.zeros((total_len, 2), dtype=np.float32)

    # 1. Continuous repeating glitch bed across the entire active scan (f0 -> LOCK_FRAME)
    scan_end_idx = int(round((LOCK_FRAME / FPS) * SR))
    glitch_bed = normalize_peak_db(loop_crossfade(glitch_raw, scan_end_idx), GLITCH_BED_PEAK_DB)
    # Short fade-in at f0 and razor-sharp fade-out right at lock-on
    n_in = int(0.03 * SR)
    n_out = int(0.04 * SR)
    glitch_bed[:n_in] *= np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None]
    glitch_bed[-n_out:] *= np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None]
    mix[:scan_end_idx] += glitch_bed
    print(f"  [SCAN BED] glitch looped f000 -> f{LOCK_FRAME:3d} (0.00s -> {LOCK_FRAME/FPS:.2f}s @ {GLITCH_BED_PEAK_DB:.1f} dB)")

    # 2. Crisp zoom hit on every real FACES CHECKED update
    zoom_clone = normalize_peak_db(zoom_raw[: int(0.45 * SR)], ZOOM_CLONE_PEAK_DB)
    for i, f_done in enumerate(CLONE_DONE_FRAMES, start=1):
        place_frame(mix, zoom_clone, f_done)
        print(f"  [CHECK {i:2d}] zoom @ f{f_done:3d} ({f_done/FPS:5.2f}s @ {ZOOM_CLONE_PEAK_DB:.1f} dB)")

    # 3. Strong final zoom hit on SUBJECT IDENTIFIED (frame 203)
    zoom_lock = normalize_peak_db(zoom_raw[: int(0.75 * SR)], ZOOM_LOCK_PEAK_DB)
    place_frame(mix, zoom_lock, LOCK_FRAME)
    print(f"  [LOCK-ON ] zoom @ f{LOCK_FRAME:3d} ({LOCK_FRAME/FPS:5.2f}s @ {ZOOM_LOCK_PEAK_DB:.1f} dB)")

    # Safety peak ceiling (-1.0 dB)
    peak = float(np.max(np.abs(mix)))
    if peak > db_to_lin(-1.0):
        mix *= db_to_lin(-1.0) / peak

    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT_WAV), mix, SR, subtype="PCM_24")
    final_peak_db = 20.0 * np.log10(float(np.max(np.abs(mix))) + 1e-9)
    print(f"\nSaved WAV: {OUT_WAV} ({total_sec:.2f}s | 24-bit stereo | peak {final_peak_db:.1f} dB)")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg and VIDEO_PATH.exists():
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-i", str(VIDEO_PATH),
            "-i", str(OUT_WAV),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", str(OUT_PREVIEW),
        ]
        subprocess.run(cmd, check=True)
        print(f"Saved PREVIEW: {OUT_PREVIEW}")


if __name__ == "__main__":
    main()
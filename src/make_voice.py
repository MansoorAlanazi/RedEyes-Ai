"""Generate gritty SWAT / Hound Wolf Squad walkie-talkie audio with Kokoro v1.0 (Apache 2.0).

Voice blend: am_onyx 0.78 + am_michael 0.22 (deep, gritty American SWAT commander).
FX: Authentic mechanical PTT clicks + FM squelch static tail (no synthetic Roger beep).

Outputs:
    walkie_line_01.wav        -> Shot 1 (exterior,     0-4s)
    walkie_line_02.wav        -> Shot 2 (lobby,        4-8s)
    walkie_line_03.wav        -> Shot 3 (high_sweep,   8-12s)
    walkie_line_04.wav        -> Shot 4 (side_profile, 12-16s)
    walkie_line_05_locked.wav -> Shot 5 (CV lock-on moment, after sfx_digital_lock)
    walkie_radio.wav          -> Lines 1-4 combined with radio FX
    walkie_clean.wav          -> Lines 1-4 combined without radio FX

Usage:
    .venv\\Scripts\\python.exe -m pip install -U kokoro-onnx soundfile
    .venv\\Scripts\\python.exe src\\make_voice.py
"""
import urllib.request
import wave
from pathlib import Path

import numpy as np
from kokoro_onnx import Kokoro

MODEL_DIR = Path("assets/kokoro")
OUT_DIR = Path("assets/audio")
MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

TARGET_SR = 48000
TARGET_PEAK_DB = -6.0
TARGET_PEAK = 10.0 ** (TARGET_PEAK_DB / 20.0)  # ~0.5012

# Gritty American SWAT commander blend (no destructive pitch shifting).
SWAT_VOICE = [("am_onyx", 0.78), ("am_michael", 0.22)]
VOICE_LANG = "en-us"

# Each entry: (filename, segments[(text, pause_after_sec)], speed, gap_after_line_sec, include_in_master)
SCRIPT = [
    (
        "walkie_line_01.wav",
        [("Hound Wolf command. Intel puts him inside. Cameras live.", 0.0)],
        1.05,
        0.70,
        True,
    ),
    (
        "walkie_line_02.wav",
        [("Lobby feed clear. Switching to lower vault.", 0.0)],
        1.04,
        0.75,
        True,
    ),
    (
        "walkie_line_03.wav",
        [("We have a problem. Every unit down there is a clone.", 0.0)],
        1.03,
        0.70,
        True,
    ),
    (
        "walkie_line_04.wav",
        [("Activating the scan. Find the red eyes.", 0.0)],
        1.03,
        0.0,
        True,
    ),
    (
        "walkie_line_05_locked.wav",
        [("Red eyes. Got him.", 0.0)],
        0.98,
        0.0,
        False,
    ),
]


def ensure_models() -> tuple[Path, Path]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for url, filename in ((MODEL_URL, "kokoro-v1.0.onnx"), (VOICES_URL, "voices-v1.0.bin")):
        dest = MODEL_DIR / filename
        if not dest.exists():
            print(f"Downloading {filename} (first time only)...")
            urllib.request.urlretrieve(url, dest)
            print(f"Downloaded: {dest}")
    return MODEL_DIR / "kokoro-v1.0.onnx", MODEL_DIR / "voices-v1.0.bin"


def blend_voice(kokoro: Kokoro, voice_mix: list[tuple[str, float]]) -> np.ndarray:
    total_w = sum(w for _, w in voice_mix)
    style = None
    for name, w in voice_mix:
        vec = kokoro.get_voice_style(name) * (w / total_w)
        style = vec if style is None else style + vec
    return style.astype(np.float32)


def resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return x.astype(np.float32)
    n_out = int(round(len(x) * dst_sr / src_sr))
    return np.interp(
        np.linspace(0.0, 1.0, n_out, endpoint=False),
        np.linspace(0.0, 1.0, len(x), endpoint=False),
        x,
    ).astype(np.float32)


def trim_silence(x: np.ndarray, thresh: float = 0.008, pad_sec: float = 0.03) -> np.ndarray:
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x
    pad = int(TARGET_SR * pad_sec)
    start = max(0, int(idx[0]) - pad)
    end = min(len(x), int(idx[-1]) + pad)
    return x[start:end].astype(np.float32)


def normalize_peak(x: np.ndarray, target_peak: float = TARGET_PEAK) -> np.ndarray:
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return x.astype(np.float32)
    return (x * (target_peak / peak)).astype(np.float32)


def fft_bandpass(x: np.ndarray, low_hz: float, high_hz: float, sr: int = TARGET_SR) -> np.ndarray:
    if len(x) == 0:
        return x
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    spec = np.fft.rfft(x)
    edge = 90.0
    lo = np.clip((freqs - (low_hz - edge)) / edge, 0.0, 1.0)
    hi = np.clip(((high_hz + edge) - freqs) / edge, 0.0, 1.0)
    return np.fft.irfft(spec * (lo * hi), n=len(x)).astype(np.float32)


def swat_radio_eq(x: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Rich tactical headset EQ: chest warmth, zero boxiness, razor-sharp consonants."""
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    spec = np.fft.rfft(x)

    lo = np.clip((freqs - 135.0) / 115.0, 0.0, 1.0)
    hi = np.clip((4200.0 - freqs) / 550.0, 0.0, 1.0)
    bp = lo * hi

    chest_db = 2.5 * np.exp(-0.5 * ((freqs - 260.0) / 85.0) ** 2)
    mud_db = -4.5 * np.exp(-0.5 * ((freqs - 480.0) / 150.0) ** 2)
    pres_db = 6.5 * np.exp(-0.5 * ((freqs - 2350.0) / 680.0) ** 2)
    gain = 10.0 ** ((chest_db + mud_db + pres_db) / 20.0)

    return np.fft.irfft(spec * bp * gain, n=len(x)).astype(np.float32)


def soft_compressor(
    x: np.ndarray,
    thresh_db: float = -22.0,
    ratio: float = 5.0,
    win_ms: float = 14.0,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Punchy RMS-window compressor for locked-in tactical comm energy."""
    win = max(1, int(sr * win_ms / 1000.0))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.sqrt(np.convolve(x * x, kernel, mode="same") + 1e-12)
    env_db = 20.0 * np.log10(env + 1e-9)

    over_db = np.maximum(0.0, env_db - thresh_db)
    gain_db = -over_db * (1.0 - 1.0 / ratio)
    gain = (10.0 ** (gain_db / 20.0)).astype(np.float32)
    return (x * gain).astype(np.float32)


def make_mech_click(seed: int = 7, scale: float = 0.30) -> np.ndarray:
    """Pure mechanical PTT switch click (no sine beep)."""
    dur = 0.018
    t = np.linspace(0.0, dur, int(TARGET_SR * dur), endpoint=False)
    rng = np.random.default_rng(seed)

    snap = rng.normal(0.0, 1.0, len(t)).astype(np.float32) * np.exp(-t * 360.0)
    snap = fft_bandpass(snap, 1100.0, 4700.0)
    thump = rng.normal(0.0, 1.0, len(t)).astype(np.float32) * np.exp(-t * 195.0)
    thump = fft_bandpass(thump, 240.0, 900.0) * 0.85

    click = snap + thump
    return (normalize_peak(click, TARGET_PEAK) * scale).astype(np.float32)


def make_squelch_static(
    dur: float,
    seed: int,
    scale: float = 0.28,
    tail_mode: bool = False,
) -> np.ndarray:
    """Realistic FM radio squelch static burst with subtle micro-crackle."""
    n = int(TARGET_SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    rng = np.random.default_rng(seed)

    hiss = rng.normal(0.0, 1.0, n).astype(np.float32)
    hiss = fft_bandpass(hiss, 500.0, 3850.0)

    crackle_raw = np.zeros(n, dtype=np.float32)
    n_ticks = max(5, int(dur * 85))
    idx = rng.integers(0, n, size=n_ticks)
    crackle_raw[idx] = rng.uniform(-1.0, 1.0, size=n_ticks).astype(np.float32)
    crackle = fft_bandpass(crackle_raw, 1050.0, 4400.0) * 0.50

    noise = hiss + crackle

    if tail_mode:
        attack = np.minimum(t / 0.004, 1.0)
        decay = np.clip(1.0 - (t / dur) ** 2.2, 0.0, 1.0)
        fade_end = np.minimum((dur - t) / 0.006, 1.0)
        env = attack * decay * fade_end
    else:
        attack = np.minimum(t / 0.003, 1.0)
        decay = np.exp(-t * 18.0)
        env = attack * decay

    static = noise * env.astype(np.float32)
    return (normalize_peak(static, TARGET_PEAK) * scale).astype(np.float32)


def radioize_line(dry: np.ndarray, seed: int) -> np.ndarray:
    """Process speech FIRST to -6 dB peak with gritty SWAT warmth, then add static squelch."""
    rng = np.random.default_rng(seed)

    voice = swat_radio_eq(dry)
    voice = normalize_peak(voice, 0.88)
    voice = soft_compressor(voice, thresh_db=-22.0, ratio=5.0)
    voice = np.tanh(voice * 1.95).astype(np.float32)
    voice = normalize_peak(voice, TARGET_PEAK)

    hiss = fft_bandpass(rng.normal(0.0, 0.015, len(voice)).astype(np.float32), 600.0, 3700.0)
    open_mic = np.clip(voice + hiss, -1.0, 1.0).astype(np.float32)

    pre_gap = np.zeros(int(TARGET_SR * 0.025), dtype=np.float32)
    post_gap = np.zeros(int(TARGET_SR * 0.035), dtype=np.float32)

    return np.concatenate([
        make_mech_click(seed, scale=0.30),
        make_squelch_static(dur=0.075, seed=seed + 5, scale=0.28, tail_mode=False),
        pre_gap,
        open_mic,
        post_gap,
        make_squelch_static(dur=0.135, seed=seed + 13, scale=0.31, tail_mode=True),
        make_mech_click(seed + 25, scale=0.24),
    ]).astype(np.float32)


def write_wav(path: Path, data: np.ndarray, sr: int = TARGET_SR):
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    dur = len(data) / sr
    peak_db = 20.0 * np.log10(np.max(np.abs(data)) + 1e-9)
    print(f"Saved: {path}  ({dur:.2f}s | peak {peak_db:.1f} dB)")


def main():
    model_path, voices_path = ensure_models()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kokoro = Kokoro(str(model_path), str(voices_path))

    style = blend_voice(kokoro, SWAT_VOICE)
    label = "SWAT US | " + " + ".join(f"{n}:{w:.2f}" for n, w in SWAT_VOICE)

    clean_chunks: list[np.ndarray] = []
    radio_chunks: list[np.ndarray] = []

    for idx, (filename, segments, speed, gap_after, in_master) in enumerate(SCRIPT, start=1):
        parts: list[np.ndarray] = []
        full_text = " ".join(t for t, _ in segments)
        print(f"\n[{idx}/{len(SCRIPT)}] ({label}) -> {full_text}")

        for text, pause_sec in segments:
            samples, sr = kokoro.create(text, voice=style, speed=speed, lang=VOICE_LANG)
            seg = trim_silence(resample_linear(np.asarray(samples, dtype=np.float32), sr, TARGET_SR))
            parts.append(seg)
            if pause_sec > 0.0:
                parts.append(np.zeros(int(TARGET_SR * pause_sec), dtype=np.float32))

        dry = np.concatenate(parts).astype(np.float32)
        clean_line = normalize_peak(soft_compressor(dry, thresh_db=-18.0, ratio=3.5), TARGET_PEAK)
        radio_line = radioize_line(dry, seed=100 + idx)

        write_wav(OUT_DIR / filename, radio_line)

        if in_master and len(radio_line) / TARGET_SR > 4.0:
            print(f"  [!] Warning: {filename} exceeds 4.0s cut. Consider increasing speed slightly.")

        if in_master:
            clean_chunks.append(clean_line)
            radio_chunks.append(radio_line)
            if gap_after > 0.0:
                silence = np.zeros(int(TARGET_SR * gap_after), dtype=np.float32)
                clean_chunks.append(silence)
                radio_chunks.append(silence)

    print("\nCombining master files (lines 1-4)...")
    write_wav(OUT_DIR / "walkie_clean.wav", np.concatenate(clean_chunks))
    write_wav(OUT_DIR / "walkie_radio.wav", np.concatenate(radio_chunks))


if __name__ == "__main__":
    main()
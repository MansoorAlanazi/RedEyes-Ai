"""Generate studio-grade cinematic stereo SFX for RedEyes.

Uses NumPy + SciPy (true sweeping filters) + Spotify Pedalboard (hall reverb,
chorus, delay, distortion, compression, limiter) + SoundFile (24-bit/48kHz WAV).

Install:
    .venv\\Scripts\\python.exe -m pip install -U numpy scipy soundfile pedalboard

Run:
    .venv\\Scripts\\python.exe src\\make_sfx.py

Outputs (assets/audio/, 24-bit 48 kHz Stereo WAV):
    sfx_rain_night.wav     -> Shot 1 midnight light rain bed (0-4s)
    sfx_low_whoosh.wav     -> True sweeping stereo whoosh on hard cuts
    sfx_sub_boom.wav       -> Massive dark cinematic BRAAM for clone army reveal (8s)
    sfx_tension_riser.wav  -> Escalating sweeping riser for side profile (12-16s)
    sfx_scan_tick.wav      -> Surgical optical HUD tick for clone checks (Shot 5)
    sfx_digital_lock.wav   -> AAA target lock-on hit for SUBJECT IDENTIFIED (Shot 5)
"""
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import (
    Chorus,
    Compressor,
    Delay,
    Distortion,
    HighpassFilter,
    Limiter,
    LowpassFilter,
    Pedalboard,
    Reverb,
)
from scipy import signal

OUT_DIR = Path("assets/audio")
SR = 48000


def apply_board(stereo: np.ndarray, board: Pedalboard) -> np.ndarray:
    """Apply Pedalboard effects to shape (N, 2) float32 array."""
    ch_first = np.ascontiguousarray(stereo.T, dtype=np.float32)
    out = board(ch_first, SR)
    return np.ascontiguousarray(out.T, dtype=np.float32)


def normalize_db(stereo: np.ndarray, target_db: float = -3.0) -> np.ndarray:
    peak = float(np.max(np.abs(stereo)))
    if peak < 1e-6:
        return stereo.astype(np.float32)
    target = 10.0 ** (target_db / 20.0)
    return (stereo * (target / peak)).astype(np.float32)


def fade_io(x: np.ndarray, fade_in_s: float, fade_out_s: float) -> np.ndarray:
    y = x.copy()
    n_in = min(len(y), int(fade_in_s * SR))
    n_out = min(len(y), int(fade_out_s * SR))
    if n_in > 0:
        w = np.linspace(0.0, 1.0, n_in, dtype=np.float32) ** 1.5
        y[:n_in] *= w[:, None] if y.ndim == 2 else w
    if n_out > 0:
        w = np.linspace(1.0, 0.0, n_out, dtype=np.float32) ** 1.5
        y[-n_out:] *= w[:, None] if y.ndim == 2 else w
    return y


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0.0, 1.0, n).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.maximum(freqs, 25.0) ** 0.5
    scale[0] = 0.0
    y = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    return y / (np.std(y) + 1e-6)


def bandpass(x: np.ndarray, lo_hz: float, hi_hz: float, order: int = 4) -> np.ndarray:
    sos = signal.butter(order, [lo_hz, hi_hz], btype="bandpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def lowpass_sweep(x: np.ndarray, cutoffs_hz: np.ndarray, block: int = 256) -> np.ndarray:
    """Smooth stateful lowpass sweep using chunked Butterworth SOS filtering."""
    out = np.empty_like(x, dtype=np.float32)
    n = len(x)
    zi = None
    for start in range(0, n, block):
        end = min(n, start + block)
        fc = float(np.clip(cutoffs_hz[(start + end) // 2], 45.0, SR * 0.44))
        sos = signal.butter(3, fc, btype="lowpass", fs=SR, output="sos")
        if zi is None:
            zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
        y, zi = signal.sosfilt(sos, x[start:end], zi=zi)
        out[start:end] = y.astype(np.float32)
    return out


def write_wav24(path: Path, stereo: np.ndarray):
    data = np.clip(stereo, -1.0, 1.0).astype(np.float32)
    sf.write(str(path), data, SR, subtype="PCM_24")
    dur = len(data) / SR
    peak_db = 20.0 * np.log10(float(np.max(np.abs(data))) + 1e-9)
    print(f"Saved: {path}  ({dur:.2f}s | 24-bit stereo | peak {peak_db:.1f} dB)")


def make_rain_night(dur: float = 4.6, seed: int = 11) -> np.ndarray:
    """Wide midnight exterior rain ambience with gentle breeze and distant droplets."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    bed_l = bandpass(pink_noise(n, rng), 260.0, 5200.0, order=3)
    bed_r = bandpass(pink_noise(n, rng), 260.0, 5200.0, order=3)

    bed_l *= 0.86 + 0.14 * np.sin(2.0 * np.pi * 0.21 * t)
    bed_r *= 0.86 + 0.14 * np.sin(2.0 * np.pi * 0.21 * t + 1.5)

    drops_l = np.zeros(n, dtype=np.float32)
    drops_r = np.zeros(n, dtype=np.float32)
    for idx in rng.integers(0, n - 400, size=int(dur * 32)):
        dlen = int(rng.integers(100, 280))
        dt = np.linspace(0.0, dlen / SR, dlen, endpoint=False, dtype=np.float32)
        drop = rng.normal(0.0, 1.0, dlen).astype(np.float32) * np.exp(-dt * 440.0)
        amp = float(rng.uniform(0.14, 0.42))
        if rng.random() < 0.5:
            drops_l[idx : idx + dlen] += drop * amp
        else:
            drops_r[idx : idx + dlen] += drop * amp

    drops_l = bandpass(drops_l, 1100.0, 6200.0, order=2) * 0.55
    drops_r = bandpass(drops_r, 1100.0, 6200.0, order=2) * 0.55

    stereo = np.stack([bed_l + drops_l, bed_r + drops_r], axis=1)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=180.0),
        LowpassFilter(cutoff_frequency_hz=6800.0),
        Reverb(room_size=0.45, damping=0.65, wet_level=0.22, dry_level=0.88, width=1.0),
    ])
    stereo = apply_board(stereo, board)
    stereo = fade_io(stereo, 0.25, 0.70)
    return normalize_db(stereo, target_db=-11.5)


def make_low_whoosh(dur: float = 1.15, seed: int = 23) -> np.ndarray:
    """True sweeping low-end stereo transition whoosh for hard cuts."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    peak_t = 0.42 * dur
    env = np.exp(-0.5 * ((t - peak_t) / (0.19 * dur)) ** 2).astype(np.float32)
    cutoffs = 110.0 + 1750.0 * env

    air_l = lowpass_sweep(pink_noise(n, rng), cutoffs) * env
    air_r = lowpass_sweep(pink_noise(n, rng), cutoffs * 1.06) * env

    # Weighty sub swell peaking with the whoosh
    f_sub = 38.0 + 36.0 * env
    ph_sub = 2.0 * np.pi * np.cumsum(f_sub) / SR
    sub = np.sin(ph_sub) * (env ** 1.3) * 0.62

    pan = np.clip(t / dur, 0.0, 1.0)
    gl = np.cos(pan * np.pi * 0.5) * 0.68 + 0.32
    gr = np.sin(pan * np.pi * 0.5) * 0.68 + 0.32

    stereo = np.stack([(air_l + sub) * gl, (air_r + sub) * gr], axis=1)
    board = Pedalboard([
        LowpassFilter(cutoff_frequency_hz=3200.0),
        Reverb(room_size=0.58, damping=0.55, wet_level=0.28, dry_level=0.85, width=1.0),
        Limiter(threshold_db=-2.0, release_ms=90.0),
    ])
    stereo = apply_board(stereo, board)
    stereo = fade_io(stereo, 0.03, 0.20)
    return normalize_db(stereo, target_db=-4.0)


def make_sub_boom(dur: float = 4.0, seed: int = 37) -> np.ndarray:
    """Hollywood dark BRAAM + cavernous hall reverb for Shot 3 clone army reveal."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    # 1. Pitch-dropping sub slam (98 Hz -> 30 Hz)
    f_sub = 30.0 + 68.0 * np.exp(-t * 9.0)
    ph_sub = 2.0 * np.pi * np.cumsum(f_sub) / SR
    sub = np.sin(ph_sub) * np.minimum(t / 0.006, 1.0) * np.exp(-t * 0.95)

    # 2. Detuned dark saw-brass stack (cinematic BRAAM body)
    def braam(base_f: float) -> np.ndarray:
        sig = np.zeros(n, dtype=np.float32)
        for k in range(1, 7):
            sig += (1.0 / k) * np.sin(2.0 * np.pi * (base_f * k) * t)
        return sig

    env_b = np.minimum(t / 0.032, 1.0) * np.exp(-t * 0.78)
    cutoffs_b = 140.0 + 540.0 * np.exp(-t * 1.4)
    braam_l = lowpass_sweep(braam(55.0) * env_b, cutoffs_b) * 0.48
    braam_r = lowpass_sweep(braam(55.7) * env_b, cutoffs_b) * 0.48

    # 3. Impact transient crack + low rumble
    hit_l = bandpass(rng.normal(0.0, 1.0, n).astype(np.float32), 70.0, 2200.0)
    hit_r = bandpass(rng.normal(0.0, 1.0, n).astype(np.float32), 70.0, 2200.0)
    hit_env = np.exp(-t * 18.0) * 0.65 + np.exp(-t * 1.35) * 0.16

    stereo = np.stack([
        sub * 0.95 + braam_l + hit_l * hit_env,
        sub * 0.95 + braam_r + hit_r * hit_env,
    ], axis=1)

    board = Pedalboard([
        Distortion(drive_db=7.5),
        LowpassFilter(cutoff_frequency_hz=1200.0),
        Chorus(rate_hz=0.35, depth=0.22, centre_delay_ms=14.0, feedback=0.1, mix=0.22),
        Reverb(room_size=0.92, damping=0.42, wet_level=0.46, dry_level=0.78, width=1.0),
        Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=8.0, release_ms=140.0),
        Limiter(threshold_db=-1.5, release_ms=120.0),
    ])
    stereo = apply_board(stereo, board)
    stereo = fade_io(stereo, 0.003, 0.65)
    return normalize_db(stereo, target_db=-1.5)


def make_tension_riser(dur: float = 4.3, seed: int = 53) -> np.ndarray:
    """Escalating dissonant drone + accelerating pulse + sweeping air (Shot 4: 12-16s)."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    u = t / dur
    rng = np.random.default_rng(seed)

    env = (u ** 1.75) * np.minimum(t / 0.20, 1.0)

    # Accelerating tactical heartbeat pulse (2.2 Hz -> 7.5 Hz)
    pulse_f = 2.2 + 5.3 * (u ** 2.0)
    pulse_ph = 2.0 * np.pi * np.cumsum(pulse_f) / SR
    pulse = 0.58 + 0.42 * np.sin(pulse_ph)

    # Twin rising dissonant drones
    f1 = 55.0 * (2.0 ** (1.45 * (u ** 1.45)))
    f2 = 58.6 * (2.0 ** (1.45 * (u ** 1.45)))
    ph1 = 2.0 * np.pi * np.cumsum(f1) / SR
    ph2 = 2.0 * np.pi * np.cumsum(f2) / SR

    d_cut = 180.0 + 1800.0 * (u ** 2.0)
    drone_l = lowpass_sweep(np.sin(ph1) + 0.5 * np.sin(ph1 * 2.0), d_cut) * env * pulse * 0.65
    drone_r = lowpass_sweep(np.sin(ph2) + 0.5 * np.sin(ph2 * 2.0), d_cut) * env * pulse * 0.65

    # True sweeping white/pink air hiss
    a_cut = 220.0 + 4800.0 * (u ** 2.2)
    air_l = lowpass_sweep(pink_noise(n, rng), a_cut) * (u ** 2.1) * 0.42
    air_r = lowpass_sweep(pink_noise(n, rng), a_cut * 1.04) * (u ** 2.1) * 0.42

    stereo = np.stack([drone_l + air_l, drone_r + air_r], axis=1)
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=45.0),
        Chorus(rate_hz=0.8, depth=0.30, centre_delay_ms=10.0, feedback=0.15, mix=0.28),
        Reverb(room_size=0.72, damping=0.40, wet_level=0.34, dry_level=0.82, width=1.0),
        Compressor(threshold_db=-18.0, ratio=3.5, attack_ms=10.0, release_ms=100.0),
        Limiter(threshold_db=-2.0, release_ms=80.0),
    ])
    stereo = apply_board(stereo, board)
    # Razor-sharp cutoff at end leaves a dramatic vacuum into Shot 5
    stereo = fade_io(stereo, 0.08, 0.03)
    return normalize_db(stereo, target_db=-2.5)


def make_scan_tick(dur: float = 0.20, seed: int = 71) -> np.ndarray:
    """Surgical high-tech optical telemetry tick for clone checks."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    env = np.minimum(t / 0.0018, 1.0) * np.exp(-t * 52.0)
    tone = (
        np.sin(2.0 * np.pi * 1920.0 * t) * 0.70
        + np.sin(2.0 * np.pi * 3840.0 * t) * 0.22
    ) * env

    click = bandpass(rng.normal(0.0, 1.0, n).astype(np.float32) * np.exp(-t * 340.0), 2100.0, 6500.0, order=2) * 0.34
    stereo = np.stack([tone + click * 0.88, tone * 0.90 + click * 1.12], axis=1)

    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=450.0),
        Reverb(room_size=0.22, damping=0.55, wet_level=0.18, dry_level=0.92, width=0.8),
        Limiter(threshold_db=-2.0, release_ms=50.0),
    ])
    stereo = apply_board(stereo, board)
    return normalize_db(stereo, target_db=-5.5)


def make_digital_lock(dur: float = 2.6, seed: int = 89) -> np.ndarray:
    """AAA target lock-on hit: twin optical chirp + visceral sub drop + sci-fi shimmer."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(seed)

    # 1. Twin optical confirmation chirp
    b1 = np.exp(-np.maximum(t, 0.0) * 60.0) * (t >= 0.0) * (t < 0.072)
    b2 = np.exp(-np.maximum(t - 0.078, 0.0) * 30.0) * (t >= 0.078)
    chirp = (
        np.sin(2.0 * np.pi * 1480.0 * t) * b1 * 0.75
        + np.sin(2.0 * np.pi * 2220.0 * t) * b2 * 0.90
        + np.sin(2.0 * np.pi * 4440.0 * t) * b2 * 0.24
    )

    # 2. Visceral sub drop hitting right on the lock confirmation (t=0.078s)
    td = np.maximum(t - 0.078, 0.0)
    active = (t >= 0.078).astype(np.float32)
    f_drop = 32.0 + 84.0 * np.exp(-td * 10.5)
    ph_drop = 2.0 * np.pi * np.cumsum(f_drop) / SR
    sub = np.sin(ph_drop) * active * np.minimum(td / 0.005, 1.0) * np.exp(-td * 1.55)

    # 3. Dark stereo sci-fi lock chord (D minor / fifth tension)
    env_sh = active * np.minimum(td / 0.018, 1.0) * np.exp(-td * 1.35)
    sh_l = (
        np.sin(2.0 * np.pi * 293.66 * td) * 0.50
        + np.sin(2.0 * np.pi * 440.0 * td) * 0.28
        + np.sin(2.0 * np.pi * 349.23 * td) * 0.16
    ) * env_sh * 0.36
    sh_r = (
        np.sin(2.0 * np.pi * 295.0 * td) * 0.50
        + np.sin(2.0 * np.pi * 442.4 * td) * 0.28
        + np.sin(2.0 * np.pi * 351.0 * td) * 0.16
    ) * env_sh * 0.36

    # 4. Crisp mechanical lock snap
    snap = bandpass(rng.normal(0.0, 1.0, n).astype(np.float32), 1400.0, 5400.0, order=2)
    snap *= np.exp(-td * 90.0) * active * 0.38

    stereo = np.stack([
        chirp * 0.62 + sub * 0.98 + sh_l + snap * 0.90,
        chirp * 0.62 + sub * 0.98 + sh_r + snap * 1.10,
    ], axis=1)

    board = Pedalboard([
        Delay(delay_seconds=0.14, feedback=0.22, mix=0.16),
        Reverb(room_size=0.80, damping=0.45, wet_level=0.38, dry_level=0.84, width=1.0),
        Compressor(threshold_db=-16.0, ratio=4.0, attack_ms=6.0, release_ms=110.0),
        Limiter(threshold_db=-1.5, release_ms=100.0),
    ])
    stereo = apply_board(stereo, board)
    stereo = fade_io(stereo, 0.002, 0.38)
    return normalize_db(stereo, target_db=-1.5)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets = [
        ("sfx_rain_night.wav", make_rain_night()),
        ("sfx_low_whoosh.wav", make_low_whoosh()),
        ("sfx_sub_boom.wav", make_sub_boom()),
        ("sfx_tension_riser.wav", make_tension_riser()),
        ("sfx_scan_tick.wav", make_scan_tick()),
        ("sfx_digital_lock.wav", make_digital_lock()),
    ]
    for name, audio in assets:
        write_wav24(OUT_DIR / name, audio)


if __name__ == "__main__":
    main()
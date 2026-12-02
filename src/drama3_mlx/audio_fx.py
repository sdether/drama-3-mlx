"""Small numpy-only audio effects: reverb and loudness normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf


def load_ir(path: str | Path, sample_rate: int) -> np.ndarray:
    ir, sr = sf.read(str(path), dtype="float32", always_2d=True)
    ir = ir.mean(axis=1)
    if sr != sample_rate:
        ir = np.interp(np.arange(0, len(ir), sr / sample_rate), np.arange(len(ir)), ir).astype(np.float32)
    return ir / max(float(np.sqrt(np.sum(ir**2))), 1e-9)


def _fft_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size), size)[:n]


def apply_reverb(
    audio: np.ndarray,
    sample_rate: int,
    *,
    room_size: float = 0.25,
    damping: float = 0.6,
    wet: float = 0.12,
    dry: float = 0.9,
    width: float = 1.0,
    ir: Optional[np.ndarray] = None,
    tail_seconds: float = 1.5,
    tail_floor_db: float = -60.0,
) -> np.ndarray:
    """Add room reverb. Uses Pedalboard's Freeverb, or convolution when an impulse response is given.

    The audio is padded with silence so the reverb tail isn't cut off, then trimmed at tail_floor_db.
    """
    audio = np.asarray(audio, dtype=np.float32)
    padded = np.concatenate([audio, np.zeros(int(tail_seconds * sample_rate), dtype=np.float32)])
    if ir is not None:
        out = dry * padded + wet * _fft_convolve(padded.astype(np.float64), ir.astype(np.float64))[: len(padded)]
    else:
        from pedalboard import Pedalboard, Reverb

        board = Pedalboard([Reverb(room_size=room_size, damping=damping, wet_level=wet, dry_level=dry, width=width)])
        out = board(padded.reshape(1, -1), sample_rate, reset=True)[0]
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0:
        loud = np.nonzero(np.abs(out) > peak * 10 ** (tail_floor_db / 20))[0]
        if len(loud):
            out = out[: loud[-1] + 1]
    return out.astype(np.float32)


def normalize(audio: np.ndarray, target_db: float = -20.0, peak_db: float = -1.0, sample_rate: int = 44100) -> np.ndarray:
    """Scale so the speech level (gated RMS) hits target_db dBFS, then cap peaks at peak_db dBFS."""
    audio = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak == 0:
        return audio.astype(np.float32)
    frame = max(1, int(0.05 * sample_rate))
    usable = len(audio) // frame * frame
    if usable:
        frame_rms = np.sqrt(np.mean(audio[:usable].reshape(-1, frame) ** 2, axis=1))
        active = frame_rms[frame_rms > frame_rms.max() * 10 ** (-30 / 20)]
        rms = float(np.sqrt(np.mean(active**2)))
    else:
        rms = float(np.sqrt(np.mean(audio**2)))
    gain = 10 ** (target_db / 20) / max(rms, 1e-9)
    ceiling = 10 ** (peak_db / 20)
    if peak * gain > ceiling:
        gain = ceiling / peak
    return (audio * gain).astype(np.float32)

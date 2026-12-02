#!/usr/bin/env python
"""Audition reverb/normalization settings: play a WAV through the default speaker.

    python scripts/fx_preview.py clip.wav
    python scripts/fx_preview.py clip.wav --room-size 0.35 --wet 0.2

Starts an interactive prompt. Type settings to change them and hear the result:

    room=0.4 damp=0.7 wet=0.15 dry=0.9 width=1 target=-20 peak=-1
    reverb=off | reverb=on | norm=off | norm=on
    <Enter> or w   play with effects        d   play the original
    s [path]       save the processed audio (default: <input>.fx.wav)
    p              print the settings and the matching drama3-mlx flags
    q              quit

Playback uses macOS `afplay`, so nothing extra needs installing.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import soundfile as sf

from drama3_mlx.audio_fx import apply_reverb, load_ir, normalize

ALIASES = {
    "room": "room_size", "room_size": "room_size", "room-size": "room_size",
    "damp": "damping", "damping": "damping",
    "wet": "wet", "dry": "dry", "width": "width",
    "target": "target_db", "peak": "peak_db",
}


def process(audio, sr, s, ir):
    out = audio
    if s["reverb"]:
        out = apply_reverb(out, sr, room_size=s["room_size"], damping=s["damping"], wet=s["wet"], dry=s["dry"], width=s["width"], ir=ir)
    if s["norm"]:
        out = normalize(out, target_db=s["target_db"], peak_db=s["peak_db"], sample_rate=sr)
    return out


def play(audio, sr, enabled=True):
    if not enabled:
        return
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "preview.wav"
        sf.write(str(path), audio, sr)
        try:
            subprocess.run(["afplay", str(path)], check=False)
        except KeyboardInterrupt:
            pass  # Ctrl-C stops playback, not the session


def flags(s):
    f = f"--room-size {s['room_size']} --damping {s['damping']} --wet {s['wet']} --dry {s['dry']} --width {s['width']}"
    f += f" --target-db {s['target_db']} --peak-db {s['peak_db']}"
    if not s["reverb"]:
        f += " --no-reverb"
    if not s["norm"]:
        f += " --no-normalize"
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--room-size", type=float, default=0.25)
    ap.add_argument("--damping", type=float, default=0.6)
    ap.add_argument("--wet", type=float, default=0.12)
    ap.add_argument("--dry", type=float, default=0.9)
    ap.add_argument("--width", type=float, default=1.0)
    ap.add_argument("--target-db", type=float, default=-20.0)
    ap.add_argument("--peak-db", type=float, default=-1.0)
    ap.add_argument("--ir", help="Impulse response WAV (convolution instead of the built-in reverb)")
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--no-play", action="store_true", help="Process only (for testing); skip audio output")
    args = ap.parse_args()

    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    ir = load_ir(args.ir, sr) if args.ir else None
    s = {
        "room_size": args.room_size, "damping": args.damping, "wet": args.wet, "dry": args.dry,
        "width": args.width, "target_db": args.target_db, "peak_db": args.peak_db,
        "reverb": not args.no_reverb, "norm": not args.no_normalize,
    }
    audible = not args.no_play
    print("Commands: key=value to change, Enter=play, d=original, s=save, p=print, q=quit")
    print(flags(s))

    while True:
        try:
            line = input("fx> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        cmd = line.lower()
        if cmd in ("q", "quit", "exit"):
            break
        if cmd == "d":
            play(audio, sr, audible)
            continue
        if cmd == "p":
            print(flags(s))
            continue
        if cmd.startswith("s"):
            parts = shlex.split(line)
            dest = parts[1] if len(parts) > 1 else str(Path(args.input).with_suffix(".fx.wav"))
            sf.write(dest, process(audio, sr, s, ir), sr)
            print(f"saved {dest}")
            continue
        if cmd not in ("", "w"):
            try:
                for token in line.split():
                    key, _, value = token.partition("=")
                    key = key.lower()
                    if key in ("reverb", "norm"):
                        if value.lower() not in ("on", "off"):
                            raise ValueError(f"{key} must be on or off")
                        s[key] = value.lower() == "on"
                    elif key in ALIASES:
                        s[ALIASES[key]] = float(value)
                    else:
                        raise ValueError(f"unknown setting {key!r}")
            except ValueError as e:
                print(f"error: {e}")
                continue
        out = process(audio, sr, s, ir)
        print(f"{flags(s)}   ({len(out) / sr:.2f}s)")
        play(out, sr, audible)


if __name__ == "__main__":
    main()

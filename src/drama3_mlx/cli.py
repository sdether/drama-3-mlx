from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf

from drama3_mlx.model import Drama3Model


def cmd_tts(args: argparse.Namespace) -> None:
    print(f"Loading Drama 3 MLX model from {args.model}...")
    model = Drama3Model.from_pretrained(args.model, force=args.force)

    text = args.text
    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")

    system_prompt = args.system_prompt
    if args.system_prompt_file:
        system_prompt = Path(args.system_prompt_file).read_text(encoding="utf-8")

    ref_text = args.ref_text
    if args.ref_text_file:
        ref_text = Path(args.ref_text_file).read_text(encoding="utf-8").strip()

    print(f"Synthesizing text: {text[:60]}...")
    started = time.perf_counter()
    audio = model.tts(
        text,
        ref_audio=args.ref_audio,
        ref_text=ref_text,
        system_prompt=system_prompt,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    duration = len(audio) / model.config.codec_sample_rate
    elapsed = time.perf_counter() - started
    rtf = elapsed / max(duration, 0.001)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, model.config.codec_sample_rate)
    print(f"Saved audio to {out_path} ({duration:.2f}s, elapsed: {elapsed:.2f}s, RTF: {rtf:.3f})")
    print(json.dumps({"task": "tts", "elapsed_s": round(elapsed, 4), "duration_s": round(duration, 4), "real_time_factor": round(rtf, 4)}))


def reverb_params(args: argparse.Namespace) -> dict:
    return {"room_size": args.room_size, "damping": args.damping, "wet": args.wet, "dry": args.dry, "width": args.width}


def add_fx_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-reverb", action="store_true")
    p.add_argument("--room-size", type=float, default=0.25, help="Reverb room size 0-1 (bigger = longer decay)")
    p.add_argument("--damping", type=float, default=0.6, help="High-frequency damping 0-1 (higher = darker, more natural)")
    p.add_argument("--wet", type=float, default=0.12, help="Reverb level 0-1")
    p.add_argument("--dry", type=float, default=0.9, help="Direct signal level 0-1")
    p.add_argument("--width", type=float, default=1.0, help="Stereo width 0-1 (output is mono-in, so mainly affects the tail)")
    p.add_argument("--ir", help="Impulse response WAV; uses convolution instead of the built-in reverb")
    p.add_argument("--no-normalize", action="store_true")
    p.add_argument("--target-db", type=float, default=-20.0, help="Target speech RMS in dBFS")
    p.add_argument("--peak-db", type=float, default=-1.0, help="Peak ceiling in dBFS")


def cmd_fx(args: argparse.Namespace) -> None:
    from drama3_mlx.audio_fx import apply_reverb, load_ir, normalize

    audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if not args.no_reverb:
        ir = load_ir(args.ir, sr) if args.ir else None
        audio = apply_reverb(audio, sr, ir=ir, **reverb_params(args))
    if not args.no_normalize:
        audio = normalize(audio, target_db=args.target_db, peak_db=args.peak_db, sample_rate=sr)
    sf.write(args.output, audio, sr)
    print(f"Wrote {args.output} ({len(audio) / sr:.2f}s)")


def cmd_dialog(args: argparse.Namespace) -> None:
    from drama3_mlx.dialog import parse_script, run_dialog

    try:
        parse_script(args.script)  # validate the script and its reference files before loading the model
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"Loading Drama 3 MLX model from {args.model}...")
    model = Drama3Model.from_pretrained(args.model, force=args.force)
    output_dir = args.output_dir or Path("outputs") / Path(args.script).stem
    files = run_dialog(
        model,
        args.script,
        output_dir,
        reverb=not args.no_reverb,
        reverb_params=reverb_params(args),
        ir_path=args.ir,
        do_normalize=not args.no_normalize,
        target_db=args.target_db,
        peak_db=args.peak_db,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )
    print(f"Wrote {len(files)} clips to {output_dir}")


def cmd_convert(args: argparse.Namespace) -> None:
    from drama3_mlx.convert import convert_drama3_model
    convert_drama3_model(args.checkpoint, args.output, dtype=args.dtype)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from drama3_mlx.server import app, set_server_model

    print(f"Loading Drama 3 model for server from {args.model}...")
    model = Drama3Model.from_pretrained(args.model, force=args.force)
    set_server_model(model)

    print(f"Starting Drama 3 MLX server on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="drama3-mlx", description="Fish Audio Drama 3 pure MLX runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. tts / synthesize
    tts_parser = subparsers.add_parser("tts", help="Synthesize speech from text")
    tts_parser.add_argument("--model", "-m", default="models/drama-3-mlx", help="Path to MLX model directory")
    tts_parser.add_argument("--text", "-t", help="Text to synthesize")
    tts_parser.add_argument("--file", "-f", help="Text file to synthesize")
    tts_parser.add_argument("--ref-audio", "-r", help="Reference audio for voice cloning")
    tts_parser.add_argument("--ref-text", help="Exact transcript of the reference audio")
    tts_parser.add_argument("--ref-text-file", help="Read the reference transcript from a file (instead of --ref-text)")
    tts_parser.add_argument("--system-prompt", help="Replace the system instruction, e.g. a scene/character description (experimental)")
    tts_parser.add_argument("--system-prompt-file", help="Read the system instruction from a file (experimental)")
    tts_parser.add_argument("--output", "-o", default="outputs/output.wav", help="Output WAV path")
    tts_parser.add_argument("--temperature", type=float, default=1.0)
    tts_parser.add_argument("--top-k", type=int, default=30)
    tts_parser.add_argument("--top-p", type=float, default=0.95)
    tts_parser.add_argument("--force", action="store_true", help="Skip the free-memory preflight check")
    tts_parser.set_defaults(func=cmd_tts)

    # 2. convert
    conv_parser = subparsers.add_parser("convert", help="Convert HuggingFace Drama 3 weights to MLX")
    conv_parser.add_argument("--checkpoint", "-c", required=True, help="Input directory containing safetensors & codec.pth")
    conv_parser.add_argument("--output", "-o", required=True, help="Output directory for MLX model")
    conv_parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    conv_parser.set_defaults(func=cmd_convert)

    # 2b. dialog
    d = subparsers.add_parser("dialog", help="Render a dialog script to per-line clips with reverb and normalization")
    d.add_argument("script", help="Dialog script (character header, '---', then 'Name: line' rows)")
    d.add_argument("--model", "-m", default="models/drama-3-mlx", help="Path to MLX model directory")
    d.add_argument("--output-dir", "-o", help="Output directory (default: outputs/<script name>)")
    add_fx_args(d)
    d.add_argument("--temperature", type=float, default=1.0)
    d.add_argument("--top-k", type=int, default=30)
    d.add_argument("--top-p", type=float, default=0.95)
    d.add_argument("--force", action="store_true", help="Skip the free-memory preflight check")
    d.set_defaults(func=cmd_dialog)

    # 2c. fx: apply reverb/normalization to an existing clip, for tuning settings by ear
    fx = subparsers.add_parser("fx", help="Apply reverb and normalization to an existing audio file")
    fx.add_argument("input")
    fx.add_argument("output")
    add_fx_args(fx)
    fx.set_defaults(func=cmd_fx)

    # 3. serve
    serve_parser = subparsers.add_parser("serve", help="Start OpenAI/Fish Audio compatible HTTP server")
    serve_parser.add_argument("--model", "-m", default="models/drama-3-mlx", help="Path to MLX model directory")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--force", action="store_true", help="Skip the free-memory preflight check")
    serve_parser.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

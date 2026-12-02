"""Script-driven dialog pipeline: one clip per line, with reverb and normalization.

Script format (header = INI sections, then a line containing only ---, then dialog):

    [bob]
    ref_audio = voices/bob.wav
    ref_text = voices/bob.txt

    [mary]
    ref_audio = voices/mary.wav
    ref_text = voices/mary.txt

    ---
    Bob: Where were you last night?
    Mary: [laughing] right
    # comments and blank lines are ignored; a line without a known "Name:" continues the previous line.

Paths are relative to the script file. Omit ref_audio/ref_text to use the default voice.
"""
from __future__ import annotations

import configparser
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import soundfile as sf

from drama3_mlx.audio_fx import apply_reverb, load_ir, normalize

# Things that are directions rather than spoken words: [emotion], <whisper> / </whisper>, <|speaker:0|>
_DIRECTION_RE = re.compile(r"\[[^\]]*\]|</?[A-Za-z_]+>|<\|[^|]*\|>")
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")


@dataclass
class Character:
    key: str
    ref_audio: Optional[Path] = None
    ref_text: Optional[str] = None


@dataclass
class DialogLine:
    number: int
    speaker: str
    text: str
    digest: str = ""


def slug_words(text: str, max_words: int = 5) -> str:
    """First spoken words of a line (direction tags removed), lowercase, hyphen-joined."""
    words = _WORD_RE.findall(_DIRECTION_RE.sub(" ", text))
    return "-".join(w.lower().replace("'", "").replace("’", "") for w in words[:max_words])


def clip_name(line: DialogLine, width: int) -> str:
    parts = [f"{line.number:0{width}d}", slug_words(line.speaker, 3) or "speaker", slug_words(line.text) or "line"]
    return "-".join(parts + [line.digest]) + ".wav"


_CLIP_RE = re.compile(r"^\d+-.+-([0-9a-f]{6})\.wav$")


def line_digest(speaker: str, text: str) -> str:
    """6-char hash of the whole 'speaker: text' line."""
    return hashlib.sha1(f"{speaker}: {text}".encode("utf-8")).hexdigest()[:6]


class DuplicateLineError(ValueError):
    pass


def parse_script(path: str | Path) -> Tuple[dict, List[DialogLine]]:
    path = Path(path).expanduser()
    raw = path.read_text(encoding="utf-8").splitlines()
    try:
        divider = next(i for i, l in enumerate(raw) if l.strip() == "---")
    except StopIteration:
        raise ValueError(f"{path}: missing '---' line separating the character header from the dialog")

    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str.lower
    cp.read_string("\n".join(raw[:divider]))

    base = path.parent
    characters = {}
    for section in cp.sections():
        sec = cp[section]
        audio, text_file = sec.get("ref_audio"), sec.get("ref_text")
        if bool(audio) != bool(text_file):
            raise ValueError(f"[{section}]: ref_audio and ref_text must be given together")
        char = Character(key=section.strip().lower())
        if audio:
            char.ref_audio = (base / audio).expanduser()
            ref_text_path = (base / text_file).expanduser()
            for p in (char.ref_audio, ref_text_path):
                if not p.is_file():
                    raise FileNotFoundError(f"[{section}]: file not found: {p}")
            char.ref_text = ref_text_path.read_text(encoding="utf-8").strip()
        characters[char.key] = char
    if not characters:
        raise ValueError(f"{path}: no characters defined above the '---' line")

    name_re = re.compile(r"^\s*([^:\[\]<>]+?)\s*:\s*(.*)$")
    entries: List[list] = []  # [speaker, text, source line number]
    for offset, line in enumerate(raw[divider + 1 :], start=divider + 2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = name_re.match(line)
        if m and m.group(1).lower() in characters:
            entries.append([m.group(1).lower(), m.group(2).strip(), offset])
        elif entries:
            entries[-1][1] = (entries[-1][1] + " " + line.strip()).strip()
        else:
            raise ValueError(f"{path}:{offset}: expected 'Name: text' with a defined character, got: {line!r}")

    entries = [e for e in entries if e[1]]
    first_seen: dict = {}
    dupes = []
    for speaker, text, src in entries:
        if (speaker, text) in first_seen:
            dupes.append(f"  line {src} repeats line {first_seen[(speaker, text)]}: {speaker}: {text}")
        else:
            first_seen[(speaker, text)] = src
    if dupes:
        raise DuplicateLineError(
            f"{path}: identical dialog lines found (the directions should differ between takes):\n" + "\n".join(dupes)
        )
    lines = [DialogLine(i, speaker, text, line_digest(speaker, text)) for i, (speaker, text, _) in enumerate(entries, 1)]
    return characters, lines


def run_dialog(
    model,
    script: str | Path,
    output_dir: str | Path,
    *,
    reverb: bool = True,
    reverb_params: Optional[dict] = None,
    ir_path: Optional[str | Path] = None,
    do_normalize: bool = True,
    target_db: float = -20.0,
    peak_db: float = -1.0,
    temperature: float = 1.0,
    top_k: int = 30,
    top_p: float = 0.95,
    log: Callable[[str], None] = print,
) -> List[Path]:
    characters, lines = parse_script(script)
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    sr = model.config.codec_sample_rate
    width = max(2, len(str(len(lines))))
    ir = load_ir(ir_path, sr) if (reverb and ir_path) else None

    # Sync the output directory with the script by line hash. The number prefix is only
    # for sort order, so unchanged clips are renamed when their position moves.
    existing = {}
    for f in sorted(out_dir.iterdir()):
        m = _CLIP_RE.match(f.name)
        if m:
            existing.setdefault(m.group(1), []).append(f)
    wanted = {line.digest for line in lines}
    for digest, files in existing.items():
        for i, f in enumerate(files):
            if digest not in wanted or i > 0:
                f.unlink()
                log(f"removed: {f.name}")
    kept = {d: fs[0] for d, fs in existing.items() if d in wanted}

    written = []
    for line in lines:
        out_path = out_dir / clip_name(line, width)
        old = kept.get(line.digest)
        if old is not None:
            if old.name != out_path.name:
                old.rename(out_path)
                log(f"renamed: {old.name} -> {out_path.name}")
            written.append(out_path)
            continue
        char = characters[line.speaker]
        started = time.perf_counter()
        audio = model.tts(
            line.text,
            ref_audio=char.ref_audio,
            ref_text=char.ref_text,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
        if reverb:
            audio = apply_reverb(audio, sr, ir=ir, **(reverb_params or {}))
        if do_normalize:
            audio = normalize(audio, target_db=target_db, peak_db=peak_db, sample_rate=sr)
        sf.write(str(out_path), audio, sr)
        written.append(out_path)
        log(f"[{line.number}/{len(lines)}] {out_path.name} ({len(audio) / sr:.1f}s, {time.perf_counter() - started:.0f}s)")
    return written

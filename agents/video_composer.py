"""Audio-First Video Composer: Burns Synchronized Viral Pop Subtitles & Muxes Cinematic Audio."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def _format_ass_time(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h}:{m:02d}:{s:05.2f}"


def _wrap_caption_text(txt: str, max_line_chars: int = 16) -> str:
    words = txt.split()
    if len(txt) <= max_line_chars or len(words) <= 1:
        return txt
    mid = max(1, len(words) // 2)
    return " ".join(words[:mid]) + r"\N" + " ".join(words[mid:])


def _write_viral_ass_subtitles(chunks: list[dict[str, Any]], ass_path: Path) -> Path:
    """Crisp centered 2-3 word pop-in subtitles with smart wrapping (never clips at edges)."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Horror,DejaVu Sans,64,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,90,90,410,1
Style: Comedy,DejaVu Sans,70,&H0000E5FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,2,2,90,90,410,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for ch in chunks:
        style = "Horror" if ch.get("phase") == "horror" else "Comedy"
        txt = _wrap_caption_text(ch["text"].replace("{", "").replace("}", "").upper())
        st = _format_ass_time(ch["start"])
        en = _format_ass_time(ch["end"])
        lines.append(
            f"Dialogue: 0,{st},{en},{style},,0,0,0,,"
            f"{{\\fscx108\\fscy108\\t(0,85,\\fscx100\\fscy100)}}{txt}\n"
        )
    ass_path.write_text("".join(lines), encoding="utf-8")
    return ass_path


def compose_final_short(
    raw_video: Path,
    alignment: dict[str, Any],
    mixed_audio: Path,
    out_mp4: Path,
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Burn synchronized 2-3 word pop subtitles onto the 30fps animated video and mux mixed audio."""
    ass_path = work_dir / "captions.ass"
    _write_viral_ass_subtitles(alignment["caption_chunks"], ass_path)

    ass_escaped = ass_path.resolve().as_posix().replace(":", r"\:")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            ffmpeg_bin, "-y",
            "-i", str(raw_video),
            "-i", str(mixed_audio),
            "-vf", f"ass='{ass_escaped}'",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "19",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    return out_mp4

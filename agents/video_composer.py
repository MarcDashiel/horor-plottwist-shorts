"""Audio-First Video Composer: Locks Animated Clips to VO Timestamps + Viral Pop Subtitles."""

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


def _write_viral_ass_subtitles(chunks: list[dict[str, Any]], ass_path: Path) -> Path:
    """Create crisp centered 2-3 word pop-in subtitles (horror white/red -> comedy bright yellow)."""
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Horror,DejaVu Sans,78,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,6,2,2,80,80,440,1
Style: Comedy,DejaVu Sans,84,&H0000E5FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,7,2,2,80,80,440,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for ch in chunks:
        style = "Horror" if ch.get("phase") == "horror" else "Comedy"
        txt = ch["text"].replace("{", "").replace("}", "").upper()
        st = _format_ass_time(ch["start"])
        en = _format_ass_time(ch["end"])
        lines.append(f"Dialogue: 0,{st},{en},{style},,0,0,0,,{{\\fscx108\\fscy108\\t(0,90,\\fscx100\\fscy100)}}{txt}\n")
    ass_path.write_text("".join(lines), encoding="utf-8")
    return ass_path


def compose_final_short(
    storyboard: dict[str, Any],
    alignment: dict[str, Any],
    mixed_audio: Path,
    out_mp4: Path,
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Trim/conform every animated shot to exact VO timestamps, concat, burn subtitles, mux audio."""
    norm_dir = work_dir / "norm_clips"
    norm_dir.mkdir(parents=True, exist_ok=True)

    concat_list = norm_dir / "concat.txt"
    entries: list[str] = []

    for idx, shot in enumerate(storyboard["shots"], start=1):
        src = Path(shot["clip_path"])
        dur = max(1.2, float(shot.get("duration_sec", 3.5)))
        norm_clip = norm_dir / f"norm_{idx:02d}.mp4"

        # Subtle horror cool vignette vs bright comedy pop
        grade = (
            "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            "eq=contrast=1.06:saturation=0.90:brightness=-0.03,vignette=PI/5"
            if shot["phase"] == "horror"
            else "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            "eq=contrast=1.08:saturation=1.18:brightness=0.04"
        )
        cmd = [
            ffmpeg_bin,
            "-y",
            "-stream_loop", "-1",
            "-i", str(src),
            "-t", f"{dur:.3f}",
            "-vf", grade,
            "-r", "30",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "fast",
            "-crf", "20",
            "-an",
            str(norm_clip),
        ]
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        entries.append(f"file '{norm_clip.resolve().as_posix()}'\n")

    concat_list.write_text("".join(entries), encoding="utf-8")
    raw_video = work_dir / "stitched_raw.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-y",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            str(raw_video),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    ass_path = work_dir / "captions.ass"
    _write_viral_ass_subtitles(alignment["caption_chunks"], ass_path)

    # Escape path for FFmpeg subtitles filter on Windows/Linux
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

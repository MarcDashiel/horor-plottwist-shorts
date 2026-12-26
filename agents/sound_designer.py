"""2-Phase Horror-to-Comedy Soundscape & SFX Designer (Auto-Ducked Behind VO)."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _write_pcm16(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _synth_horror_comedy_bed(total_dur: float, twist_ts: float, sr: int = 44100) -> np.ndarray:
    """Synthesize eerie horror drone + rising heartbeat -> 0.25s silence -> playful comedy groove."""
    n = int((total_dur + 1.0) * sr)
    t = np.linspace(0, total_dur + 1.0, n, endpoint=False)
    bed = np.zeros(n, dtype=np.float32)

    # Phase 1: Horror dark ambient drone + subtle dissonant overtone + heartbeat
    h_end = max(1, int((twist_ts - 0.25) * sr))
    th = t[:h_end]
    drone = (
        0.22 * np.sin(2 * np.pi * 55.0 * th)
        + 0.14 * np.sin(2 * np.pi * 58.3 * th)
        + 0.06 * np.sin(2 * np.pi * 110.5 * th + np.sin(2 * np.pi * 0.4 * th))
    )
    # Escalating heartbeat in the last 40% of horror phase
    hb_start = int(h_end * 0.55)
    hb = np.zeros_like(th)
    pos = hb_start
    bpm = 65.0
    while pos < h_end - int(0.2 * sr):
        progress = (pos - hb_start) / max(1, h_end - hb_start)
        bpm = 65.0 + 55.0 * progress
        pulse_len = int(0.12 * sr)
        pt = np.linspace(0, 0.12, pulse_len, endpoint=False)
        thump = np.sin(2 * np.pi * 48.0 * pt) * np.exp(-pt * 28.0) * (0.28 + 0.22 * progress)
        hb[pos : pos + pulse_len] += thump
        pos += int((60.0 / bpm) * sr)

    bed[:h_end] = (drone + hb) * np.minimum(1.0, th / 1.5)

    # Vinyl scratch / abrupt sting right at twist_ts - 0.25
    scratch_len = int(0.18 * sr)
    sc_start = max(0, h_end - scratch_len)
    st = np.linspace(0, 0.18, scratch_len, endpoint=False)
    freq = np.linspace(900.0, 220.0, scratch_len)
    bed[sc_start : sc_start + scratch_len] += 0.35 * np.sin(2 * np.pi * freq * st) * np.exp(-st * 12.0)

    # Phase 2: Sudden playful comedic pizzicato/ukulele bounce right at twist_ts
    c_start = min(n - 1, int(twist_ts * sr))
    tc = t[c_start:] - twist_ts
    notes = [523.25, 659.25, 783.99, 659.25, 587.33, 783.99, 1046.5]
    comedy = np.zeros_like(tc)
    beat_sec = 0.26
    for i in range(int(len(tc) / (beat_sec * sr)) + 1):
        b0 = int(i * beat_sec * sr)
        b1 = min(len(tc), b0 + int(0.22 * sr))
        if b0 >= len(tc):
            break
        nt = np.linspace(0, (b1 - b0) / sr, b1 - b0, endpoint=False)
        f0 = notes[i % len(notes)]
        comedy[b0:b1] += 0.24 * np.sin(2 * np.pi * f0 * nt) * np.exp(-nt * 14.0)
    bed[c_start:] = comedy
    return bed


def build_mixed_audio(
    vo_meta: dict[str, Any],
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Mix voiceover + 2-phase horror/comedy bed with sidechain auto-ducking and -14 LUFS."""
    audio_dir = work_dir / "audio"
    bed_wav = audio_dir / "bgm_bed.wav"
    mixed_wav = audio_dir / "final_mix.wav"

    bed = _synth_horror_comedy_bed(
        total_dur=float(vo_meta["total_duration"]),
        twist_ts=float(vo_meta["twist_timestamp"]),
    )
    _write_pcm16(bed_wav, bed)

    # FFmpeg sidechaincompress ducks BGM automatically whenever the narrator speaks
    filter_complex = (
        "[1:a]volume=0.30[bgm];"
        "[0:a]asplit=2[vo_main][vo_sc];"
        "[bgm][vo_sc]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=250[ducked];"
        "[vo_main][ducked]amix=inputs=2:duration=first:dropout_transition=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=9[out]"
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", vo_meta["vo_full_path"],
        "-i", str(bed_wav),
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-ar", "44100",
        "-ac", "2",
        str(mixed_wav),
    ]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    return mixed_wav

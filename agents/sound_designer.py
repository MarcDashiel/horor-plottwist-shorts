"""Cinematic 2-Phase Horror-to-Comedy Soundscape & Shot-Synced SFX Designer."""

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


def _add_seg(buf: np.ndarray, start_sec: float, seg: np.ndarray, sr: int) -> None:
    i0 = max(0, int(start_sec * sr))
    i1 = min(len(buf), i0 + len(seg))
    if i1 > i0:
        buf[i0:i1] += seg[: i1 - i0]


def _sfx_knock_3x(sr: int) -> np.ndarray:
    """Realistic resonant hollow glass/wood 3x slow creepy knock."""
    out = np.zeros(int(1.6 * sr), dtype=np.float32)
    for k in range(3):
        t0 = k * 0.46
        n = int(0.14 * sr)
        t = np.linspace(0, 0.14, n, endpoint=False)
        sig = (
            0.55 * np.sin(2 * np.pi * 240.0 * t) * np.exp(-t * 36.0)
            + 0.35 * np.sin(2 * np.pi * 620.0 * t) * np.exp(-t * 55.0)
        )
        _add_seg(out, t0, sig.astype(np.float32), sr)
    return out


def _sfx_thunder(sr: int) -> np.ndarray:
    rng = np.random.default_rng(42)
    n = int(2.2 * sr)
    t = np.linspace(0, 2.2, n, endpoint=False)
    noise = rng.normal(0, 1.0, n).astype(np.float32)
    # Low-pass smooth for heavy thunder rumble
    kernel = np.ones(45, dtype=np.float32) / 45.0
    rumble = np.convolve(noise, kernel, mode="same")
    env = np.exp(-t * 1.6) * (0.4 + 0.6 * np.exp(-t * 14.0))
    return (rumble * env * 1.4).astype(np.float32)


def _sfx_door_creak(sr: int) -> np.ndarray:
    n = int(1.1 * sr)
    t = np.linspace(0, 1.1, n, endpoint=False)
    freq = 320.0 + 180.0 * np.sin(2 * np.pi * 2.5 * t) + 140.0 * t
    sig = 0.25 * np.sin(2 * np.pi * freq * t) * np.sin(np.pi * t / 1.1)
    return sig.astype(np.float32)


def _sfx_cat_meow(sr: int) -> np.ndarray:
    n = int(0.65 * sr)
    t = np.linspace(0, 0.65, n, endpoint=False)
    freq = 640.0 + 260.0 * np.sin(np.pi * t / 0.65) - 180.0 * (t / 0.65)
    sig = (
        0.35 * np.sin(2 * np.pi * freq * t)
        + 0.16 * np.sin(4 * np.pi * freq * t)
    ) * np.sin(np.pi * t / 0.65)
    return sig.astype(np.float32)


def _sfx_boing(sr: int) -> np.ndarray:
    n = int(0.55 * sr)
    t = np.linspace(0, 0.55, n, endpoint=False)
    freq = 210.0 + 190.0 * (t / 0.55) + 45.0 * np.sin(2 * np.pi * 16.0 * t)
    return (0.45 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 4.5)).astype(np.float32)


def _synth_horror_comedy_bed(
    storyboard: dict[str, Any],
    total_dur: float,
    twist_ts: float,
    sr: int = 44100,
) -> np.ndarray:
    """Layer dark atmospheric rain + eerie tension drone + heartbeat + shot SFX -> silence -> comedy."""
    n = int((total_dur + 1.2) * sr)
    t = np.linspace(0, total_dur + 1.2, n, endpoint=False)
    bed = np.zeros(n, dtype=np.float32)

    h_end = max(1, int((twist_ts - 0.30) * sr))
    th = t[:h_end]

    # 1. Atmospheric rain/night wind bed (gentle filtered noise)
    rng = np.random.default_rng(7)
    rain_raw = rng.normal(0, 1.0, h_end).astype(np.float32)
    rain = np.convolve(rain_raw, np.ones(14, dtype=np.float32) / 14.0, mode="same") * 0.12

    # 2. Dark cinematic horror sub-bass + eerie dissonant string pad
    tension = np.linspace(0.45, 1.0, h_end, dtype=np.float32)
    drone = (
        0.24 * np.sin(2 * np.pi * 52.0 * th)
        + 0.15 * np.sin(2 * np.pi * 55.2 * th)
        + 0.08 * np.sin(2 * np.pi * 156.0 * th + 0.6 * np.sin(2 * np.pi * 0.35 * th))
    ) * tension

    # 3. Escalating double-thump heartbeat in second half of horror build-up
    hb_start = int(h_end * 0.42)
    hb = np.zeros_like(th)
    pos = hb_start
    while pos < h_end - int(0.35 * sr):
        prog = (pos - hb_start) / max(1, h_end - hb_start)
        bpm = 62.0 + 68.0 * prog
        for sub_off, amp in [(0.0, 0.38), (0.16, 0.24)]:
            p0 = pos + int(sub_off * sr)
            plen = int(0.11 * sr)
            if p0 + plen < h_end:
                pt = np.linspace(0, 0.11, plen, endpoint=False)
                hb[p0 : p0 + plen] += np.sin(2 * np.pi * 46.0 * pt) * np.exp(-pt * 30.0) * (amp * (0.65 + 0.5 * prog))
        pos += int((60.0 / bpm) * sr)

    bed[:h_end] = (rain + drone + hb) * np.minimum(1.0, th / 1.2)

    # 4. Crisp vinyl scratch right before the 0.30s comedic silence!
    sc_len = int(0.20 * sr)
    sc_start = max(0, h_end - sc_len)
    st = np.linspace(0, 0.20, sc_len, endpoint=False)
    sfreq = np.linspace(1050.0, 190.0, sc_len)
    bed[sc_start : sc_start + sc_len] += 0.42 * np.sin(2 * np.pi * sfreq * st) * np.exp(-st * 11.0)

    # 5. Playful deadpan comedic pizzicato/ukulele bounce right at twist_ts
    c_start = min(n - 1, int(twist_ts * sr))
    tc = t[c_start:] - twist_ts
    notes = [523.25, 659.25, 783.99, 659.25, 587.33, 783.99, 1046.5, 880.0]
    comedy = np.zeros_like(tc)
    beat_sec = 0.28
    for i in range(int(len(tc) / (beat_sec * sr)) + 1):
        b0 = int(i * beat_sec * sr)
        b1 = min(len(tc), b0 + int(0.22 * sr))
        if b0 >= len(tc):
            break
        nt = np.linspace(0, (b1 - b0) / sr, b1 - b0, endpoint=False)
        f0 = notes[i % len(notes)]
        comedy[b0:b1] += 0.26 * np.sin(2 * np.pi * f0 * nt) * np.exp(-nt * 13.0)
    bed[c_start:] = comedy

    # 6. Shot-synced SFX cues!
    for shot in storyboard.get("shots", []):
        cue = str(shot.get("sfx_cue", "none")).lower()
        s_t = float(shot.get("start_sec", 0.0))
        if cue == "knock_3x":
            _add_seg(bed, s_t + 0.15, _sfx_knock_3x(sr), sr)
        elif cue == "thunder_crack":
            _add_seg(bed, s_t + 0.1, _sfx_thunder(sr), sr)
        elif cue == "door_creak":
            _add_seg(bed, s_t + 0.1, _sfx_door_creak(sr), sr)
        elif cue == "cat_meow":
            _add_seg(bed, s_t + 0.2, _sfx_cat_meow(sr), sr)
        elif cue in ("comedic_boing", "bruh_boom"):
            _add_seg(bed, s_t + 0.05, _sfx_boing(sr), sr)

    return bed


def build_mixed_audio(
    storyboard: dict[str, Any],
    vo_meta: dict[str, Any],
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Mix voiceover + cinematic 2-phase horror/comedy bed with sidechain auto-ducking (-14 LUFS)."""
    audio_dir = work_dir / "audio"
    bed_wav = audio_dir / "bgm_bed.wav"
    mixed_wav = audio_dir / "final_mix.wav"

    bed = _synth_horror_comedy_bed(
        storyboard=storyboard,
        total_dur=float(vo_meta["total_duration"]),
        twist_ts=float(vo_meta["twist_timestamp"]),
    )
    _write_pcm16(bed_wav, bed)

    filter_complex = (
        "[1:a]volume=0.38[bgm];"
        "[0:a]asplit=2[vo_main][vo_sc];"
        "[bgm][vo_sc]sidechaincompress=threshold=0.03:ratio=5:attack=20:release=260[ducked];"
        "[vo_main][ducked]amix=inputs=2:duration=first:dropout_transition=0,"
        "loudnorm=I=-14:TP=-1.5:LRA=9[out]"
    )
    cmd = [
        ffmpeg_bin, "-y",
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

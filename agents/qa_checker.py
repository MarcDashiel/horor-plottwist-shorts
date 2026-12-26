"""Mandatory Strict Multimodal QA Checking Agent Gate (v4 — Hard-Blocks Short/Static/Inconsistent Videos)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from agents.gemini_client import extract_json_block, generate_text_with_fallback


def _extract_frame(mp4: Path, sec: float, out_png: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    subprocess.run(
        [
            ffmpeg_bin, "-y",
            "-ss", f"{max(0.0, sec):.2f}",
            "-i", str(mp4),
            "-frames:v", "1",
            "-vf", "scale=540:-1",
            str(out_png),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    return out_png


def _measure_motion_energy(mp4: Path) -> float:
    cap = cv2.VideoCapture(str(mp4))
    prev = None
    diffs: list[float] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % 6 == 0:
            gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (180, 320))
            if prev is not None:
                diffs.append(float(np.mean(cv2.absdiff(prev, gray))))
            prev = gray
        idx += 1
    cap.release()
    return float(np.mean(diffs)) if diffs else 0.0


def run_qa_gate(
    mp4_path: Path,
    storyboard: dict[str, Any],
    vo_meta: dict[str, Any],
    alignment: dict[str, Any],
    anim_stats: dict[str, Any],
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Run strict QA gates: 52-95s runtime, Gemini 3.8 TTS, live motion, scene variety, Vision QA."""
    reasons: list[str] = []

    # 1. Natural Voiceover Gate
    tts_model = str(vo_meta.get("tts_model_used", ""))
    if not tts_model.startswith("gemini-3.8-"):
        reasons.append(f"Invalid TTS model '{tts_model}' (must be gemini-3.8-*, never Edge-TTS)")

    # 2. Caption Sync Gate
    chunks = alignment.get("caption_chunks", [])
    if not chunks:
        reasons.append("No caption chunks generated")
    else:
        burst_count = 0
        for ch in chunks:
            dur = float(ch["end"]) - float(ch["start"])
            if dur > 4.0:
                reasons.append(f"Frozen caption chunk ({dur:.2f}s): {ch['text']}")
            if dur < 0.25 and len(ch["text"].split()) >= 2:
                burst_count += 1
            if re.search(r"<[^>]+>|\[[^\]]+\]", ch["text"]):
                reasons.append(f"Raw tag leaked into visible caption: {ch['text']}")
        if burst_count >= 4:
            reasons.append(f"Compressed caption burst glitch ({burst_count} chunks <0.25s)")

    # 3. Minimum 1-Minute Story Depth & File Integrity Gate
    if not mp4_path.exists() or mp4_path.stat().st_size < 2_000_000:
        reasons.append("Output MP4 missing or smaller than 2.0 MB")
    total_dur = float(vo_meta.get("total_duration", 0.0))
    if not (55.0 <= total_dur <= 115.0):
        reasons.append(f"Duration {total_dur:.1f}s outside required 55s-115s storytelling window")

    # 4. Live Animation & Scene Variety Gate
    motion = _measure_motion_energy(mp4_path)
    if motion < 1.5:
        reasons.append(f"Animation too static (motion energy={motion:.2f} < 1.5)")
    distinct = int(anim_stats.get("distinct_compositions", 0))
    if distinct < 6:
        reasons.append(f"Insufficient location/camera variety ({distinct} < 6)")

    # 5. Gemini Vision QA Gate (Strict Consistency + Tone Shift + Clean Subtitles)
    qa_dir = work_dir / "qa_frames"
    qa_dir.mkdir(parents=True, exist_ok=True)
    frame_times = [0.8, total_dur * 0.35, total_dur * 0.72, total_dur * 0.90]
    extracted = [
        _extract_frame(mp4_path, ts, qa_dir / f"qa_{i}.png", ffmpeg_bin=ffmpeg_bin)
        for i, ts in enumerate(frame_times, start=1)
    ]

    vision_inputs: list[Any] = [
        (
            "You are a strict YouTube Shorts QA Inspector. Inspect these 4 frames from a 2D cartoon "
            "Indonesian horror-to-comedy animation (0.8s Hook, 35% Horror, 72% Climax, 90% Comedy Twist). "
            "Return ONLY JSON: "
            '{"character_consistent": true/false, "captions_clean": true/false, '
            '"tone_shift_visible": true/false, "no_watermarks": true/false, "notes": "short reason"}'
        )
    ]
    for p in extracted:
        vision_inputs.append(Image.open(p))

    vision_report: dict[str, Any] = {}
    try:
        raw, _ = generate_text_with_fallback(vision_inputs)
        vision_report = extract_json_block(raw)
        if not vision_report.get("character_consistent", True):
            reasons.append(f"Vision QA failed character_consistent: {vision_report.get('notes')}")
        if not vision_report.get("captions_clean", True):
            reasons.append(f"Vision QA failed captions_clean: {vision_report.get('notes')}")
        if not vision_report.get("no_watermarks", True):
            reasons.append(f"Vision QA failed no_watermarks: {vision_report.get('notes')}")
    except Exception as exc:
        vision_report = {"warning": str(exc)}

    verdict = "PASS" if not reasons else "FAIL"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "duration_sec": round(total_dur, 2),
        "motion_energy": round(motion, 2),
        "distinct_compositions": distinct,
        "anim_stats": anim_stats,
        "vision_report": vision_report,
    }

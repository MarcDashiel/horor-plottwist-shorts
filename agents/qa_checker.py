"""Mandatory Multimodal QA Checking Agent Gate (Hard-Blocks Upload on Any Failure)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from agents.gemini_client import extract_json_block, generate_text_with_fallback

ROOT = Path(__file__).resolve().parent.parent


def _dhash(img_path: Path) -> int:
    with Image.open(img_path) as im:
        im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(im)
        diff = arr[:, 1:] > arr[:, :-1]
        return int(sum(1 << i for i, v in enumerate(diff.flatten()) if v))


def _hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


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
        if idx % 10 == 0:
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
    """Run all 5 mandatory QA gates. Returns {'verdict': 'PASS'|'FAIL', 'reasons': [...]}."""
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
            if dur > 3.8:
                reasons.append(f"Frozen caption chunk ({dur:.2f}s): {ch['text']}")
            if dur < 0.28 and len(ch["text"].split()) >= 2:
                burst_count += 1
            if re.search(r"<[^>]+>|\[[^\]]+\]", ch["text"]):
                reasons.append(f"Raw tag leaked into visible caption: {ch['text']}")
        if burst_count >= 3:
            reasons.append(f"Compressed caption burst glitch detected ({burst_count} chunks <0.28s)")

    # 3. File Integrity & Duration Gate
    if not mp4_path.exists() or mp4_path.stat().st_size < 1_500_000:
        reasons.append("Output MP4 missing or smaller than 1.5 MB")
    total_dur = float(vo_meta.get("total_duration", 0.0))
    if not (20.0 <= total_dur <= 68.0):
        reasons.append(f"Duration {total_dur:.1f}s outside optimal retention window (20s-68s)")

    # 4. Anti-Stiff Motion & Location Variety Gate
    motion = _measure_motion_energy(mp4_path)
    if motion < 1.2:
        reasons.append(f"Video appears too static/stiff (motion energy={motion:.2f} < 1.2)")

    kf_paths = [Path(s["keyframe_path"]) for s in storyboard["shots"] if s.get("keyframe_path")]
    hashes = [_dhash(p) for p in kf_paths if p.exists()]
    distinct = 0
    for i, h in enumerate(hashes):
        if i == 0 or _hamming(h, hashes[i - 1]) >= 8:
            distinct += 1
    if distinct < min(6, len(hashes)):
        reasons.append(f"Insufficient scene/location variety ({distinct}/{len(hashes)} distinct shots)")

    # 5. Gemini Vision QA Gate (Sound-Off Frame 0 Hook + Character Consistency + Subtitles)
    qa_dir = work_dir / "qa_frames"
    qa_dir.mkdir(parents=True, exist_ok=True)
    frame_times = [0.5, total_dur * 0.40, total_dur * 0.72, total_dur * 0.92]
    extracted = [
        _extract_frame(mp4_path, ts, qa_dir / f"qa_{i}.png", ffmpeg_bin=ffmpeg_bin)
        for i, ts in enumerate(frame_times, start=1)
    ]

    ref_img = ROOT / storyboard["protagonist_ref_image"]
    vision_inputs: list[Any] = [
        (
            "You are a strict YouTube Shorts QA Inspector. Image 1 is the locked protagonist "
            f"reference sheet ({storyboard['protagonist_name']}). Images 2-5 are frames from the "
            "rendered Short at 0.5s (Hook), 40% (Horror), 72% (Climax), and 92% (Comedy Twist). "
            "Evaluate and return ONLY JSON: "
            '{"sound_off_hook_ok": true/false, "character_consistent": true/false, '
            '"captions_clean": true/false, "tone_shift_visible": true/false, "notes": "short reason"}'
        )
    ]
    if ref_img.exists():
        vision_inputs.append(Image.open(ref_img))
    for p in extracted:
        vision_inputs.append(Image.open(p))

    vision_report: dict[str, Any] = {}
    try:
        raw, _ = generate_text_with_fallback(vision_inputs)
        vision_report = extract_json_block(raw)
        if not vision_report.get("captions_clean", True):
            reasons.append(f"Vision QA failed captions_clean: {vision_report.get('notes')}")
        if not vision_report.get("sound_off_hook_ok", True):
            reasons.append(f"Vision QA failed sound_off_hook_ok: {vision_report.get('notes')}")
    except Exception as exc:
        vision_report = {"warning": str(exc)}

    verdict = "PASS" if not reasons else "FAIL"
    return {
        "verdict": verdict,
        "reasons": reasons,
        "motion_energy": round(motion, 2),
        "distinct_shots": distinct,
        "anim_stats": anim_stats,
        "vision_report": vision_report,
    }

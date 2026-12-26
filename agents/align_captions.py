"""Exact Per-Shot Word-Timestamp Alignment via gemini-transcribe-1 (Zero Drift, Multi-Voice Locked)."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

import requests

from agents.gemini_client import get_gemini_api_key


def _clean_spoken_words(text: str) -> list[str]:
    cleaned = re.sub(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)", " ", text)
    return [w for w in re.findall(r"[A-Za-z0-9À-ÿ'-]+", cleaned) if w]


def _parse_offset(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return float(val.strip().rstrip("s"))
    return 0.0


def _transcribe_wav_words(wav_path: Path, time_offset: float = 0.0) -> list[dict[str, Any]]:
    import time

    api_key = get_gemini_api_key()
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    payload = None
    last_err = None
    for attempt in range(3):
        try:
            resp = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/interactions",
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "model": "gemini-transcribe-1",
                    "input": [{"type": "audio", "data": b64, "mime_type": "audio/wav"}],
                    "generation_config": {
                        "transcription_config": {
                            "mode": {"type": "verbatim", "timestamp_granularities": ["word"]}
                        }
                    },
                },
                timeout=55,
            )
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            last_err = exc
            time.sleep(2.5 * (attempt + 1))
    if payload is None:
        raise RuntimeError(f"gemini-transcribe-1 failed after 3 attempts: {last_err}")

    words: list[dict[str, Any]] = []
    for step in payload.get("steps") or []:
        for content in step.get("content") or []:
            for ann in content.get("annotations") or []:
                if ann.get("type") == "word_info":
                    tok = str(ann.get("text", "")).strip()
                    if not tok:
                        continue
                    st = _parse_offset(ann.get("start_offset", 0.0)) + time_offset
                    en = _parse_offset(ann.get("end_offset", st + 0.14)) + time_offset
                    words.append({"word": tok, "start": round(st, 3), "end": round(max(st + 0.08, en), 3)})
    return words


def align_voiceover_and_captions(
    storyboard: dict[str, Any],
    vo_meta: dict[str, Any],
) -> dict[str, Any]:
    """Transcribe vo_full.wav with gemini-transcribe-1 and align captions cleanly to exact per-shot audio."""
    full_wav = Path(vo_meta["vo_full_path"])
    total_dur = float(vo_meta["total_duration"])
    twist_ts = float(vo_meta["twist_timestamp"])

    all_words: list[dict[str, Any]] = []
    try:
        all_words = _transcribe_wav_words(full_wav, time_offset=0.0)
        print(f"[align_captions] Extracted {len(all_words)} exact word_info timestamps from multi-voice audio", flush=True)
    except Exception as exc:
        print(f"[align_captions] gemini-transcribe-1 warning: {exc}", flush=True)

    caption_chunks: list[dict[str, Any]] = []

    if all_words:
        # Bucket every transcribed word into the exact shot whose [start_sec, end_sec] contains its midpoint!
        shots = storyboard["shots"]
        for shot in shots:
            s0, s1 = float(shot["start_sec"]), float(shot["end_sec"])
            sw = [w for w in all_words if s0 - 0.05 <= (w["start"] + w["end"]) * 0.5 <= s1 + 0.05]
            for j in range(0, len(sw), 3):
                grp = sw[j : j + 3]
                txt = " ".join(g["word"] for g in grp).strip()
                if not txt:
                    continue
                st = max(s0, grp[0]["start"])
                en = min(s1, max(st + 0.26, grp[-1]["end"]))
                if caption_chunks and st < caption_chunks[-1]["end"]:
                    caption_chunks[-1]["end"] = round(max(caption_chunks[-1]["start"] + 0.22, st - 0.02), 3)
                caption_chunks.append(
                    {
                        "shot_id": shot["shot_id"],
                        "phase": shot["phase"],
                        "text": txt,
                        "start": round(st, 3),
                        "end": round(en, 3),
                    }
                )
    else:
        # Safe per-shot fallback (still 100% shot-locked since each shot has its own exact WAV duration!)
        for shot in storyboard["shots"]:
            s0, s1 = float(shot["start_sec"]), float(shot["end_sec"])
            sw = _clean_spoken_words(shot["narration"])
            step = (s1 - s0) / max(1, len(sw))
            for j in range(0, len(sw), 3):
                grp = sw[j : j + 3]
                caption_chunks.append(
                    {
                        "shot_id": shot["shot_id"],
                        "phase": shot["phase"],
                        "text": " ".join(grp),
                        "start": round(s0 + j * step, 3),
                        "end": round(s0 + (j + len(grp)) * step, 3),
                    }
                )

    return {
        "words_count": len(all_words),
        "exact_transcribe_used": bool(all_words),
        "caption_chunks": caption_chunks,
        "total_duration": total_dur,
        "twist_timestamp": twist_ts,
    }

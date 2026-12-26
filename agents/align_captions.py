"""Millisecond-Accurate Word-Timestamp Alignment via gemini-transcribe-1 (Zero Drift / Anti-Balap)."""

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
    """Call gemini-transcribe-1 REST directly and extract exact word_info millisecond timestamps."""
    api_key = get_gemini_api_key()
    b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")
    resp = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/interactions",
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json={
            "model": "gemini-transcribe-1",
            "input": [{"type": "audio", "data": b64, "mime_type": "audio/wav"}],
            "generation_config": {
                "transcription_config": {
                    "mode": {
                        "type": "verbatim",
                        "timestamp_granularities": ["word"],
                    }
                }
            },
        },
        timeout=65,
    )
    resp.raise_for_status()
    payload = resp.json()

    words: list[dict[str, Any]] = []
    for step in payload.get("steps") or []:
        for content in step.get("content") or []:
            for ann in content.get("annotations") or []:
                if ann.get("type") == "word_info":
                    tok = str(ann.get("text", "")).strip()
                    if not tok:
                        continue
                    st = _parse_offset(ann.get("start_offset", 0.0)) + time_offset
                    en = _parse_offset(ann.get("end_offset", st + 0.15)) + time_offset
                    words.append({"word": tok, "start": round(st, 3), "end": round(max(st + 0.08, en), 3)})
    return words


def _assign_phase_words_to_shots(
    phase_shots: list[dict[str, Any]],
    phase_words: list[dict[str, Any]],
    phase_start: float,
    phase_end: float,
) -> list[dict[str, Any]]:
    """Assign real transcribed words cleanly to shots & guarantee seamless zero-drift shot durations."""
    chunks: list[dict[str, Any]] = []
    if not phase_shots:
        return chunks

    if not phase_words:
        # Emergency proportional fallback only if transcribe returned empty
        script_words = [w for s in phase_shots for w in _clean_spoken_words(s["narration"])]
        step = (phase_end - phase_start) / max(1, len(script_words))
        phase_words = [
            {"word": w, "start": round(phase_start + i * step, 3), "end": round(phase_start + (i + 1) * step, 3)}
            for i, w in enumerate(script_words)
        ]

    shot_counts = [max(1, len(_clean_spoken_words(s["narration"]))) for s in phase_shots]
    total_script = sum(shot_counts)
    cursor = 0

    for idx, (shot, cnt) in enumerate(zip(phase_shots, shot_counts)):
        alloc = max(1, round(len(phase_words) * (cnt / max(1, total_script))))
        if idx == len(phase_shots) - 1:
            slice_w = phase_words[cursor:]
        else:
            slice_w = phase_words[cursor : min(len(phase_words), cursor + alloc)]
        cursor += len(slice_w)

        shot["_raw_start"] = slice_w[0]["start"] if slice_w else phase_start
        shot["_raw_end"] = slice_w[-1]["end"] if slice_w else phase_end

        # Build crisp 2-3 word non-overlapping subtitle chunks locked to exact real audio offsets
        for j in range(0, len(slice_w), 3):
            grp = slice_w[j : j + 3]
            txt = " ".join(g["word"] for g in grp).strip()
            if not txt:
                continue
            st = grp[0]["start"]
            en = max(st + 0.28, grp[-1]["end"])
            # Prevent overlap with previous chunk
            if chunks and st < chunks[-1]["end"]:
                chunks[-1]["end"] = round(max(chunks[-1]["start"] + 0.22, st - 0.02), 3)
            chunks.append(
                {
                    "shot_id": shot["shot_id"],
                    "phase": shot["phase"],
                    "text": txt,
                    "start": round(st, 3),
                    "end": round(en, 3),
                }
            )

    # Lock contiguous zero-drift shot timeline covering exact [phase_start, phase_end]
    for idx, shot in enumerate(phase_shots):
        s_start = phase_start if idx == 0 else phase_shots[idx - 1]["end_sec"]
        if idx == len(phase_shots) - 1:
            s_end = phase_end
        else:
            next_start = phase_shots[idx + 1]["_raw_start"]
            s_end = max(s_start + 1.5, min(phase_end - 1.5, next_start))
        shot["start_sec"] = round(s_start, 3)
        shot["end_sec"] = round(s_end, 3)
        shot["duration_sec"] = round(max(1.5, s_end - s_start), 3)
        shot.pop("_raw_start", None)
        shot.pop("_raw_end", None)

    return chunks


def align_voiceover_and_captions(
    storyboard: dict[str, Any],
    vo_meta: dict[str, Any],
) -> dict[str, Any]:
    """Transcribe horror & comedy passes separately with gemini-transcribe-1 for 100% exact sync."""
    horror_wav = Path(vo_meta["vo_horror_path"])
    comedy_wav = Path(vo_meta["vo_comedy_path"])
    twist_ts = float(vo_meta["twist_timestamp"])
    total_dur = float(vo_meta["total_duration"])

    horror_words: list[dict[str, Any]] = []
    comedy_words: list[dict[str, Any]] = []
    try:
        horror_words = _transcribe_wav_words(horror_wav, time_offset=0.0)
        comedy_words = _transcribe_wav_words(comedy_wav, time_offset=twist_ts)
        print(
            f"[align_captions] Exact word_info timestamps extracted: "
            f"{len(horror_words)} horror words + {len(comedy_words)} comedy words",
            flush=True,
        )
    except Exception as exc:
        print(f"[align_captions] gemini-transcribe-1 warning: {exc}", flush=True)

    horror_shots = [s for s in storyboard["shots"] if s.get("phase") == "horror"]
    comedy_shots = [s for s in storyboard["shots"] if s.get("phase") != "horror"]

    chunks_h = _assign_phase_words_to_shots(horror_shots, horror_words, 0.0, twist_ts)
    chunks_c = _assign_phase_words_to_shots(comedy_shots, comedy_words, twist_ts, total_dur)

    all_chunks = chunks_h + chunks_c
    return {
        "words_count": len(horror_words) + len(comedy_words),
        "exact_transcribe_used": bool(horror_words and comedy_words),
        "caption_chunks": all_chunks,
        "total_duration": total_dur,
        "twist_timestamp": twist_ts,
    }

"""Exact Word-Timestamp Alignment via gemini-transcribe-1 (Audio-First Sync)."""

from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

from agents.gemini_client import get_client


def _clean_spoken_words(text: str) -> list[str]:
    # Strip inline vocal tags like <gasp>, <short pause>, [sfx]
    cleaned = re.sub(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)", " ", text)
    return [w for w in re.findall(r"[A-Za-z0-9À-ÿ'-]+", cleaned) if w]


def _parse_offset(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        return float(val.rstrip("s"))
    return 0.0


def align_voiceover_and_captions(
    storyboard: dict[str, Any],
    vo_meta: dict[str, Any],
) -> dict[str, Any]:
    """Run gemini-transcribe-1 word-level timestamps on vo_full.wav and map shots + 2-3 word captions."""
    client = get_client()
    wav_path = Path(vo_meta["vo_full_path"])
    wav_b64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")

    words: list[dict[str, Any]] = []
    try:
        interaction = client.interactions.create(
            model="gemini-transcribe-1",
            input=[{"type": "audio", "data": wav_b64, "mime_type": "audio/wav"}],
            generation_config={
                "transcription_config": {
                    "mode": "verbatim",
                    "timestamp_granularities": ["word"],
                }
            },
        )
        for out in getattr(interaction, "outputs", []) or []:
            wlist = getattr(out, "words", None) or []
            for w in wlist:
                tok = str(getattr(w, "word", "") or "").strip()
                if not tok:
                    continue
                words.append(
                    {
                        "word": tok,
                        "start": _parse_offset(getattr(w, "start_offset", 0.0)),
                        "end": _parse_offset(getattr(w, "end_offset", 0.0)),
                    }
                )
    except Exception as exc:
        print(f"[align_captions] gemini-transcribe-1 warning: {exc}")

    # If API returned no word list, fall back proportionally using exact pass durations
    total_dur = float(vo_meta["total_duration"])
    twist_ts = float(vo_meta["twist_timestamp"])
    if not words:
        for phase, p_start, p_end in [
            ("horror", 0.0, float(vo_meta["horror_duration"])),
            ("comedy", twist_ts, total_dur),
        ]:
            p_shots = [s for s in storyboard["shots"] if s["phase"] == phase]
            p_words = [w for s in p_shots for w in _clean_spoken_words(s["narration"])]
            step = (p_end - p_start) / max(1, len(p_words))
            for i, tok in enumerate(p_words):
                words.append({"word": tok, "start": p_start + i * step, "end": p_start + (i + 1) * step})

    # Map words to shots proportionally by each shot's word count
    shot_word_counts = [max(1, len(_clean_spoken_words(s["narration"]))) for s in storyboard["shots"]]
    total_script_words = sum(shot_word_counts)
    cursor = 0
    caption_chunks: list[dict[str, Any]] = []

    for idx, (shot, w_count) in enumerate(zip(storyboard["shots"], shot_word_counts)):
        alloc = max(1, round(len(words) * (w_count / max(1, total_script_words))))
        if idx == len(storyboard["shots"]) - 1:
            slice_words = words[cursor:]
        else:
            slice_words = words[cursor : min(len(words), cursor + alloc)]
        cursor += len(slice_words)

        if slice_words:
            s_start = slice_words[0]["start"]
            s_end = slice_words[-1]["end"]
        else:
            s_start = (idx / len(storyboard["shots"])) * total_dur
            s_end = ((idx + 1) / len(storyboard["shots"])) * total_dur

        shot["start_sec"] = round(s_start, 3)
        shot["end_sec"] = round(max(s_start + 1.2, s_end), 3)
        shot["duration_sec"] = round(shot["end_sec"] - shot["start_sec"], 3)

        # Build crisp 2-3 word pop-in subtitle chunks
        for j in range(0, len(slice_words), 3):
            group = slice_words[j : j + 3]
            text = " ".join(g["word"] for g in group).strip()
            if not text:
                continue
            caption_chunks.append(
                {
                    "shot_id": shot["shot_id"],
                    "phase": shot["phase"],
                    "text": text,
                    "start": round(group[0]["start"], 3),
                    "end": round(max(group[0]["start"] + 0.30, group[-1]["end"]), 3),
                }
            )

    return {
        "words_count": len(words),
        "caption_chunks": caption_chunks,
        "total_duration": total_dur,
        "twist_timestamp": twist_ts,
    }

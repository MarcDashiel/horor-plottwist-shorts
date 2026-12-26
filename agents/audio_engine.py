"""Quota-Smart Multi-Voice Expressive Indonesian TTS Engine (Groups Same-Voice Consecutive Shots!)."""

from __future__ import annotations

import base64
import io
import re
import time
import wave
from pathlib import Path
from typing import Any

import requests

from agents.gemini_client import get_gemini_api_key

TTS_MODEL_CHAIN = [
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
]

SPEAKER_VOICES = {
    "narrator": "Puck",
    "bu_yanti": "Aoede",
    "kang_ujang": "Fenrir",
    "pak_slamet": "Charon",
    "pak_rt": "Gacrux",
    "bimo": "Puck",
}


def _clean_word_count(text: str) -> int:
    cleaned = re.sub(r"<[^>]+>|\[[^\]]+\]|\([^)]+\)", " ", text)
    return max(1, len(re.findall(r"[A-Za-z0-9À-ÿ'-]+", cleaned)))


def _extract_audio_b64(payload: dict[str, Any]) -> str | None:
    for out in payload.get("outputs") or []:
        if out.get("type") == "audio" and out.get("data"):
            return str(out["data"])
    for step in payload.get("steps") or []:
        for item in step.get("content") or []:
            if item.get("type") == "audio" and item.get("data"):
                return str(item["data"])
    return None


def _synthesize_turn(text: str, voice: str, style: str, max_retries: int = 2) -> tuple[bytes, str]:
    api_key = get_gemini_api_key()
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    last_err: Exception | None = None

    for model_name in TTS_MODEL_CHAIN:
        for attempt in range(max_retries):
            try:
                body = {
                    "model": model_name,
                    "input": [
                        {
                            "type": "user_input",
                            "content": [
                                {
                                    "type": "text",
                                    "text": text,
                                    "annotations": [{"type": "speech_metadata", "style": style}],
                                }
                            ],
                        }
                    ],
                    "response_format": {"type": "audio"},
                    "generation_config": {"speech_config": [{"voice": voice}]},
                }
                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=body,
                    timeout=65,
                )
                if resp.status_code == 200:
                    b64 = _extract_audio_b64(resp.json())
                    if b64:
                        return base64.b64decode(b64), model_name
                    raise RuntimeError("TTS returned 200 without audio payload")
                err_txt = resp.text[:180]
                if resp.status_code == 429:
                    if "per day" in err_txt.lower():
                        last_err = RuntimeError(f"HTTP 429 daily limit on {model_name}")
                        break
                    print(f"[audio_engine] {model_name} RPM limit hit; waiting 22s...", flush=True)
                    time.sleep(22.0)
                    continue
                raise RuntimeError(f"HTTP {resp.status_code}: {err_txt}")
            except Exception as exc:
                last_err = exc
                print(f"[audio_engine] {model_name} ({voice}) retry {attempt + 1}: {exc}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(f"Gemini 3.8 TTS failed for voice {voice} (NEVER Edge-TTS): {last_err}")


def _pcm_or_wav_to_frames(raw: bytes, sample_rate: int = 24000) -> tuple[bytes, int, int, int]:
    if raw[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            return wf.readframes(wf.getnframes()), wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
    return raw, 1, 2, sample_rate


def _write_wav(path: Path, frames: bytes, channels: int, sampwidth: int, framerate: int) -> float:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(framerate)
        wf.writeframes(frames)
    return len(frames) / float(channels * sampwidth * framerate)


def _style_for_group(speaker: str, phase: str) -> str:
    if phase == "comedy":
        if speaker == "pak_rt":
            return "casual embarrassed Indonesian uncle laughing nervously, conversational, upbeat"
        return "relaxed, witty, playful casual Indonesian comedy tone, natural speaking speed"
    if speaker == "bu_yanti":
        return "lively gossipy Indonesian auntie telling a spooky local rumor, conversational and expressive"
    if speaker == "kang_ujang":
        return "nervous, spooked young Indonesian guy whispering anxiously, natural fast-ish speech"
    if speaker == "pak_slamet":
        return "calm, friendly Indonesian village uncle trying to stay brave, casual natural tone"
    return "engaging casual Indonesian horror storytelling, gripping, tense suspenseful pacing, not overly deep"


def generate_episode_voiceover(storyboard: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Group consecutive same-(phase, voice) shots into 1 TTS call -> 2 calls for Kota, ~4-6 for Desa!"""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # Group consecutive shots sharing (phase, voice) to drastically save Free Tier daily quota
    groups: list[dict[str, Any]] = []
    for shot in storyboard["shots"]:
        text = shot.get("narration", "").strip()
        if not text:
            continue
        phase = shot.get("phase", "horror")
        speaker = shot.get("speaker", "narrator")
        voice = SPEAKER_VOICES.get(speaker, "Puck")
        if groups and groups[-1]["phase"] == phase and groups[-1]["voice"] == voice:
            groups[-1]["shots"].append(shot)
        else:
            groups.append({"phase": phase, "speaker": speaker, "voice": voice, "shots": [shot]})

    print(f"[audio_engine] Batched {len(storyboard['shots'])} shots into {len(groups)} TTS API calls!", flush=True)

    all_frames = bytearray()
    ch, sw, fr = 1, 2, 24000
    cursor_sec = 0.0
    twist_ts = None
    model_used = ""

    for g_idx, grp in enumerate(groups, start=1):
        phase = grp["phase"]
        voice = grp["voice"]
        speaker = grp["speaker"]

        if phase == "comedy" and twist_ts is None:
            gap_sec = 0.30
            all_frames.extend(b"\x00" * int(gap_sec * fr * ch * sw))
            cursor_sec += gap_sec
            twist_ts = cursor_sec

        combined_text = " <short pause> ".join(s["narration"].strip() for s in grp["shots"])
        style = _style_for_group(speaker, phase)
        raw, m_name = _synthesize_turn(text=combined_text, voice=voice, style=style)
        if not model_used:
            model_used = m_name

        frames, ch, sw, fr = _pcm_or_wav_to_frames(raw)
        grp_wav = audio_dir / f"group_{g_idx:02d}_{voice}.wav"
        dur = _write_wav(grp_wav, frames, ch, sw, fr)

        pad_sec = 0.14
        all_frames.extend(frames)
        all_frames.extend(b"\x00" * int(pad_sec * fr * ch * sw))

        # Distribute group duration across its shots proportionally by word count
        counts = [_clean_word_count(s["narration"]) for s in grp["shots"]]
        tot_w = sum(counts)
        sub_cursor = cursor_sec
        for s, w_cnt in zip(grp["shots"], counts):
            s_dur = (dur + pad_sec) * (w_cnt / max(1, tot_w))
            s["start_sec"] = round(sub_cursor, 3)
            s["end_sec"] = round(sub_cursor + s_dur, 3)
            s["duration_sec"] = round(s_dur, 3)
            s["voice_used"] = voice
            sub_cursor += s_dur

        cursor_sec += dur + pad_sec
        print(f"[audio_engine] Group {g_idx}/{len(groups)} ({voice}, {len(grp['shots'])} shots): {dur:.2f}s", flush=True)
        if g_idx < len(groups):
            time.sleep(5.0)

    full_wav = audio_dir / "vo_full.wav"
    total_dur = _write_wav(full_wav, bytes(all_frames), ch, sw, fr)

    return {
        "vo_full_path": str(full_wav),
        "twist_timestamp": float(twist_ts if twist_ts is not None else total_dur * 0.8),
        "total_duration": total_dur,
        "tts_model_used": model_used or "gemini-3.8-flash-lite-tts",
    }

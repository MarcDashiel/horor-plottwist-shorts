"""Multi-Voice Expressive Indonesian TTS Engine (Distinct Light/Natural Voice Per Character!)."""

from __future__ import annotations

import base64
import io
import time
import wave
from pathlib import Path
from typing import Any

import requests

from agents.gemini_client import get_gemini_api_key

# Use flash-lite-tts first for reliable high-volume multi-character turns, fallback to flash-tts
TTS_MODEL_CHAIN = [
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
]

# Distinct, engaging, NON-sleepy voices per character!
SPEAKER_VOICES = {
    "narrator": "Puck",       # Crisp, lively, engaging storyteller (NOT deep/sleepy!)
    "bu_yanti": "Aoede",      # Expressive, warm female village warung owner
    "kang_ujang": "Fenrir",   # Energetic, excitable, easily-spooked younger guy
    "pak_slamet": "Charon",   # Warm, friendly middle-aged uncle (natural, not overly deep)
    "pak_rt": "Gacrux",       # Distinct mature village head uncle
    "bimo": "Puck",           # Casual young Indonesian city guy
}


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
                                    "annotations": [
                                        {
                                            "type": "speech_metadata",
                                            "style": style,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    "response_format": {"type": "audio"},
                    "generation_config": {
                        "speech_config": [{"voice": voice}],
                    },
                }
                resp = requests.post(
                    url,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=body,
                    timeout=55,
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
                    # Respect Free Tier 3 RPM pacing cleanly on GitHub Actions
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


def _style_for_shot(speaker: str, phase: str, act: str) -> str:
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
    if act in ("climax", "escalation"):
        return "engaging suspenseful Indonesian storytelling, tense and gripping, natural conversational pace, not too slow"
    return "engaging casual Indonesian storytelling, lively and clear, natural speaking pace, not overly deep"


def generate_episode_voiceover(storyboard: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Synthesize each shot with its own character voice for 100% distinct cast + exact per-shot timing!"""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    all_frames = bytearray()
    shot_clips: list[dict[str, Any]] = []
    ch, sw, fr = 1, 2, 24000
    cursor_sec = 0.0
    twist_ts = None
    model_used = ""

    for idx, shot in enumerate(storyboard["shots"], start=1):
        speaker = shot.get("speaker", "narrator")
        phase = shot.get("phase", "horror")
        act = shot.get("act", "setup")
        text = shot.get("narration", "").strip()
        if not text:
            continue

        # Insert crisp 0.30s comedic silence right before the first comedy shot!
        if phase == "comedy" and twist_ts is None:
            gap_sec = 0.30
            all_frames.extend(b"\x00" * int(gap_sec * fr * ch * sw))
            cursor_sec += gap_sec
            twist_ts = cursor_sec

        voice = SPEAKER_VOICES.get(speaker, "Puck")
        style = _style_for_shot(speaker, phase, act)
        raw, m_name = _synthesize_turn(text=text, voice=voice, style=style)
        if not model_used:
            model_used = m_name

        frames, ch, sw, fr = _pcm_or_wav_to_frames(raw)
        clip_wav = audio_dir / f"shot_{idx:02d}_{speaker}.wav"
        dur = _write_wav(clip_wav, frames, ch, sw, fr)

        # Tiny 0.14s natural conversational breath between shots
        pad_sec = 0.14
        pad_frames = b"\x00" * int(pad_sec * fr * ch * sw)
        all_frames.extend(frames)
        all_frames.extend(pad_frames)

        shot["start_sec"] = round(cursor_sec, 3)
        shot["end_sec"] = round(cursor_sec + dur + pad_sec, 3)
        shot["duration_sec"] = round(dur + pad_sec, 3)
        shot["voice_used"] = voice
        shot_clips.append(
            {
                "shot_id": shot["shot_id"],
                "speaker": speaker,
                "voice": voice,
                "phase": phase,
                "wav_path": str(clip_wav),
                "start_sec": shot["start_sec"],
                "speech_dur": round(dur, 3),
                "end_sec": shot["end_sec"],
            }
        )
        cursor_sec += dur + pad_sec
        print(f"[audio_engine] Shot {idx:02d} ({speaker} -> {voice}): {dur:.2f}s", flush=True)
        # Gentle RPM pacer for Free Tier multi-character TTS stability on GitHub Actions
        if idx < len(storyboard["shots"]):
            time.sleep(6.0)

    full_wav = audio_dir / "vo_full.wav"
    total_dur = _write_wav(full_wav, bytes(all_frames), ch, sw, fr)

    return {
        "vo_full_path": str(full_wav),
        "shot_clips": shot_clips,
        "twist_timestamp": float(twist_ts if twist_ts is not None else total_dur * 0.8),
        "total_duration": total_dur,
        "tts_model_used": model_used or "gemini-3.8-flash-lite-tts",
    }

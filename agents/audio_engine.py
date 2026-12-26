"""2-Pass Expressive Indonesian Voiceover Engine (Gemini 3.8 Flash TTS with Hard HTTP Timeout)."""

from __future__ import annotations

import base64
import io
import time
import wave
from pathlib import Path
from typing import Any

import requests

from agents.gemini_client import get_gemini_api_key

TTS_MODEL_CHAIN = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]


def _extract_audio_b64(payload: dict[str, Any]) -> str | None:
    # Supports both interactions outputs[] and steps[].content[] REST response shapes
    for out in payload.get("outputs") or []:
        if out.get("type") == "audio" and out.get("data"):
            return str(out["data"])
    for step in payload.get("steps") or []:
        for item in step.get("content") or []:
            if item.get("type") == "audio" and item.get("data"):
                return str(item["data"])
    return None


def _synthesize_pass(
    text: str,
    voice: str,
    style: str,
    max_retries: int = 2,
) -> tuple[bytes, str]:
    """Call Gemini 3.8 TTS REST endpoint with a strict 65s HTTP timeout + automatic fallback."""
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
                    headers={
                        "x-goog-api-key": api_key,
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=65,
                )
                if resp.status_code == 200:
                    b64 = _extract_audio_b64(resp.json())
                    if b64:
                        return base64.b64decode(b64), model_name
                    raise RuntimeError("TTS returned 200 without audio payload")
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            except Exception as exc:
                last_err = exc
                print(f"[audio_engine] {model_name} attempt {attempt + 1} failed: {exc}", flush=True)
                time.sleep(2.0 * (attempt + 1))

    raise RuntimeError(
        f"Gemini 3.8 TTS failed across all models (aborting, NEVER falling back to Edge-TTS): {last_err}"
    )


def _pcm_or_wav_to_frames(raw: bytes, sample_rate: int = 24000) -> tuple[bytes, int, int, int]:
    """Return (pcm_frames, channels, sampwidth, framerate) from WAV or raw 16-bit PCM."""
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


def generate_episode_voiceover(storyboard: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Synthesize 2-pass emotional arc: Horror Build-up + 0.30s suspense gap + Comedy Twist."""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    voice = "Algenib"
    horror_shots = [s for s in storyboard["shots"] if s.get("phase") == "horror"]
    comedy_shots = [s for s in storyboard["shots"] if s.get("phase") != "horror"]

    horror_text = " <short pause> ".join(s["narration"].strip() for s in horror_shots if s.get("narration"))
    comedy_text = " <short pause> ".join(s["narration"].strip() for s in comedy_shots if s.get("narration"))

    if not horror_text or not comedy_text:
        raise RuntimeError("Storyboard must contain both horror and comedy narration beats.")

    horror_raw, model_1 = _synthesize_pass(
        text=horror_text,
        voice=voice,
        style="natural conversational Indonesian horror storytelling, gripping, engaging, tense suspenseful pacing, quiet dread when scary",
    )
    h_frames, ch, sw, fr = _pcm_or_wav_to_frames(horror_raw)
    horror_wav = audio_dir / "vo_horror.wav"
    horror_dur = _write_wav(horror_wav, h_frames, ch, sw, fr)

    comedy_raw, model_2 = _synthesize_pass(
        text=comedy_text,
        voice=voice,
        style="suddenly relaxed, deadpan humorous, dry conversational Indonesian comedy delivery",
    )
    c_frames, c_ch, c_sw, c_fr = _pcm_or_wav_to_frames(comedy_raw)
    comedy_wav = audio_dir / "vo_comedy.wav"
    comedy_dur = _write_wav(comedy_wav, c_frames, c_ch, c_sw, c_fr)

    gap_sec = 0.30
    gap_frames = b"\x00" * int(gap_sec * fr * ch * sw)
    full_wav = audio_dir / "vo_full.wav"
    total_dur = _write_wav(full_wav, h_frames + gap_frames + c_frames, ch, sw, fr)

    return {
        "vo_full_path": str(full_wav),
        "vo_horror_path": str(horror_wav),
        "vo_comedy_path": str(comedy_wav),
        "horror_duration": horror_dur,
        "twist_timestamp": horror_dur + gap_sec,
        "comedy_duration": comedy_dur,
        "total_duration": total_dur,
        "tts_model_used": model_1,
        "tts_model_comedy": model_2,
    }

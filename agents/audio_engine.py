"""2-Pass Expressive Indonesian Voiceover Engine (Gemini 3.8 Flash TTS, NEVER Edge-TTS)."""

from __future__ import annotations

import base64
import io
import time
import wave
from pathlib import Path
from typing import Any

from agents.gemini_client import get_client

TTS_MODEL_CHAIN = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]


def _synthesize_pass(
    text: str,
    voice: str,
    style: str,
    max_retries: int = 2,
) -> tuple[bytes, str]:
    """Call Gemini 3.8 TTS via Interactions API and return raw WAV bytes + model used."""
    client = get_client()
    last_err: Exception | None = None

    for model_name in TTS_MODEL_CHAIN:
        for attempt in range(max_retries):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=text,
                    generation_config={
                        "response_modalities": ["AUDIO"],
                        "speech_config": {
                            "voice_config": {
                                "prebuilt_voice_config": {"voice_name": voice}
                            },
                            "language_code": "id-ID",
                        },
                        "speech_metadata": {"style": style},
                    },
                )
                for out in getattr(interaction, "outputs", []) or []:
                    if getattr(out, "type", "") == "audio" and getattr(out, "data", None):
                        raw = (
                            base64.b64decode(out.data)
                            if isinstance(out.data, str)
                            else bytes(out.data)
                        )
                        return raw, model_name
            except Exception as exc:
                last_err = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("429", "503", "quota", "unavailable")):
                    time.sleep(2.5 * (attempt + 1))
                    continue
                break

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
    """Synthesize 2-pass emotional arc: Horror Build-up + 0.25s suspense gap + Comedy Twist."""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    voice = "Algenib"
    horror_shots = [s for s in storyboard["shots"] if s.get("phase") == "horror"]
    comedy_shots = [s for s in storyboard["shots"] if s.get("phase") != "horror"]

    horror_text = " <short pause> ".join(s["narration"].strip() for s in horror_shots if s.get("narration"))
    comedy_text = " <short pause> ".join(s["narration"].strip() for s in comedy_shots if s.get("narration"))

    if not horror_text or not comedy_text:
        raise RuntimeError("Storyboard must contain both horror and comedy narration beats.")

    # Pass 1: Slow-burn eerie Indonesian horror storytelling
    horror_raw, model_1 = _synthesize_pass(
        text=horror_text,
        voice=voice,
        style="slow, eerie, suspenseful Indonesian storytelling, whispered dread building to tense panic",
    )
    h_frames, ch, sw, fr = _pcm_or_wav_to_frames(horror_raw)
    horror_wav = audio_dir / "vo_horror.wav"
    horror_dur = _write_wav(horror_wav, h_frames, ch, sw, fr)

    # Pass 2: Sudden casual deadpan comedic Indonesian plot twist
    comedy_raw, model_2 = _synthesize_pass(
        text=comedy_text,
        voice=voice,
        style="suddenly casual, deadpan humorous, playful relieved Indonesian conversational tone",
    )
    c_frames, c_ch, c_sw, c_fr = _pcm_or_wav_to_frames(comedy_raw)
    comedy_wav = audio_dir / "vo_comedy.wav"
    comedy_dur = _write_wav(comedy_wav, c_frames, c_ch, c_sw, c_fr)

    # Stitch with intentional 0.25s dead-silence comedic beat before the twist
    gap_sec = 0.25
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

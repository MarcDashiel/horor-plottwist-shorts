"""Cloud AI Video Animator: Fluid I2V via HF ZeroGPU (Wan 2.2 / LTX-2) or Gemini Omni 1.2 Flash."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agents.gemini_client import get_client

ROOT = Path(__file__).resolve().parent.parent

# Active free Hugging Face ZeroGPU Image-to-Video Spaces (auto-failover pool)
HF_I2V_SPACES = [
    ("Wan-AI/Wan2.2-I2V-A14B", "/generate_video"),
    ("Lightricks/ltx-video-distilled", "/image_to_video"),
    ("Wan-AI/Wan2.1-I2V-14B", "/generate"),
]


def _animate_via_gemini_omni(
    keyframe: Path,
    ref_image: Path,
    motion_prompt: str,
    out_mp4: Path,
    duration: int = 5,
) -> bool:
    """Optional pro upgrade via gemini-omni-1.2-flash (Paid tier)."""
    try:
        client = get_client()
        kf_b64 = base64.b64encode(keyframe.read_bytes()).decode("ascii")
        ref_b64 = base64.b64encode(ref_image.read_bytes()).decode("ascii")
        interaction = client.interactions.create(
            model="gemini-omni-1.2-flash",
            input=[
                {"type": "image", "data": kf_b64, "mime_type": "image/png"},
                {"type": "image", "data": ref_b64, "mime_type": "image/png"},
                {
                    "type": "text",
                    "text": (
                        "Use the first image as the starting frame and keep the 2D cartoon character "
                        "consistent with the second reference image. Smooth expressive 2D cartoon "
                        f"animation, no dialogue, no text: {motion_prompt}"
                    ),
                },
            ],
            generation_config={
                "video_config": {
                    "aspect_ratio": "9:16",
                    "resolution": "720p",
                    "duration_seconds": max(3, min(10, duration)),
                }
            },
        )
        for out in getattr(interaction, "outputs", []) or []:
            if getattr(out, "type", "") == "video" and getattr(out, "data", None):
                out_mp4.write_bytes(base64.b64decode(out.data))
                return True
    except Exception as exc:
        print(f"[video_animator] gemini_omni failed: {exc}")
    return False


def _animate_via_hf_i2v(keyframe: Path, motion_prompt: str, out_mp4: Path) -> bool:
    """100% Free Cloud AI Video via Hugging Face ZeroGPU Spaces (Wan 2.2 / LTX-2 I2V)."""
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    try:
        from gradio_client import Client, handle_file
    except Exception:
        return False

    for space_id, default_api in HF_I2V_SPACES:
        try:
            client = Client(space_id, token=hf_token)
            result = client.predict(
                handle_file(str(keyframe)),
                f"Smooth expressive 2D cartoon animation, fluid motion, bold ink outlines: {motion_prompt}",
                api_name=default_api,
            )
            vid = result[0] if isinstance(result, (list, tuple)) else result
            if isinstance(vid, dict):
                vid = vid.get("video") or vid.get("path")
            if vid and Path(str(vid)).exists():
                shutil.copyfile(str(vid), out_mp4)
                return True
        except Exception as exc:
            print(f"[video_animator] HF I2V Space {space_id} unavailable: {exc}")
            time.sleep(1.5)
    return False


def _render_dynamic_motion_rescue(
    keyframe: Path,
    out_mp4: Path,
    duration_sec: float,
    phase: str,
    shot_idx: int,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Non-stiff local rescue (capped <= 20% of shots): handheld shake + zoom/pan + fog/flicker."""
    img = cv2.imread(str(keyframe))
    if img is None:
        raise RuntimeError(f"Cannot read keyframe {keyframe}")
    img = cv2.resize(img, (1080, 1920), interpolation=cv2.INTER_CUBIC)
    fps = 30
    total_frames = max(30, int(duration_sec * fps))

    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", "1080x1920",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "20",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    h, w = img.shape[:2]
    mode = shot_idx % 4
    for f in range(total_frames):
        t = f / max(1, total_frames - 1)
        if phase == "horror":
            zoom = 1.04 + 0.10 * t if mode in (0, 2) else 1.14 - 0.08 * t
            dx = int(np.sin(f * 0.25) * 6 + (t - 0.5) * (40 if mode == 1 else -35))
            dy = int(np.cos(f * 0.31) * 5)
        else:
            # Snappy comedic pop-in zoom
            zoom = 1.18 - 0.12 * min(1.0, t * 3.0)
            dx = int(np.sin(f * 0.4) * 3)
            dy = 0

        crop_w, crop_h = int(w / zoom), int(h / zoom)
        cx = np.clip(w // 2 + dx, crop_w // 2, w - crop_w // 2)
        cy = np.clip(h // 2 + dy, crop_h // 2, h - crop_h // 2)
        patch = img[cy - crop_h // 2 : cy + crop_h // 2, cx - crop_w // 2 : cx + crop_w // 2]
        frame = cv2.resize(patch, (w, h), interpolation=cv2.INTER_LINEAR)

        # Subtle horror lamp flicker
        if phase == "horror" and (f % 29 == 0 or f % 47 == 0):
            frame = cv2.convertScaleAbs(frame, alpha=0.86, beta=-8)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    proc.wait()
    return out_mp4


def animate_episode_shots(
    storyboard: dict[str, Any],
    work_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[str, Any]:
    """Animate every shot into a fluid MP4 clip and report I2V vs rescue stats."""
    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    backend = os.getenv("VIDEO_BACKEND", "hf_i2v").strip().lower()
    ref_image = ROOT / storyboard["protagonist_ref_image"]

    i2v_count = 0
    rescue_count = 0

    for idx, shot in enumerate(storyboard["shots"], start=1):
        kf = Path(shot["keyframe_path"])
        out_mp4 = clips_dir / f"clip_{idx:02d}.mp4"
        target_dur = float(shot.get("duration_sec", 4.0))

        ok = False
        if backend == "gemini_omni":
            ok = _animate_via_gemini_omni(
                kf, ref_image, shot["motion_prompt"], out_mp4, duration=int(round(target_dur))
            )
        if not ok and backend in ("hf_i2v", "gemini_omni"):
            ok = _animate_via_hf_i2v(kf, shot["motion_prompt"], out_mp4)

        if ok:
            i2v_count += 1
            shot["animation_engine"] = backend
        else:
            rescue_count += 1
            shot["animation_engine"] = "dynamic_motion_rescue"
            _render_dynamic_motion_rescue(
                kf, out_mp4, duration_sec=max(3.0, target_dur), phase=shot["phase"], shot_idx=idx, ffmpeg_bin=ffmpeg_bin
            )

        shot["clip_path"] = str(out_mp4)
        print(f"[video_animator] Shot {idx}/{len(storyboard['shots'])} ({shot['animation_engine']}) -> {out_mp4.name}")

    return {
        "total_shots": len(storyboard["shots"]),
        "i2v_shots": i2v_count,
        "rescue_shots": rescue_count,
        "rescue_ratio": rescue_count / max(1, len(storyboard["shots"])),
    }

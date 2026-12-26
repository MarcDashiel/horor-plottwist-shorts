"""Scene Keyframe Generator: Locked Protagonist + Varied 2D Cartoon Locations (No Local GPU)."""

from __future__ import annotations

import base64
import os
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from agents.gemini_client import get_client

ROOT = Path(__file__).resolve().parent.parent

# Prioritized free Hugging Face Spaces for character-consistent / 2D cartoon image generation
HF_IMAGE_SPACES = [
    "black-forest-labs/FLUX.1-Kontext-Dev",
    "black-forest-labs/FLUX.1-schnell",
]


def _save_resized_9_16(img_path: Path, target_size: tuple[int, int] = (720, 1280)) -> Path:
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        # Center-crop to 9:16 then resize cleanly
        w, h = im.size
        target_ratio = target_size[0] / target_size[1]
        cur_ratio = w / h
        if cur_ratio > target_ratio:
            new_w = int(h * target_ratio)
            left = (w - new_w) // 2
            im = im.crop((left, 0, left + new_w, h))
        else:
            new_h = int(w / target_ratio)
            top = (h - new_h) // 2
            im = im.crop((0, top, w, top + new_h))
        im = im.resize(target_size, Image.Resampling.LANCZOS)
        im.save(img_path, format="PNG")
    return img_path


def _generate_via_gemini_paid(prompt: str, ref_image: Path, out_path: Path) -> bool:
    """Optional paid upgrade using gemini-nano-banana-2.1 with protagonist reference sheet."""
    try:
        client = get_client()
        ref_bytes = ref_image.read_bytes()
        interaction = client.interactions.create(
            model="gemini-nano-banana-2.1",
            input=[
                {
                    "type": "image",
                    "data": base64.b64encode(ref_bytes).decode("ascii"),
                    "mime_type": "image/png",
                },
                {
                    "type": "text",
                    "text": (
                        "Keep the EXACT same 2D cartoon character design, face, outfit, and bold black "
                        "outline style from the reference sheet image. Generate a single 9:16 vertical "
                        f"animated frame (no grid, no text labels): {prompt}"
                    ),
                },
            ],
            generation_config={"image_config": {"aspect_ratio": "9:16"}},
        )
        for out in getattr(interaction, "outputs", []) or []:
            if getattr(out, "type", "") == "image" and getattr(out, "data", None):
                out_path.write_bytes(base64.b64decode(out.data))
                _save_resized_9_16(out_path)
                return True
    except Exception as exc:
        print(f"[scene_generator] gemini_paid failed: {exc}")
    return False


def _generate_via_hf_gradio(prompt: str, ref_image: Path, out_path: Path) -> bool:
    """Free cloud image generation via Hugging Face ZeroGPU Spaces (gradio_client)."""
    hf_token = os.getenv("HF_TOKEN", "").strip() or None
    try:
        from gradio_client import Client, handle_file
    except Exception:
        return False

    for space_id in HF_IMAGE_SPACES:
        try:
            client = Client(space_id, token=hf_token)
            if "Kontext" in space_id and ref_image.exists():
                result = client.predict(
                    input_image=handle_file(str(ref_image)),
                    prompt=f"Using the exact same 2D cartoon character from the reference sheet, draw a single full-frame 9:16 scene (no grid, no text): {prompt}",
                    api_name="/infer",
                )
            else:
                result = client.predict(
                    prompt=prompt,
                    seed=0,
                    randomize_seed=True,
                    width=720,
                    height=1280,
                    num_inference_steps=4,
                    api_name="/infer",
                )
            src = result[0] if isinstance(result, (list, tuple)) else result
            if isinstance(src, dict):
                src = src.get("path") or src.get("url")
            if src and Path(str(src)).exists():
                out_path.write_bytes(Path(str(src)).read_bytes())
                _save_resized_9_16(out_path)
                return True
        except Exception as exc:
            print(f"[scene_generator] HF space {space_id} skipped: {exc}")
    return False


def _generate_via_hf_inference(prompt: str, out_path: Path) -> bool:
    """Free Hugging Face Serverless Inference API (separate quota from ZeroGPU Spaces)."""
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        return False
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    try:
        resp = requests.post(
            url,
            headers={"Authorization": f"Bearer {hf_token}", "Content-Type": "application/json"},
            json={"inputs": prompt[:800]},
            timeout=45,
        )
        if resp.status_code == 200 and len(resp.content) > 15_000:
            out_path.write_bytes(resp.content)
            _save_resized_9_16(out_path)
            return True
        print(f"[scene_generator] HF Inference status {resp.status_code}: {resp.text[:120]}")
    except Exception as exc:
        print(f"[scene_generator] HF Inference error: {exc}")
    return False


def _generate_via_pollinations(prompt: str, out_path: Path, seed: int) -> bool:
    """Zero-auth free cloud fallback via Pollinations endpoint."""
    short_prompt = prompt[:500]
    encoded = urllib.parse.quote(short_prompt, safe="")
    for model in ("flux", "turbo"):
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width=720&height=1280&model={model}&nologo=true&seed={seed}"
        )
        for attempt in range(2):
            try:
                resp = requests.get(url, timeout=35)
                if resp.status_code == 200 and len(resp.content) > 15_000:
                    out_path.write_bytes(resp.content)
                    _save_resized_9_16(out_path)
                    time.sleep(2.0)
                    return True
                print(f"[scene_generator] Pollinations({model}) status {resp.status_code}")
            except Exception as exc:
                print(f"[scene_generator] Pollinations({model}) error: {exc}")
            time.sleep(2.0)
    return False


def generate_episode_keyframes(storyboard: dict[str, Any], work_dir: Path) -> list[Path]:
    """Generate one distinct 9:16 2D cartoon keyframe per shot (resumable)."""
    frames_dir = work_dir / "keyframes"
    frames_dir.mkdir(parents=True, exist_ok=True)

    backend = os.getenv("IMAGE_BACKEND", "hf_free").strip().lower()
    ref_image = ROOT / storyboard["protagonist_ref_image"]
    style_dna = storyboard["style_dna"]
    char_dna = storyboard["protagonist_visual_prompt"]

    hf_exhausted = False
    paths: list[Path] = []
    for idx, shot in enumerate(storyboard["shots"], start=1):
        out_path = frames_dir / f"shot_{idx:02d}.png"
        if out_path.exists() and out_path.stat().st_size > 15_000:
            shot["keyframe_path"] = str(out_path)
            paths.append(out_path)
            print(f"[scene_generator] Shot {idx}/{len(storyboard['shots'])} cached -> {out_path.name}")
            continue

        full_prompt = (
            f"{style_dna} Vertical 9:16 frame, single scene (no split panels, no text, no captions). "
            f"Main character: {char_dna}. "
            f"Scene: {shot['scene_prompt']}. "
            f"Location: {shot['location']}. Camera: {shot['camera_angle']}. "
            f"Lighting: {shot['lighting_mood']}. Expression: {shot['character_expression']}."
        )

        ok = False
        if backend == "gemini_paid":
            ok = _generate_via_gemini_paid(full_prompt, ref_image, out_path)
        if not ok:
            ok = _generate_via_hf_inference(full_prompt, out_path)
        if not ok and not hf_exhausted:
            ok = _generate_via_hf_gradio(full_prompt, ref_image, out_path)
            if not ok:
                hf_exhausted = True
        if not ok:
            ok = _generate_via_pollinations(full_prompt, out_path, seed=1000 + idx * 37)
        if not ok:
            raise RuntimeError(f"Failed to generate keyframe for shot {idx}")

        shot["keyframe_path"] = str(out_path)
        paths.append(out_path)
        print(f"[scene_generator] Shot {idx}/{len(storyboard['shots'])} ready -> {out_path.name}")
    return paths

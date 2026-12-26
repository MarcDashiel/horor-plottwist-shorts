"""100% Laptop-Free Daily Cloud Orchestrator for Horor Plot Twist Shorts."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.align_captions import align_voiceover_and_captions
from agents.audio_engine import generate_episode_voiceover
from agents.performance_tracker import sync_youtube_performance
from agents.qa_checker import run_qa_gate
from agents.scene_generator import generate_episode_keyframes
from agents.sound_designer import build_mixed_audio
from agents.story_director import auto_refill_stories, build_episode_storyboard
from agents.tiktok_uploader import upload_tiktok_draft
from agents.video_animator import animate_episode_shots
from agents.video_composer import compose_final_short
from agents.youtube_uploader import upload_youtube_short

STATE_PATH = ROOT / "data" / "state.json"
EPISODES_PATH = ROOT / "data" / "episodes.json"
OUTPUT_DIR = ROOT / "output"

# Tomorrow's GMT+8 publish slots (quality-first 2 Shorts/day)
PUBLISH_SLOTS_GMT8 = ["12:00:00+08:00", "19:00:00+08:00", "09:00:00+08:00", "21:00:00+08:00"]


def _resolve_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _tomorrow_slot_iso(slot_index: int) -> str:
    tz = dt.timezone(dt.timedelta(hours=8))
    tomorrow = (dt.datetime.now(tz) + dt.timedelta(days=1)).date()
    slot = PUBLISH_SLOTS_GMT8[slot_index % len(PUBLISH_SLOTS_GMT8)]
    return f"{tomorrow.isoformat()}T{slot}"


def run_single_episode(
    episode_seed: dict[str, Any],
    slot_index: int,
    skip_upload: bool = False,
) -> dict[str, Any]:
    slug = episode_seed["slug"]
    work_dir = OUTPUT_DIR / slug
    work_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = _resolve_ffmpeg()

    print(f"\n=== [1/8] Story Director: {slug} ({episode_seed['setting_type'].upper()}) ===")
    storyboard = build_episode_storyboard(episode_seed)
    (work_dir / "storyboard.json").write_text(
        json.dumps(storyboard, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== [2/8] 2-Pass Expressive Voiceover (Gemini 3.8 TTS) ===")
    vo_meta = generate_episode_voiceover(storyboard, work_dir)

    print("=== [3/8] Exact Word-Timestamp Alignment (gemini-transcribe-1) ===")
    alignment = align_voiceover_and_captions(storyboard, vo_meta)

    print("=== [4/8] Locked-Character Scene Keyframes ===")
    generate_episode_keyframes(storyboard, work_dir)

    print("=== [5/8] Fluid Cloud AI Video Animation (I2V) ===")
    anim_stats = animate_episode_shots(storyboard, work_dir, ffmpeg_bin=ffmpeg_bin)

    print("=== [6/8] 2-Phase Horror -> Comedy Soundscape ===")
    mixed_audio = build_mixed_audio(vo_meta, work_dir, ffmpeg_bin=ffmpeg_bin)

    print("=== [7/8] Audio-First Video Composition + Viral Pop Subtitles ===")
    final_mp4 = work_dir / f"{slug}.mp4"
    compose_final_short(storyboard, alignment, mixed_audio, final_mp4, work_dir, ffmpeg_bin=ffmpeg_bin)

    print("=== [8/8] Mandatory Multimodal QA Gate ===")
    qa = run_qa_gate(final_mp4, storyboard, vo_meta, alignment, anim_stats, work_dir, ffmpeg_bin=ffmpeg_bin)
    (work_dir / "qa_report.json").write_text(
        json.dumps(qa, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[QA] Verdict: {qa['verdict']} | Motion={qa['motion_energy']} | Distinct={qa['distinct_shots']}")
    if qa["verdict"] != "PASS":
        raise RuntimeError(f"QA Gate BLOCKED upload for {slug}: {qa['reasons']}")

    yt_id = None
    tt_id = None
    publish_at = _tomorrow_slot_iso(slot_index)

    if not skip_upload:
        if (ROOT / "secrets" / "youtube_token.json").exists():
            yt_id = upload_youtube_short(
                video_path=final_mp4,
                title=storyboard["title"],
                description=storyboard["description"],
                tags=["hororkomedi", "plottwist", "animasi", "shorts", storyboard["protagonist_name"].lower()],
                publish_at_iso=publish_at,
            )
            print(f"[YouTube] Scheduled {yt_id} for {publish_at}")
        else:
            print("[YouTube] secrets/youtube_token.json not found; skipping YouTube upload.")

        if (ROOT / "secrets" / "tiktok_credentials.json").exists():
            try:
                tt_id = upload_tiktok_draft(final_mp4)
                print(f"[TikTok] Uploaded draft publish_id={tt_id}")
            except Exception as exc:
                print(f"[TikTok] Upload warning (non-fatal): {exc}")
        else:
            print("[TikTok] secrets/tiktok_credentials.json not found; skipping TikTok upload.")

    return {
        "slug": slug,
        "setting_type": storyboard["setting_type"],
        "protagonist": storyboard["protagonist_id"],
        "horror_trope": storyboard.get("horror_trope", ""),
        "twist_archetype": storyboard.get("twist_archetype", ""),
        "youtube_id": yt_id,
        "tiktok_publish_id": tt_id,
        "publish_at": publish_at,
        "output_mp4": str(final_mp4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2, help="Number of Shorts to generate (default: 2)")
    parser.add_argument("--skip-upload", action="store_true", help="Render & QA only without uploading")
    args = parser.parse_args()

    # Sync YouTube Analytics & update Hit-Streak winning recipes
    sync_youtube_performance()

    # Ensure episode queue always has >= 5 fresh kota/desa ideas
    episodes = auto_refill_stories(min_pending=5)
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    processed = set(state.get("processed_slugs", []))

    pending = [e for e in episodes if e.get("status") == "pending" and e["slug"] not in processed]
    batch = pending[: args.count]

    produced = 0
    for idx, ep in enumerate(batch):
        try:
            result = run_single_episode(ep, slot_index=idx, skip_upload=args.skip_upload)
            ep["status"] = "done"
            state["processed_slugs"].append(ep["slug"])
            state["total_published"] = int(state.get("total_published", 0)) + 1
            state["history"].append(result)
            state["last_run_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            produced += 1
        except Exception as exc:
            print(f"[ERROR] Episode {ep['slug']} failed: {exc}")
            ep["status"] = "failed"
            ep["last_error"] = str(exc)

    EPISODES_PATH.write_text(json.dumps(episodes, indent=2, ensure_ascii=False), encoding="utf-8")
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBatch complete: {produced}/{len(batch)} Shorts passed QA.")


if __name__ == "__main__":
    main()

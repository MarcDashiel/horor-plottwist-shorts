"""YouTube Analytics Hit-Streak Optimizer (Implements evaluation.mp4 Steps 4 & 5)."""

from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

ROOT = Path(__file__).resolve().parent.parent
TOKEN_PATH = ROOT / "secrets" / "youtube_token.json"
STATE_PATH = ROOT / "data" / "state.json"
RECIPES_PATH = ROOT / "data" / "winning_recipes.json"
REPORT_PATH = ROOT / "data" / "performance_report.md"


def sync_youtube_performance() -> dict[str, Any]:
    """Fetch last 20 Shorts views, compute median baseline, flag 3x Hits, update winning_recipes.json."""
    if not TOKEN_PATH.exists():
        print("[performance_tracker] No YouTube token found; skipping analytics sync.")
        return {}

    try:
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH))
        yt = build("youtube", "v3", credentials=creds)

        ch_resp = yt.channels().list(part="contentDetails", mine=True).execute()
        items = ch_resp.get("items", [])
        if not items:
            return {}
        uploads_pl = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]

        pl_resp = yt.playlistItems().list(
            part="contentDetails", playlistId=uploads_pl, maxResults=20
        ).execute()
        vid_ids = [it["contentDetails"]["videoId"] for it in pl_resp.get("items", [])]
        if not vid_ids:
            return {}

        stats_resp = yt.videos().list(part="snippet,statistics", id=",".join(vid_ids)).execute()
        videos = []
        for v in stats_resp.get("items", []):
            views = int(v.get("statistics", {}).get("viewCount", 0))
            videos.append(
                {
                    "video_id": v["id"],
                    "title": v["snippet"]["title"],
                    "views": views,
                }
            )
    except Exception as exc:
        print(f"[performance_tracker] Analytics sync skipped: {exc}")
        return {}

    if not videos:
        return {}

    views_list = [v["views"] for v in videos]
    median_views = float(statistics.median(views_list))
    hit_threshold = max(3000.0, median_views * 3.0)
    hits = [v for v in videos if v["views"] >= hit_threshold]

    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    history_by_id = {h.get("youtube_id"): h for h in state.get("history", []) if h.get("youtube_id")}

    winning_recipes = []
    for h in sorted(hits, key=lambda x: x["views"], reverse=True)[:5]:
        meta = history_by_id.get(h["video_id"], {})
        winning_recipes.append(
            {
                "video_id": h["video_id"],
                "title": h["title"],
                "views": h["views"],
                "setting_type": meta.get("setting_type", "kota"),
                "horror_trope": meta.get("horror_trope", ""),
                "twist_archetype": meta.get("twist_archetype", ""),
            }
        )

    recipes_data = {
        "median_views": median_views,
        "hit_threshold": hit_threshold,
        "active_streak_remaining": 5 if winning_recipes else 0,
        "winning_recipes": winning_recipes,
        "last_synced_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    RECIPES_PATH.write_text(json.dumps(recipes_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write human-readable report & Pivot Alert if 25+ videos with zero hits
    pivot_note = (
        "\n> **PIVOT ALERT:** 25+ Shorts published without a 3x Hit. Consider testing a sharper Frame-0 shock hook or new twist archetype.\n"
        if len(state.get("history", [])) >= 25 and not winning_recipes
        else ""
    )
    report = (
        f"# Channel Performance Report\n\n"
        f"- **Last Synced (UTC):** {recipes_data['last_synced_utc']}\n"
        f"- **Sampled Shorts:** {len(videos)}\n"
        f"- **Channel Median Baseline:** {int(median_views):,} views\n"
        f"- **3x Hit Threshold:** {int(hit_threshold):,} views\n"
        f"- **Detected Hits:** {len(hits)}\n"
        f"{pivot_note}"
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    return recipes_data

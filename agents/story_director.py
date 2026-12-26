"""Story Director Agent: Indonesian Horror-to-Comedy Plot Twist 4-Act Storyboard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agents.gemini_client import extract_json_block, generate_text_with_fallback

ROOT = Path(__file__).resolve().parent.parent
BIBLE_PATH = ROOT / "assets" / "protagonist" / "character_bible.json"
EPISODES_PATH = ROOT / "data" / "episodes.json"
STATE_PATH = ROOT / "data" / "state.json"
RECIPES_PATH = ROOT / "data" / "winning_recipes.json"


def load_character_bible() -> dict[str, Any]:
    return json.loads(BIBLE_PATH.read_text(encoding="utf-8"))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "episode"


def auto_refill_stories(min_pending: int = 5) -> list[dict[str, Any]]:
    """Automatically brainstorm fresh kota/desa horror-to-comedy episodes when queue < min_pending."""
    episodes: list[dict[str, Any]] = json.loads(EPISODES_PATH.read_text(encoding="utf-8"))
    state: dict[str, Any] = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    recipes: dict[str, Any] = json.loads(RECIPES_PATH.read_text(encoding="utf-8"))

    pending = [e for e in episodes if e.get("status") == "pending"]
    if len(pending) >= min_pending:
        return episodes

    needed = max(6, min_pending - len(pending) + 2)
    used_slugs = set(state.get("processed_slugs", [])) | {e["slug"] for e in episodes}

    streak_hint = ""
    if recipes.get("active_streak_remaining", 0) > 0 and recipes.get("winning_recipes"):
        top_recipe = recipes["winning_recipes"][0]
        streak_hint = (
            f"\nWINNING HIT-STREAK RECIPE ACTIVE: Double down on this winning pattern "
            f"(setting_type={top_recipe.get('setting_type')}, trope={top_recipe.get('horror_trope')}, "
            f"twist_style={top_recipe.get('twist_archetype')}) with BRAND-NEW locations and punchlines!"
        )

    prompt = f"""Kamu adalah Creative Director kanal animasi YouTube Shorts & TikTok Indonesia bergenre HOROR -> PLOT TWIST KOMEDI NGAKAK.
Buat {needed} ide episode BARU yang 100% original, bergantian antara latar `kota` (karakter tetap: `bimo`, cowok muda anak kos/pekerja) dan latar `desa` (karakter tetap: `pak_slamet`, bapak-bapak tua desa pakai peci, sarung, senter).
{streak_hint}

Aturan WAJIB:
1. JANGAN mengulang slug berikut: {sorted(list(used_slugs))[-25:]}
2. Setiap ide harus punya suasana horor Indonesia yang relatable, pelan-pelan mencekam, lalu berakhir dengan plot twist absurd khas Indonesia yang BIKIN NGAKAK dan UNEXPECTED.
3. Kembalikan HANYA JSON array valid dengan format:
[
  {{
    "slug": "slug-unik-bahasa-indonesia",
    "setting_type": "kota" atau "desa",
    "protagonist": "bimo" (jika kota) atau "pak_slamet" (jika desa),
    "location_theme": "lokasi spesifik",
    "horror_trope": "elemen horor yang dibangun",
    "twist_premise": "plot twist lucu tak terduga",
    "status": "pending"
  }}
]"""

    raw, _ = generate_text_with_fallback(prompt)
    new_items = extract_json_block(raw)
    for item in new_items:
        slug = _slugify(item.get("slug", item.get("location_theme", "ep")))
        if slug in used_slugs:
            continue
        setting = "desa" if str(item.get("setting_type", "")).lower() == "desa" else "kota"
        episodes.append(
            {
                "slug": slug,
                "setting_type": setting,
                "protagonist": "pak_slamet" if setting == "desa" else "bimo",
                "location_theme": item["location_theme"],
                "horror_trope": item["horror_trope"],
                "twist_premise": item["twist_premise"],
                "status": "pending",
            }
        )
        used_slugs.add(slug)

    EPISODES_PATH.write_text(json.dumps(episodes, indent=2, ensure_ascii=False), encoding="utf-8")
    return episodes


def build_episode_storyboard(episode_seed: dict[str, Any]) -> dict[str, Any]:
    """Generate a tight 30-50s 4-Act Indonesian horror-to-comedy script & 10-shot visual storyboard."""
    bible = load_character_bible()
    setting_type = episode_seed.get("setting_type", "kota")
    protagonist = bible["protagonists"][setting_type]

    prompt = f"""Kamu adalah Sutradara & Penulis Naskah Animasi Shorts Indonesia terbaik.
Tulis naskah dan storyboard 10 shot untuk episode berikut:
- Latar: {setting_type.upper()} — {episode_seed['location_theme']}
- Karakter Utama Tetap: {protagonist['name']} ({protagonist['role']})
- Horor yang dibangun: {episode_seed['horror_trope']}
- Ending Plot Twist Kocak: {episode_seed['twist_premise']}

ATURAN RETENSI & NARASI (WAJIB):
1. Bahasa Indonesia lisan sehari-hari yang SUPER NATURAL, mengalir, merinding di awal, lalu nyelekit kocak di akhir. BUKAN bahasa baku/kaku!
2. Total durasi target 32–48 detik (sekitar 85–125 kata). JANGAN bertele-tele dan JANGAN ada outro "jangan lupa subscribe/cek profil".
3. Shot 1 (0–2.5 detik, Cold-Open Hook): Langsung masuk ke momen visual paling aneh/mencekam (harus bikin penonton berhenti scroll BAHKAN TANPA SUARA).
4. Shot 2–8 (Slow-Burn Horror): Bangun ketegangan pelan-pelan dengan Rule of Three. Latar tempat & sudut kamera WAJIB BERVARIASI tiap shot (jangan statis di satu ruangan/sudut!).
5. Shot 9 (Plot Twist Reveal): Hard cut! Suasana berubah terang/kocak, twist absurd terungkap.
6. Shot 10 (Punchline Reaction): Reaksi wajah deadpan/facepalm {protagonist['name']} + kalimat penutup singkat yang bikin ngakak, lalu langsung selesai.
7. Pada `narration`, boleh pakai inline tag vokal bahasa Inggris HANYA `<short pause>`, `<long pause>`, `<breath>`, `<gasp>`, `<chuckle>`, `<laugh>`. DILARANG keras menaruh `[sfx]` atau `(catatan)` di dalam `narration`.

Kembalikan HANYA JSON object valid dengan struktur:
{{
  "slug": "{episode_seed['slug']}",
  "setting_type": "{setting_type}",
  "protagonist_id": "{protagonist['id']}",
  "protagonist_name": "{protagonist['name']}",
  "title": "Judul pendek bikin penasaran + 3 hashtag (#hororkomedi #plottwist #animasi)",
  "description": "Deskripsi singkat 2 kalimat bahasa Indonesia + hashtag",
  "horror_trope": "{episode_seed['horror_trope']}",
  "twist_archetype": "kategori singkat twist (misal: kucing-oren / tetangga-random / salah-paham-teknologi)",
  "shots": [
    {{
      "shot_id": 1,
      "act": "hook" | "setup" | "escalation" | "climax" | "twist" | "punchline",
      "phase": "horror" | "comedy",
      "narration": "Kalimat narasi bahasa Indonesia natural untuk shot ini",
      "tts_style": "arahan emosi singkat bahasa Inggris untuk TTS (misal: whispered urgently, tense)",
      "location": "lokasi spesifik yang jelas berbeda/bergeser dari shot sebelumnya",
      "camera_angle": "wide establishing | over-the-shoulder | dutch-angle closeup | flashlight POV | low-angle silhouette | extreme closeup | medium reaction",
      "lighting_mood": "cold moonlit horror blue-indigo shadows | dim flickering lamp | sudden warm bright comedy daylight",
      "character_expression": "terrified wide-eyed | nervous squinting | frozen panic | deadpan facepalm",
      "scene_prompt": "Detailed English 2D cartoon scene description featuring {protagonist['name']} in this exact location, pose, expression, and lighting. Bold black outlines, expressive cartoon style.",
      "motion_prompt": "Concise English I2V motion prompt describing fluid movement (e.g. eyes darting nervously, flashlight beam trembling, shadow creeping across wall, camera slowly pushing in).",
      "sfx_cue": "none | knock_3x | door_creak | footsteps | heartbeat | eerie_riser | gasp_sting | vinyl_scratch | comedic_boing | cat_meow | bruh_boom"
    }}
  ]
}}"""

    raw, model_used = generate_text_with_fallback(prompt)
    storyboard = extract_json_block(raw)
    storyboard["story_model_used"] = model_used
    storyboard["protagonist_ref_image"] = protagonist["ref_image"]
    storyboard["protagonist_visual_prompt"] = protagonist["visual_prompt"]
    storyboard["style_dna"] = bible["style_dna"]
    return storyboard

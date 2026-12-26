"""Story Director v4: Genuine 60-75s Slow-Burn Indonesian Psychological Horror -> Deadpan Comedy Twist."""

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

ALLOWED_SCENES = [
    "kost_bedroom_dark",
    "kost_window_closeup",
    "kost_exterior_rain",
    "kost_corridor_flicker",
    "kost_curtain_reveal",
    "village_banana_grove",
    "village_porch_night",
    "village_well_backyard",
    "village_pos_ronda",
    "twist_cat_clothesline",
    "twist_bright_reveal",
]

ALLOWED_ACTIONS = [
    "idle_nervous",
    "look_around_scared",
    "walk_cautious",
    "shine_flashlight",
    "tremble_sweat",
    "reach_curtain",
    "yank_curtain",
    "recoil_terrified",
    "stare_frozen",
    "deadpan_facepalm",
    "sigh_relieved",
]

ALLOWED_CAMERAS = [
    "wide_establishing",
    "medium_shot",
    "closeup_face",
    "extreme_closeup_eyes",
    "over_the_shoulder",
    "dutch_tilt_tension",
    "low_angle_dread",
    "reveal_snap_zoom",
]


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

    prompt = f"""Kamu adalah penulis cerita horor-komedi terbaik di Indonesia (sekelas thread horor viral Twitter/X yang mencekam tapi ending-nya deadpan ngakak).
Buat {needed} ide episode BARU yang 100% original, bergantian antara latar `kota` (karakter tetap: `bimo`) dan latar `desa` (karakter tetap: `pak_slamet`).
{streak_hint}

Aturan WAJIB:
1. JANGAN mengulang slug berikut: {sorted(list(used_slugs))[-25:]}
2. Horornya HARUS terasa nyata, psikologis, sunyi, dan masuk akal dulu (bukan kartun klise).
3. Ending plot twist-nya HARUS cerdas, masuk akal kalau dipikir ulang, deadpan, dan bikin ngakak (BUKAN humor garing/cringe).
4. Kembalikan HANYA JSON array valid:
[
  {{
    "slug": "slug-unik",
    "setting_type": "kota" atau "desa",
    "protagonist": "bimo" atau "pak_slamet",
    "location_theme": "lokasi spesifik",
    "horror_trope": "fenomena horor mencekam yang realistis",
    "twist_premise": "plot twist cerdas & bikin ngakak",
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
    """Generate a rich 60-75s (170-210 words, 14 shots) chilling horror -> deadpan comedy storyboard."""
    bible = load_character_bible()
    setting_type = episode_seed.get("setting_type", "kota")
    protagonist = bible["protagonists"][setting_type]

    prompt = f"""Kamu adalah Penulis Naskah & Sutradara Horor Psikologis Indonesia (gaya penceritaan serius seperti podcast horor Lentera Malam / Kisah Tanah Jawa yang bikin bulu kuduk berdiri — BUKAN gaya anak-anak/cringe), namun di 12 detik terakhir berbelok tajam jadi plot twist deadpan komedi yang cerdas dan tak terduga.

DETAIL EPISODE:
- Latar: {setting_type.upper()} — {episode_seed['location_theme']}
- Karakter Utama Tetap: {protagonist['name']} ({protagonist['role']})
- Teror Horor: {episode_seed['horror_trope']}
- Plot Twist Akhir: {episode_seed['twist_premise']}

ATURAN KUALITAS CERITA (WAJIB DIPATUHI 100%):
1. **DURASI MINIMAL 60–80 DETIK:** Tulis TOTAL **125 sampai 155 kata** bahasa Indonesia lisan yang hidup, mengalir, dan natural, terbagi rapi ke dalam **14 shot** (rata-rata 9–12 kata per shot — dengan intonasi horor pelan dan jeda tegang, ini pas berdurasi 62–78 detik). JANGAN terlalu pendek dan JANGAN bertele-tele!
2. **DILARANG KERAS CRINGE / KLISE:**
   - DILARANG menulis kata-kata murahan seperti: "jeng jeng", "eh anying", "hii serem", "jangan-jangan arwah penasaran", "taraaa", "halo guys", "subscribe", atau "cek profil".
   - Buat ketegangan horornya **SERIUS, SUNYI, DETAIL, dan BIKIN MERINDING BENERAN** selama 11 shot pertama (sekitar 50–55 detik): sebutkan jam spesifik (misal jam 02.17 pagi), detail sensorik (suara hujan di seng, bau lembap, lampu lorong berkedip, irama ketukan yang tidak manusiawi, bayangan bergerak saat napas ditahan, bulu kuduk berdiri, jantung berdegup keras).
   - Gunakan sudut pandang orang ketiga yang intim dan sinematik tentang {protagonist['name']}, sehingga penonton merasa ikut berada di ruangan yang sama.
3. **STRUKTUR 14 SHOT:**
   - **Shot 1 (Cold-Open Hook — Sound-Off Visual Shock):** Langsung lempar penonton ke detik paling aneh dan bikin merinding tanpa basa-basi.
   - **Shot 2–4 (Membangun Atmosfer Lokal & Keresahan):** Perlihatkan kondisi lokasi yang sunyi, sepi, dan mustahil ada orang di sana.
   - **Shot 5–9 (Eskalasi Horor Pelan-Pelan — Rule of Three):** Teror makin intens: suara makin dekat → bayangan terlihat jelas di balik kaca/kabut → lampu berkedip → napas {protagonist['name']} memburu dan keringat dingin menetes.
   - **Shot 10–11 (Puncak Ketegangan / False Climax):** {protagonist['name']} memberanikan diri melangkah mendekat, tangannya gemetar memegang gorden/senter, menahan napas, menarik kuat-kuat... (ketegangan 100% memuncak!).
   - **Shot 12–13 (The Deadpan Plot Twist Reveal — phase="comedy"):** Hening sejenak, lalu realitas absurd yang super relatable terungkap dengan penyampaian santai/deadpan (bukan teriak-teriak alay!).
   - **Shot 14 (Deadpan Punchline & Hard Cut — phase="comedy"):** Reaksi pasrah / facepalm {protagonist['name']} + 1 kalimat penutup nyelekit yang bikin penonton langsung ngakak & replay, lalu SELESAI.
4. **VARIASI LATAR & AKSI:** Setiap shot WAJIB mengganti `scene_id`, `camera_angle`, atau `character_action` agar visual selalu dinamis dan hidup (tidak statis di satu tempat/sudut!).
5. Pada `narration`, boleh pakai inline tag vokal HANYA `<short pause>`, `<long pause>`, `<breath>`, `<gasp>`, `<sigh>`, `<chuckle>`. DILARANG ada `[kurung siku]` atau `(tanda kurung)` di `narration`.

PILIHAN `scene_id` WAJIB DARI DAFTAR INI: {ALLOWED_SCENES}
PILIHAN `character_action` WAJIB DARI DAFTAR INI: {ALLOWED_ACTIONS}
PILIHAN `camera_angle` WAJIB DARI DAFTAR INI: {ALLOWED_CAMERAS}

Kembalikan HANYA JSON object valid:
{{
  "slug": "{episode_seed['slug']}",
  "setting_type": "{setting_type}",
  "protagonist_id": "{protagonist['id']}",
  "protagonist_name": "{protagonist['name']}",
  "title": "Judul pendek horor bikin penasaran + 3 hashtag (#hororkomedi #plottwist #animasi)",
  "description": "Deskripsi singkat 2 kalimat + hashtag",
  "horror_trope": "{episode_seed['horror_trope']}",
  "twist_archetype": "kategori singkat twist",
  "twist_prop": "cat_clothesline | banner_ghost | gallon_ob | phone_sinetron | face_mask_neighbor | sleeping_rt",
  "shots": [
    {{
      "shot_id": 1,
      "act": "hook" | "setup" | "escalation" | "climax" | "twist" | "punchline",
      "phase": "horror" | "comedy",
      "narration": "Kalimat narasi natural 12-18 kata bahasa Indonesia",
      "scene_id": "salah satu dari ALLOWED_SCENES",
      "camera_angle": "salah satu dari ALLOWED_CAMERAS",
      "character_action": "salah satu dari ALLOWED_ACTIONS",
      "character_visible": true,
      "has_shadow_entity": false,
      "lightning_flash": false,
      "rain_intensity": 0.6,
      "sfx_cue": "none | knock_3x | door_creak | footsteps | heartbeat | eerie_riser | thunder_crack | vinyl_scratch | comedic_boing | cat_meow | bruh_boom"
    }}
  ]
}}"""

    raw, model_used = generate_text_with_fallback(prompt)
    storyboard = extract_json_block(raw)
    storyboard["story_model_used"] = model_used
    storyboard["protagonist_ref_image"] = protagonist["ref_image"]
    storyboard["protagonist_visual_prompt"] = protagonist["visual_prompt"]
    storyboard["style_dna"] = bible["style_dna"]

    # Sanitize shot enum values safely
    for s in storyboard.get("shots", []):
        if s.get("scene_id") not in ALLOWED_SCENES:
            s["scene_id"] = "kost_bedroom_dark" if setting_type == "kota" else "village_porch_night"
        if s.get("character_action") not in ALLOWED_ACTIONS:
            s["character_action"] = "idle_nervous" if s.get("phase") == "horror" else "deadpan_facepalm"
        if s.get("camera_angle") not in ALLOWED_CAMERAS:
            s["camera_angle"] = "medium_shot"

    return storyboard

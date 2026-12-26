"""Story Director v6: Multi-Character Living Indonesian Horror-to-Comedy Storytelling (Kota & Desa)."""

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
    # Kota scenes
    "kost_desk_studying",
    "kost_bedroom_dark",
    "kost_bed_phone",
    "kost_door_corridor",
    "kost_exterior_rain",
    "kost_window_closeup",
    "kost_curtain_reveal",
    "twist_cat_clothesline",
    "twist_bimo_cat_reaction",
    # Desa scenes (rich outdoor & indoor village variety!)
    "warung_kopi_malam",
    "jalan_desa_gelap",
    "sawah_malam_kabut",
    "jembatan_sungai_kabut",
    "kebun_pisang_malam",
    "pos_ronda_desa",
    "twist_desa_reveal",
]

ALLOWED_ACTIONS = [
    "typing_laptop",
    "freeze_at_desk",
    "scroll_phone_bed",
    "peek_open_door",
    "walk_across_room",
    "hold_broom_ready",
    "chat_warung_kopi",
    "walk_village_path",
    "shine_flashlight",
    "point_scared",
    "tremble_sweat",
    "reach_curtain",
    "yank_curtain",
    "recoil_terrified",
    "drop_broom_deadpan",
    "deadpan_facepalm",
]

ALLOWED_CAMERAS = [
    "wide_establishing",
    "medium_shot",
    "closeup_face",
    "over_the_shoulder",
    "dutch_tilt_tension",
    "low_angle_dread",
    "reveal_snap_zoom",
]

ALLOWED_CAST = ["bimo", "pak_slamet", "kang_ujang", "bu_yanti", "pak_rt"]


def load_character_bible() -> dict[str, Any]:
    return json.loads(BIBLE_PATH.read_text(encoding="utf-8"))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "episode"


def auto_refill_stories(min_pending: int = 5) -> list[dict[str, Any]]:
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

    prompt = f"""Kamu adalah penulis cerita animasi storytelling Indonesia.
Buat {needed} ide episode BARU yang 100% original, bergantian antara latar `kota` (karakter tetap: `bimo`) dan latar `desa` (karakter tetap: `pak_slamet` bersama warga desa seperti Kang Ujang, Bu Yanti, Pak RT).
{streak_hint}

Aturan WAJIB:
1. JANGAN mengulang slug berikut: {sorted(list(used_slugs))[-25:]}
2. Setiap cerita harus punya aktivitas nyata, perpindahan banyak lokasi, interaksi antar karakter, ketegangan horor pelan yang bikin merinding, lalu ending plot twist kocak!
3. Kembalikan HANYA JSON array valid:
[
  {{
    "slug": "slug-unik",
    "setting_type": "kota" atau "desa",
    "protagonist": "bimo" atau "pak_slamet",
    "location_theme": "lokasi spesifik",
    "horror_trope": "kejadian horor realistis",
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
    """Generate a rich, multi-character, multi-location 75-105s Indonesian horror-to-comedy story."""
    bible = load_character_bible()
    setting_type = episode_seed.get("setting_type", "desa")
    protagonist = bible["protagonists"][setting_type]

    if setting_type == "desa":
        cast_guide = """KARAKTER DESA YANG WAJIB BERINTERAKSI (GUNAKAN 3-4 KARAKTER!):
- `pak_slamet`: Tokoh utama tetap — bapak tua desa bijak tapi suka penasaran (peci hitam, sarung di bahu, senter jadul).
- `kang_ujang`: Teman ronda yang cerewet & penakut (kaos garis hijau, bawa kentongan bambu).
- `bu_yanti`: Pemilik warung kopi malam yang suka cerita rumor angker (kerudung merah marun, baju batik).
- `pak_rt`: Pak RT berkacamata yang sok berani / jadi sumber kelucuan di ending!

ALUR 14 SHOT DESA YANG HIDUP & BERVARIASI LATARNYA (WAJIB PAKAI SEMUA LATAR INI!):
- Shot 1-2 (`warung_kopi_malam`, cast `["pak_slamet", "kang_ujang", "bu_yanti"]`, action `chat_warung_kopi`): Mulai hangat & hidup! Jam 10 malam di warung kopi Bu Yanti, Pak Slamet & Kang Ujang lagi ngopi sambil dengerin Bu Yanti cerita serem soal sosok putih tinggi yang sering melambai di ujung kebun pisang dekat sungai!
- Shot 3-4 (`jalan_desa_gelap`, cast `["pak_slamet", "kang_ujang"]`, action `walk_village_path`): Selesai ngopi, Pak Slamet dan Kang Ujang jalan pulang berdua melewati jalan desa gelap sambil bawa senter. Kang Ujang udah mulai parnoan noleh kanan-kiri.
- Shot 5-6 (`sawah_malam_kabut`, cast `["pak_slamet", "kang_ujang"]`, action `shine_flashlight`): Mereka melintasi pematang **sawah berkabut** yang sunyi banget, cuma suara jangkrik & kunang-kunang. Tiba-tiba dari seberang sawah terdengar suara desisan panjang dan angin mendadak dingin!
- Shot 7-8 (`jembatan_sungai_kabut`, cast `["pak_slamet", "kang_ujang"]`, action `point_scared` / `tremble_sweat`, `has_shadow_entity=true`): Sampai di **jembatan kayu di atas sungai** yang airnya mengalir deras di bawah kabut, senter Pak Slamet kedip-kedip. Kang Ujang tiba-tiba nunjuk ketakutan ke ujung seberang jembatan — ada bayangan putih tinggi berdiri diam di tepi kebun pisang!
- Shot 9 (`pos_ronda_desa`, cast `["pak_slamet", "kang_ujang"]`, action `tremble_sweat`): Mereka sempat lari mundur sebentar ke **pos ronda kayu**, napas ngos-ngosan. Pak Slamet penasaran banget, dia bilang nggak mungkin dibiarin, warga bisa ketakutan — akhirnya Pak Slamet ngajak Kang Ujang balik ngecek pakai senter!
- Shot 10-12 (`kebun_pisang_malam`, cast `["pak_slamet", "kang_ujang"]`, action `walk_village_path` -> `shine_flashlight` -> `recoil_terrified`, `has_shadow_entity=true`, `lightning_flash=true`): Mereka jalan jinjit masuk ke **kebun pisang gelap**. Semakin dekat, sosok putih tinggi itu makin jelas melambai-lambai sambil mengeluarkan suara desisan aneh! Petir menyambar, Kang Ujang langsung sembunyi di belakang Pak Slamet. Pak Slamet memberanikan diri nyorot senter tepat ke wajah sosok putih itu!
- Shot 13-14 (`twist_desa_reveal`, phase="comedy", cast `["pak_slamet", "kang_ujang", "pak_rt"]`, action `deadpan_facepalm`): Begitu cahaya senter nyorot terang... ternyata bukan pocong! Itu cuma **spanduk caleg lama yang sobek nyangkut di tiang bambu ketiup angin**, sementara di bawahnya ada **kambing putih milik Pak RT** lagi asyik ngunyah ujung spanduk sambil ngeluarin suara ngorok/desisan, dan Pak RT sendiri muncul sambil ngos-ngosan nyari kambingnya yang kabur! Pak Slamet & Kang Ujang langsung tepok jidat pasrah dengan 1 kalimat penutup nyelekit yang bikin ngakak!"""
    else:
        cast_guide = """KARAKTER KOTA: `bimo` (tokoh utama tetap). Boleh hadirkan interaksi tetangga/teman di lorong atau telepon!
Pakai latar bervariasi: `kost_desk_studying`, `kost_exterior_rain`, `kost_door_corridor`, `kost_bed_phone`, `kost_window_closeup`, `kost_bedroom_dark`, `kost_curtain_reveal`, `twist_cat_clothesline`, `twist_bimo_cat_reaction`."""

    prompt = f"""Kamu adalah Sutradara Animasi Storytelling Indonesia (gaya ngobrol tongkrongan yang hidup, seru, bikin merinding beneran, lalu endingnya ngakak — BUKAN puisi, BUKAN monolog kaku!).

DETAIL EPISODE:
- Latar: {setting_type.upper()} — {episode_seed['location_theme']}
- Karakter Utama Tetap: {protagonist['name']}
- Teror Horor: {episode_seed['horror_trope']}
- Plot Twist Akhir: {episode_seed['twist_premise']}

{cast_guide}

ATURAN MUTLAK (WAJIB 100%):
1. **BAHASA NGOBROL HIDUP & BUKAN PUISI:** Dilarang keras memakai kata puitis/kaku ("kesunyian malam", "menuntut perhatian", "menyibak tirai", "jeng jeng", "arwah penasaran"). Pakai dialog singkat & narasi cerita yang mengalir seperti orang bercerita langsung!
2. **DURASI IDEAL 70–95 DETIK:** Tulis TOTAL **135–160 kata** bahasa Indonesia terbagi rapi dalam **14 shot** (rata-rata 9–12 kata per shot).
3. **MULTI-KARAKTER:** Di setiap shot, isi `cast` (array 1 sampai 3 karakter dari `{ALLOWED_CAST}` yang tampil bersama di layar!).
4. Pada `narration`, boleh pakai inline tag vokal HANYA `<short pause>`, `<long pause>`, `<breath>`, `<gasp>`, `<sigh>`, `<chuckle>`. DILARANG ada `[kurung]` atau `(tanda kurung)`.

PILIHAN `scene_id`: {ALLOWED_SCENES}
PILIHAN `character_action`: {ALLOWED_ACTIONS}
PILIHAN `camera_angle`: {ALLOWED_CAMERAS}

Kembalikan HANYA JSON object valid:
{{
  "slug": "{episode_seed['slug']}",
  "setting_type": "{setting_type}",
  "protagonist_id": "{protagonist['id']}",
  "protagonist_name": "{protagonist['name']}",
  "title": "Judul pendek bikin penasaran + 3 hashtag (#hororkomedi #plottwist #animasi)",
  "description": "Deskripsi singkat 2 kalimat + hashtag",
  "horror_trope": "{episode_seed['horror_trope']}",
  "twist_archetype": "kategori singkat twist",
  "shots": [
    {{
      "shot_id": 1,
      "act": "hook" | "setup" | "journey" | "escalation" | "climax" | "twist" | "punchline",
      "phase": "horror" | "comedy",
      "narration": "Kalimat cerita/dialog bahasa Indonesia natural (9-13 kata)",
      "scene_id": "salah satu dari ALLOWED_SCENES",
      "camera_angle": "salah satu dari ALLOWED_CAMERAS",
      "cast": ["pak_slamet", "kang_ujang"],
      "character_action": "salah satu dari ALLOWED_ACTIONS",
      "character_visible": true,
      "has_shadow_entity": false,
      "knock_ripple": false,
      "lightning_flash": false,
      "rain_intensity": 0.2,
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

    for s in storyboard.get("shots", []):
        if s.get("scene_id") not in ALLOWED_SCENES:
            s["scene_id"] = "warung_kopi_malam" if setting_type == "desa" else "kost_bedroom_dark"
        if s.get("character_action") not in ALLOWED_ACTIONS:
            s["character_action"] = "walk_village_path" if setting_type == "desa" else "typing_laptop"
        if s.get("camera_angle") not in ALLOWED_CAMERAS:
            s["camera_angle"] = "medium_shot"
        cast = [c for c in (s.get("cast") or [protagonist["id"]]) if c in ALLOWED_CAST]
        s["cast"] = cast[:3] if cast else [protagonist["id"]]

    return storyboard

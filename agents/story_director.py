"""Story Director v7: Casual Everyday Indonesian + Distinct Multi-Character Dialogue."""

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
    "kost_desk_studying",
    "kost_bedroom_dark",
    "kost_bed_phone",
    "kost_door_corridor",
    "kost_exterior_rain",
    "kost_window_closeup",
    "kost_curtain_reveal",
    "twist_cat_clothesline",
    "twist_bimo_cat_reaction",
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
ALLOWED_SPEAKERS = ["narrator", "bimo", "pak_slamet", "kang_ujang", "bu_yanti", "pak_rt"]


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

    prompt = f"""Kamu adalah penulis cerita animasi horor-komedi Indonesia gaya ngobrol santai.
Buat {needed} ide episode BARU bergantian `kota` (`bimo`) dan `desa` (`pak_slamet` + warga desa).
JANGAN ulang slug: {sorted(list(used_slugs))[-25:]}
Kembalikan HANYA JSON array valid:
[{{"slug":"...","setting_type":"kota|desa","protagonist":"bimo|pak_slamet","location_theme":"...","horror_trope":"...","twist_premise":"...","status":"pending"}}]"""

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
    """Generate a super-casual, lively, multi-voice Indonesian horror-to-comedy story (12 shots, 65-85s)."""
    bible = load_character_bible()
    setting_type = episode_seed.get("setting_type", "desa")
    protagonist = bible["protagonists"][setting_type]

    if setting_type == "desa":
        guide = """KARAKTER & PEMBAGIAN SUARA (TIAP KARAKTER PUNYA SUARA BEDA-BEDA!):
- `narrator`: Narator cerita santai & asik (suara ringan, bukan berat).
- `bu_yanti`: Suara ibu-ibu warung yang heboh tapi seru.
- `kang_ujang`: Suara cowok muda desa yang gampang panik & cerewet.
- `pak_slamet`: Suara bapak tua desa yang santai, kalem, tapi kepo.
- `pak_rt`: Suara bapak RT yang kaget/malu di akhir.

ALUR 12 SHOT DESA DENGAN DIALOG LANGSUNG ANTAR KARAKTER (WAJIB IKUTI!):
- Shot 1 (`warung_kopi_malam`, cast `["pak_slamet", "kang_ujang", "bu_yanti"]`, speaker `narrator`, action `chat_warung_kopi`): Pembuka santai jam 10 malem di warung Bu Yanti, Pak Slamet sama Kang Ujang lagi ngopi sambil makan gorengan.
- Shot 2 (`warung_kopi_malam`, cast `["pak_slamet", "kang_ujang", "bu_yanti"]`, speaker `bu_yanti`, action `chat_warung_kopi`): **Dialog langsung Bu Yanti** ngasih tau soal sosok putih tinggi yang sering melambai di kebun pisang dekat jembatan sungai.
- Shot 3 (`jalan_desa_gelap`, cast `["pak_slamet", "kang_ujang"]`, speaker `kang_ujang`, action `walk_village_path`): Pas jalan pulang lewat jalan desa gelap, **Dialog Kang Ujang** udah mulai parno ngajak balik aja.
- Shot 4 (`jalan_desa_gelap`, cast `["pak_slamet", "kang_ujang"]`, speaker `pak_slamet`, action `walk_village_path`): **Dialog Pak Slamet** nyantai nenangin Kang Ujang, bilang paling cuma gosip warga.
- Shot 5 (`sawah_malam_kabut`, cast `["pak_slamet", "kang_ujang"]`, speaker `narrator`, action `shine_flashlight`): Mereka lewat pematang **sawah berkabut** yang sepi banget, tiba-tiba angin dingin lewat dan terdengar suara desisan aneh dari seberang.
- Shot 6 (`sawah_malam_kabut`, cast `["pak_slamet", "kang_ujang"]`, speaker `kang_ujang`, action `tremble_sweat`): **Dialog Kang Ujang** berbisik panik denger suara itu makin jelas.
- Shot 7 (`jembatan_sungai_kabut`, cast `["pak_slamet", "kang_ujang"]`, speaker `narrator`, action `shine_flashlight`, `has_shadow_entity=true`): Sampai di **jembatan kayu atas sungai**, lampu senter Pak Slamet sempet kedip, dan di ujung kebun pisang kelihatan bayangan putih tinggi goyang-goyang!
- Shot 8 (`jembatan_sungai_kabut`, cast `["pak_slamet", "kang_ujang"]`, speaker `kang_ujang`, action `point_scared`, `has_shadow_entity=true`): **Dialog Kang Ujang** nunjuk-nunjuk panik ke arah sosok putih itu.
- Shot 9 (`pos_ronda_desa`, cast `["pak_slamet", "kang_ujang"]`, speaker `pak_slamet`, action `tremble_sweat`): Mereka sempet minggir ke **pos ronda**, terus **Dialog Pak Slamet** nekat ngajak ngecek langsung biar warga gak ketakutan.
- Shot 10 (`kebun_pisang_malam`, cast `["pak_slamet", "kang_ujang"]`, speaker `narrator`, action `walk_village_path`, `has_shadow_entity=true`, `lightning_flash=true`): Mereka jalan pelan masuk **kebun pisang**, suara desisannya makin kenceng, petir nyamber, Pak Slamet langsung nyorot senter lurus ke sosok putih itu!
- Shot 11 (`twist_desa_reveal`, phase="comedy", cast `["pak_slamet", "kang_ujang", "pak_rt"]`, speaker `narrator`, action `deadpan_facepalm`): Begitu kena senter... ternyata cuma spanduk caleg sobek nyangkut di bambu, terus di bawahnya ada kambing putih Pak RT lagi asik ngunyah ujung spanduk!
- Shot 12 (`twist_desa_reveal`, phase="comedy", cast `["pak_slamet", "kang_ujang", "pak_rt"]`, speaker `pak_rt`, action `deadpan_facepalm`): **Dialog kocak Pak RT** yang baru nyusul sambil cengengesan nyari kambingnya yang kabur, bikin Pak Slamet & Kang Ujang tepok jidat!"""
    else:
        guide = """Pakai `narrator` dan dialog langsung `bimo` secara bergantian dengan bahasa santai anak kos Jakarta/Indonesia!"""

    prompt = f"""Kamu adalah penulis skenario animasi storytelling Indonesia yang terkenal karena bahasanya **100% SANTAI, NATURAL, TIDAK BAKU, TIDAK KAKU, dan DIALOGNYA HIDUP**!

DETAIL EPISODE:
- Latar: {setting_type.upper()} — {episode_seed['location_theme']}
- Karakter Utama: {protagonist['name']}
- Teror: {episode_seed['horror_trope']}
- Plot Twist: {episode_seed['twist_premise']}

{guide}

ATURAN WAJIB BAHASA & GAYA (JANGAN DILANGGAR!):
1. **DILARANG KERAS BAHASA BAKU / KAKU / PUITIS!**
   - JANGAN pakai kata: "tersebut", "menyaksikan", "melangkah menuju", "ketakutan melanda", "hening mencekam", "suasana berubah drastis", "sosok misterius itu", "jeng jeng".
   - PAKAI bahasa ngobrol santai sehari-hari: "gak", "udah", "banget", "nih", "sih", "lho", "kok", "waduh", "eh beneran", "tau gak", "palingan", "lah".
2. **DIALOG LANGSUNG TANPA KUTIP ANEH:** Kalau `speaker` adalah karakter (bukan `narrator`), tulis langsung apa yang dia ucapkan (JANGAN tulis `Bu Yanti bilang: "..."` — langsung saja dialognya: `Eh Pak, hati-hati lho lewat kebun pisang, katanya sering ada yang melambai-lambai!`).
3. **PANJANG PAS (12 SHOT, TOTAL 130–160 KATA, DURASI ~65–85 DETIK):** Rata-rata 10–14 kata per shot supaya ritmenya enak, padat, gak ngebosenin!
4. Pada `narration`, boleh pakai tag vokal HANYA `<short pause>`, `<breath>`, `<gasp>`, `<chuckle>`. DILARANG `[kurung]` atau `(kurung)`.

PILIHAN `scene_id`: {ALLOWED_SCENES}
PILIHAN `character_action`: {ALLOWED_ACTIONS}
PILIHAN `camera_angle`: {ALLOWED_CAMERAS}
PILIHAN `speaker`: {ALLOWED_SPEAKERS}

Kembalikan HANYA JSON object valid:
{{
  "slug": "{episode_seed['slug']}",
  "setting_type": "{setting_type}",
  "protagonist_id": "{protagonist['id']}",
  "protagonist_name": "{protagonist['name']}",
  "title": "Judul pendek bikin penasaran + 3 hashtag (#hororkomedi #plottwist #animasi)",
  "description": "Deskripsi santai 2 kalimat + hashtag",
  "horror_trope": "{episode_seed['horror_trope']}",
  "twist_archetype": "kategori singkat twist",
  "shots": [
    {{
      "shot_id": 1,
      "act": "hook" | "setup" | "journey" | "escalation" | "climax" | "twist" | "punchline",
      "phase": "horror" | "comedy",
      "speaker": "narrator | pak_slamet | kang_ujang | bu_yanti | pak_rt | bimo",
      "narration": "Kalimat santai bahasa Indonesia sehari-hari (10-14 kata)",
      "scene_id": "salah satu dari ALLOWED_SCENES",
      "camera_angle": "salah satu dari ALLOWED_CAMERAS",
      "cast": ["pak_slamet", "kang_ujang"],
      "character_action": "salah satu dari ALLOWED_ACTIONS",
      "character_visible": true,
      "has_shadow_entity": false,
      "knock_ripple": false,
      "lightning_flash": false,
      "rain_intensity": 0.15,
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
        if s.get("speaker") not in ALLOWED_SPEAKERS:
            s["speaker"] = "narrator"

    return storyboard

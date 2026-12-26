"""Story Director v5: Active, Living, Non-Poetic 75-95s Indonesian Horror-to-Comedy Storytelling."""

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
    "village_porch_night",
    "village_banana_grove",
    "village_pos_ronda",
    "twist_cat_clothesline",
    "twist_bimo_cat_reaction",
]

ALLOWED_ACTIONS = [
    "typing_laptop",
    "freeze_at_desk",
    "scroll_phone_bed",
    "peek_open_door",
    "walk_across_room",
    "hold_broom_ready",
    "shine_flashlight",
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

    prompt = f"""Kamu adalah penulis cerita animasi storytelling Indonesia (sekelas kisah nyata horor-komedi yang seru didengar di tongkrongan).
Buat {needed} ide episode BARU yang 100% original, bergantian antara latar `kota` (karakter tetap: `bimo`) dan latar `desa` (karakter tetap: `pak_slamet`).
{streak_hint}

Aturan WAJIB:
1. JANGAN mengulang slug berikut: {sorted(list(used_slugs))[-25:]}
2. Karakter harus melakukan aktivitas nyata (misal: lagi ngerjain tugas di laptop, lagi masak mie, lagi ronda, lagi benerin motor) lalu diganggu kejadian horor yang bikin dia mengecek sana-sini sebelum akhirnya ketemu plot twist kocak!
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
    """Generate a living, active, non-poetic 75-95s (165-195 words, 14 action shots) horror-to-comedy story."""
    bible = load_character_bible()
    setting_type = episode_seed.get("setting_type", "kota")
    protagonist = bible["protagonists"][setting_type]

    prompt = f"""Kamu adalah Sutradara Animasi Storytelling Indonesia (gaya bercerita hidup seperti teman yang lagi cerita pengalaman nyata yang seru & mencekam, BUKAN puisi, BUKAN novel sastra, BUKAN monolog kaku!).

DETAIL EPISODE:
- Latar: {setting_type.upper()} — {episode_seed['location_theme']}
- Karakter Utama Tetap: {protagonist['name']} ({protagonist['role']})
- Teror Horor: {episode_seed['horror_trope']}
- Plot Twist Akhir: {episode_seed['twist_premise']}

ATURAN MUTLAK PENULISAN CERITA (WAJIB 100%):
1. **DILARANG KERAS GAYA PUISI / MONOLOG KAKU:**
   - JANGAN pernah memakai kalimat puitis/baku seperti: "menuntut perhatian", "kesunyian malam", "terasa dingin di kulit", "kain abu-abu", "menyibak tirai", "hening mencekam", "jeng jeng", "eh anying", "arwah penasaran".
   - Gunakan bahasa Indonesia **ngobrol yang hidup, konkret, dan penuh AKSI NYATA**! Ceritakan **apa yang sedang DILAKUKAN karakter** di setiap adegan (sebab → akibat → reaksi → aksi berikutnya!).
2. **ALUR 1 CERITA UTUH PANJANG (75–95 DETIK, TOTAL 155–185 KATA, 14 SHOT AKSI):**
   - **Shot 1 (Hook + Aktivitas Nyata):** Langsung buka saat {protagonist['name']} lagi beraktivitas normal (misal: lagi lembur ngetik tugas di laptop sambil makan mie jam 2 pagi) — TIBA-TIBA ada gangguan aneh (*tok, tok, tok* di kaca jendela belakangnya)! (`scene_id="kost_desk_studying"`, `character_action="typing_laptop"`)
   - **Shot 2 (Reaksi Kaget & Berhenti):** Tangannya langsung berhenti ngetik, badannya kaku, pelan-pelan nengok ke arah jendela. (`scene_id="kost_desk_studying"`, `character_action="freeze_at_desk"`)
   - **Shot 3 (Logika yang Bikin Merinding):** Awalnya dia pikir ranting pohon atau tetangga iseng — sampai dia sadar kamarnya di lantai tiga, luar jendela langsung jurang gang kosong, nggak ada balkon sama sekali! (`scene_id="kost_exterior_rain"`, `character_visible=false`)
   - **Shot 4 (Investigasi #1 — Cek Lorong):** Nggak tenang, {protagonist['name']} bangun dari kursinya, jalan pelan ke pintu kamar, terus buka pintu dikit buat ngintip lorong kos. (`scene_id="kost_door_corridor"`, `character_action="peek_open_door"`)
   - **Shot 5 (Lorong Kosong & Lampu Kedip):** Dia sempat manggil pelan *"Mas? Ada orang?"* tapi lorong gelap total, cuma lampu neon kedip-kedip dan semua pintu kamar tetangga tertutup rapat. (`scene_id="kost_door_corridor"`, `character_action="peek_open_door"`, `has_shadow_entity=false`)
   - **Shot 6 (Rasa Aman Palsu — Balik ke Kasur):** Dia nutup pintu, balik duduk di kasur sambil ngecek jam di HP — jam dua lewat dua puluh. Dia coba meyakinkan diri sendiri cuma salah denger. (`scene_id="kost_bed_phone"`, `character_action="scroll_phone_bed"`)
   - **Shot 7 (Eskalasi #2 — Ketukan Makin Keras!):** Baru aja mau narik selimut... *TOK! TOK! TOK!* Kali ini jauh lebih keras, sampe kaca jendelanya bergetar! (`scene_id="kost_window_closeup"`, `knock_ripple=true`, `sfx_cue="knock_3x"`, `character_visible=false`)
   - **Shot 8 (Eskalasi #3 — Bayangan & Mata Nyala!):** Pas dia noleh ke jendela, di balik gorden yang sedikit kebuka, kelihatan jelas ada bayangan hitam goyang-goyang dan dua mata nyala ngeliatin langsung ke arahnya! (`scene_id="kost_window_closeup"`, `has_shadow_entity=true`, `lightning_flash=true`, `sfx_cue="thunder_crack"`, `character_visible=false`)
   - **Shot 9 (Panik & Ambil Keputusan):** Jantungnya udah deg-degan nggak karuan, keringat dingin netes. Tapi daripada semalaman nggak bisa tidur karena ketakutan, dia nekat ambil sapu ijuk di pojok kamar. (`scene_id="kost_bedroom_dark"`, `character_action="tremble_sweat"`)
   - **Shot 10 (Jalan Jinjit Melintasi Kamar):** Sambil pegang sapu kayak mau mukul maling, {protagonist['name']} jalan pelan-pelan banget melintasi kamar menuju jendela. (`scene_id="kost_bedroom_dark"`, `character_action="walk_across_room"`)
   - **Shot 11 (Siap Konfrontasi di Depan Gorden):** Begitu sampai persis di depan gorden, suara cakaran makin keras. Tangannya gemetar megang ujung gorden, siap-siap ngitung satu... dua... tiga... (`scene_id="kost_curtain_reveal"`, `character_action="reach_curtain"`)
   - **Shot 12 (Puncak — Tarik Gorden!):** Gordennya langsung dia sentak kebuka lebar-lebar! (`scene_id="kost_curtain_reveal"`, `character_action="yank_curtain"`, `sfx_cue="vinyl_scratch"`)
   - **Shot 13 (Plot Twist Reveal — phase="comedy"):** Begitu lampu gang di luar nyorot masuk... ternyata yang ngetok-ngetok dari tadi bukan setan, tapi kucing oren gendut ibu kos yang nyangkut kebalik di tali jemuran, kakinya kecantol celana boxer polkadot punya {protagonist['name']} sambil melotot balik nggak merasa bersalah! (`scene_id="twist_cat_clothesline"`, `character_visible=false`, `sfx_cue="cat_meow"`)
   - **Shot 14 (Reaksi Interaktif & Punchline — phase="comedy"):** {protagonist['name']} cuma bisa bengong, pelan-pelan nurunin sapunya, lalu tepok jidat pasrah dengan satu kalimat penutup kocak yang super relatable (contoh: *"Pantesan kolor kesayangan ilang dua hari, ternyata dipake bungee jumping sama preman oren."*), lalu langsung selesai! (`scene_id="twist_bimo_cat_reaction"`, `character_action="drop_broom_deadpan"`, `sfx_cue="comedic_boing"`)

3. Sesuaikan detail lokasi/aksi jika `setting_type == "desa"` (pakai `village_porch_night`, `village_banana_grove`, `village_pos_ronda`, dan `Pak Slamet` pegang senter/sarung).
4. Pada `narration`, boleh pakai inline tag vokal HANYA `<short pause>`, `<long pause>`, `<breath>`, `<gasp>`, `<sigh>`, `<chuckle>`. DILARANG ada `[kurung]` atau `(tanda kurung)` di `narration`.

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
      "act": "hook" | "setup" | "investigation" | "false_relief" | "escalation" | "climax" | "twist" | "punchline",
      "phase": "horror" | "comedy",
      "narration": "Kalimat cerita aktif, natural, bahasa ngobrol (10-15 kata)",
      "scene_id": "salah satu dari ALLOWED_SCENES",
      "camera_angle": "salah satu dari ALLOWED_CAMERAS",
      "character_action": "salah satu dari ALLOWED_ACTIONS",
      "character_visible": true,
      "has_shadow_entity": false,
      "knock_ripple": false,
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

    for s in storyboard.get("shots", []):
        if s.get("scene_id") not in ALLOWED_SCENES:
            s["scene_id"] = "kost_bedroom_dark" if setting_type == "kota" else "village_porch_night"
        if s.get("character_action") not in ALLOWED_ACTIONS:
            s["character_action"] = "typing_laptop" if s.get("phase") == "horror" else "deadpan_facepalm"
        if s.get("camera_angle") not in ALLOWED_CAMERAS:
            s["camera_angle"] = "medium_shot"

    return storyboard

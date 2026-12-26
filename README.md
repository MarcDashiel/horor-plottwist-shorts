# Horor Plot Twist Shorts — 100% Laptop-Free, GPU-Free AI Animation Pipeline

Automated Indonesian **Horror → Unexpected Comedy Plot Twist** 2D cartoon storytelling pipeline for YouTube Shorts & TikTok. Runs 100% free & unlimited on GitHub Actions even while your laptop is off!

## Locked User Preferences (`data/user_preferences.json`)
- **Fixed Protagonists:** **Bimo** (`kota`) & **Pak Slamet** (`desa`), supported by a multi-character ensemble (**Kang Ujang**, **Bu Yanti**, **Pak RT** — up to 4–5 characters per story).
- **Distinct Voices (Non-Deep):** Narrator (`Puck`), Bu Yanti (`Aoede`), Kang Ujang (`Fenrir`), Pak Slamet (`Charon`), Pak RT (`Gacrux`), with lip-sync locked exclusively to the active speaker.
- **Casual Spoken Indonesian:** Zero stiff/formal/poetic monologue — living, action-packed 65–110s story arcs across varied scenes (warung kopi, jalan desa, sawah, jembatan & sungai, kebun pisang, pos ronda, kamar kos, lorong).
- **Natural Animation & Exact Sync:** Calm focused eyes, smooth curved expressions, clean forehead facepalm, and exact millisecond `gemini-transcribe-1` `word_info` auto-wrapped subtitles.
- **Schedule (Matches Master File):** GitHub Actions runs daily at **17:00 GMT+8** (`cron: "0 9 * * *"`), scheduling tomorrow's YouTube Shorts at **`09:00`, `13:00`, `17:00`, `21:00` (`+08:00`)**.

## Required GitHub Repository Secrets (Only 4 — No HF Token Needed!)
Add under **Settings → Secrets and variables → Actions**:
1. `GEMINI_API_KEY` — Google AI Studio API key.
2. `YT_CLIENT_SECRETS_JSON` — Full JSON content of `secrets/client_secrets.json`.
3. `YT_TOKEN_JSON` — Full JSON content of `secrets/youtube_token.json` (generated via `python agents/youtube_uploader.py --auth-youtube`).
4. `TIKTOK_CREDENTIALS_JSON` — *(Optional)* Full JSON content of `secrets/tiktok_credentials.json` (generated via `python agents/tiktok_uploader.py --auth-tiktok`).

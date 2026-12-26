# Horor Plot Twist Shorts — 100% Laptop-Free AI Animation Pipeline

Automated Indonesian **Horror → Unexpected Comedy Plot Twist** 2D cartoon Shorts pipeline for YouTube Shorts & TikTok, engineered to run 100% offline on GitHub Actions (zero local GPU required).

## Fixed Recurring Characters
- **Kota (City):** **Bimo** (`assets/protagonist/bimo_kota_ref.png`) — young Indonesian city dweller in a dark teal-gray hoodie.
- **Desa (Village):** **Pak Slamet** (`assets/protagonist/pak_slamet_desa_ref.png`) — iconic Indonesian elderly village uncle in a black peci, faded brown shirt, checkered sarung, and vintage flashlight.

## Setup Checklist (GitHub Secrets)
Add these 5 Repository Secrets under **Settings → Secrets and variables → Actions**:
1. `GEMINI_API_KEY` — Google AI Studio API key (for Story Director, Gemini 3.8 TTS, `gemini-transcribe-1`, and Vision QA).
2. `HF_TOKEN` — Free Hugging Face token (`https://huggingface.co/settings/tokens`) for free ZeroGPU Image & Wan 2.2 / LTX-2 Image-to-Video animation.
3. `YT_CLIENT_SECRETS_JSON` — Contents of `secrets/client_secrets.json`.
4. `YT_TOKEN_JSON` — Contents of `secrets/youtube_token.json` (generate locally once via `python agents/youtube_uploader.py --auth-youtube`, and click **Publish app** in Google Cloud Console → Google Auth Platform → Audience so it never expires after 7 days).
5. `TIKTOK_CREDENTIALS_JSON` — Contents of `secrets/tiktok_credentials.json` (optional; generate via `python agents/tiktok_uploader.py --auth-tiktok`).

## Run Locally / Test
```bash
pip install -r requirements.txt
python scripts/run_daily_cloud.py --count 1 --skip-upload
```

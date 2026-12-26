"""YouTube Shorts Offline-Safe Uploader & Scheduler (OAuth Desktop + publishAt)."""

from __future__ import annotations

import argparse
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

ROOT = Path(__file__).resolve().parent.parent
CLIENT_SECRETS = ROOT / "secrets" / "client_secrets.json"
TOKEN_PATH = ROOT / "secrets" / "youtube_token.json"

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


def authenticate_youtube() -> Credentials:
    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CLIENT_SECRETS.exists():
                raise FileNotFoundError(f"Missing {CLIENT_SECRETS}")
            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS), SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds


def upload_youtube_short(
    video_path: Path,
    title: str,
    description: str,
    tags: list[str],
    publish_at_iso: str | None = None,
) -> str:
    """Upload MP4 to YouTube. If publish_at_iso is set, schedules as private -> auto-Public."""
    creds = authenticate_youtube()
    yt = build("youtube", "v3", credentials=creds)

    status_body: dict[str, object] = {"selfDeclaredMadeForKids": False}
    if publish_at_iso:
        status_body["privacyStatus"] = "private"
        status_body["publishAt"] = publish_at_iso
    else:
        status_body["privacyStatus"] = "public"

    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": "24",  # Entertainment
        },
        "status": status_body,
    }

    media = MediaFileUpload(str(video_path), chunksize=-1, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    return str(resp["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--auth-youtube", action="store_true")
    args = parser.parse_args()
    if args.auth_youtube:
        authenticate_youtube()
        print(f"YouTube OAuth token saved to {TOKEN_PATH}")
        print(
            "REMINDER: Go to Google Cloud Console -> Google Auth Platform -> Audience -> "
            "click 'Publish app' so your refresh token never expires after 7 days!"
        )
